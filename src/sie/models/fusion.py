"""Asynchronous cross-modal fusion.

Branches emit on their own schedules. The fusion layer is a shared LIF population
that accumulates whatever arrives on each tick -- its membrane potential is the
natural place for streams at different rates to combine, because integration is
already a time-domain operation. No alignment, no resampling, no buffering.

That is the whole C1 claim in one layer: the mismatch between 1111 Hz EMG and
74 Hz magnetometer is reconciled by a membrane that simply keeps integrating,
rather than by upsampling everything to a common grid and paying for the
interpolated samples.

modes: concat (default) | attention | weighted_sum
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .neurons import CubaLIF


class AsyncFusion(nn.Module):
    """Concatenate branch outputs on the unit axis, then Dense -> LIF."""

    def __init__(self, branch_widths: dict[str, int], hidden: list[int],
                 neuron_cfg: dict, mode: str = "concat", dropout: float = 0.1,
                 branch_dropout: float = 0.0) -> None:
        super().__init__()
        self.mode = mode
        self.branch_order = sorted(branch_widths)
        self.branch_widths = dict(branch_widths)
        self.branch_dropout = float(branch_dropout)

        total = sum(branch_widths[b] for b in self.branch_order)
        if mode == "weighted_sum":
            width = max(branch_widths.values())
            self.projections = nn.ModuleDict({
                b: nn.Linear(branch_widths[b], width, bias=False) for b in self.branch_order})
            self.branch_weights = nn.Parameter(torch.ones(len(self.branch_order)))
            total = width
        elif mode == "attention":
            width = max(branch_widths.values())
            self.projections = nn.ModuleDict({
                b: nn.Linear(branch_widths[b], width, bias=False) for b in self.branch_order})
            self.attention = nn.Linear(width, 1, bias=False)
            total = width
        elif mode != "concat":
            raise ValueError(f"unknown fusion mode {mode!r}")

        widths = [total] + [int(h) for h in hidden]
        self.weight_layers = nn.ModuleList(
            nn.Linear(widths[i], widths[i + 1], bias=False) for i in range(len(hidden)))
        self.spiking_layers = nn.ModuleList(
            CubaLIF(widths[i + 1], neuron_cfg) for i in range(len(hidden)))
        self.dropouts = nn.ModuleList(nn.Dropout(dropout) for _ in hidden)
        self.n_outputs = widths[-1]

    def reset_state(self, batch_size: int, device) -> None:
        for layer in self.spiking_layers:
            layer.reset_state(batch_size, device)
            layer.reset_counters()

    def _combine(self, tick_outputs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.mode == "concat":
            return torch.cat([tick_outputs[b] for b in self.branch_order], dim=1)
        projected = torch.stack(
            [self.projections[b](tick_outputs[b]) for b in self.branch_order], dim=0)
        if self.mode == "weighted_sum":
            weights = torch.softmax(self.branch_weights, dim=0).view(-1, 1, 1)
            return (projected * weights).sum(dim=0)
        scores = torch.softmax(self.attention(projected), dim=0)
        return (projected * scores).sum(dim=0)

    def forward(self, branch_outputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """``branch_outputs`` maps modality -> [B, width_b, T]. Returns [B, n_out, T]."""
        any_branch = next(iter(branch_outputs.values()))
        batch, _, ticks = any_branch.shape
        self.reset_state(batch, any_branch.device)

        # Per-modality dropout at train time: randomly silence a whole branch so
        # the fusion layer has to tolerate a stream going quiet, which is the
        # realistic failure mode for a wearable sensor.
        silenced = set()
        if self.training and self.branch_dropout > 0:
            for branch in self.branch_order:
                if torch.rand(1).item() < self.branch_dropout:
                    silenced.add(branch)
            if len(silenced) == len(self.branch_order):
                silenced.clear()

        outputs = []
        for t in range(ticks):
            tick = {b: (torch.zeros_like(branch_outputs[b][:, :, t]) if b in silenced
                        else branch_outputs[b][:, :, t])
                    for b in self.branch_order}
            x = self._combine(tick)
            for weights, neurons, drop in zip(self.weight_layers, self.spiking_layers,
                                              self.dropouts):
                x = drop(neurons(weights(x), active=True))
            outputs.append(x)
        return torch.stack(outputs, dim=2)
