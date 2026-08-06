"""Per-modality SNN branch: CUBA-LIF dense stack, gated by its own arrival clock.

Each modality gets its OWN branch. That is not architectural decoration -- a
branch integrates only on ticks where its modality actually delivered a sample
(clock.py), so a slow stream costs nothing between its samples. Sharing one trunk
would force every modality onto the fastest tick and give back the entire C1
advantage.

Widths from configs/snn.yaml:
    emg   32 -> 256 -> 128     (delta bipolar: 16 channels x 2)
    acc  384 -> 128 ->  64     (48 channels x 8 fields)
    gyro 384 -> 128 ->  64
    mag  384 ->  64 ->  32
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .neurons import CubaLIF


class SpikingBranch(nn.Module):
    """Dense CUBA-LIF stack for one modality.

    Exposes ``.weight_layers`` and ``.spiking_layers`` as PARALLEL lists so
    metrics/synops.py can pair each spiking layer with the weights it feeds.
    Auto-pairing by walking the module graph is unreliable across branches with
    different depths, and a mispaired fan-out silently corrupts every energy
    number downstream.
    """

    def __init__(self, n_inputs: int, hidden: list[int], neuron_cfg: dict,
                 dropout: float = 0.1, name: str = "") -> None:
        super().__init__()
        self.name = name
        self.n_inputs = int(n_inputs)

        widths = [int(n_inputs)] + [int(h) for h in hidden]
        self.weight_layers = nn.ModuleList(
            nn.Linear(widths[i], widths[i + 1], bias=False) for i in range(len(hidden))
        )
        self.spiking_layers = nn.ModuleList(
            CubaLIF(widths[i + 1], neuron_cfg) for i in range(len(hidden))
        )
        self.dropouts = nn.ModuleList(nn.Dropout(dropout) for _ in hidden)
        self.n_outputs = widths[-1]

    def reset_state(self, batch_size: int, device) -> None:
        for layer in self.spiking_layers:
            layer.reset_state(batch_size, device)
            layer.reset_counters()

    def step(self, spikes_in: torch.Tensor, active: bool = True) -> torch.Tensor:
        """One tick through the whole stack."""
        x = spikes_in
        for weights, neurons, drop in zip(self.weight_layers, self.spiking_layers, self.dropouts):
            if not active:
                # Gated: hold every layer's state, emit nothing, cost nothing.
                x = neurons(torch.zeros(x.shape[0], neurons.n_neurons,
                                        device=x.device, dtype=x.dtype), active=False)
                continue
            x = drop(neurons(weights(x), active=True))
        return x

    def forward(self, spikes: torch.Tensor, arrival_mask=None) -> torch.Tensor:
        """``spikes`` [B, n_inputs, T]; ``arrival_mask`` [T] bool from TickGrid.

        Where the mask is False the branch does not integrate. Returns the output
        spike train [B, n_outputs, T].
        """
        batch, _, ticks = spikes.shape
        self.reset_state(batch, spikes.device)

        outputs = []
        for t in range(ticks):
            active = True if arrival_mask is None else bool(arrival_mask[t])
            outputs.append(self.step(spikes[:, :, t], active=active))
        return torch.stack(outputs, dim=2)

    def spike_counts(self) -> dict[str, int]:
        return {f"{self.name}_L{i}": layer.n_spikes
                for i, layer in enumerate(self.spiking_layers)}
