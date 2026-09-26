"""Assembled multi-rate SNN: encoders -> clock -> branches -> fusion -> readout."""
from __future__ import annotations

import torch
import torch.nn as nn

import copy

from .fusion import AsyncFusion
from .readout import ClassificationReadout, LeakyIntegratorReadout
from .snn_branches import SpikingBranch


def apply_width_multiplier(cfg: dict, width: float = 1.0) -> dict:
    """Scale every hidden layer by ``width``, mirroring the CNN's
    ``width_multiplier`` so both architectures can be swept over the same
    fractional range of their own nominal design (VALIDATION.md V8).

    Only ``hidden`` lists move. Encoder-determined ``input`` sizes and the
    18-DOF readout are fixed by the problem, not by capacity.

    width == 1.0 returns the SAME OBJECT, untouched: the default path must be
    bit-identical to every result measured before this existed, and the
    cheapest way to guarantee that is to not run any code.
    """
    if float(width) == 1.0:
        return cfg
    out = copy.deepcopy(cfg)
    scale = lambda hs: [max(1, int(round(h * width))) for h in hs]
    for branch in out.get("branches", {}).values():
        if "hidden" in branch:
            branch["hidden"] = scale(branch["hidden"])
    if "hidden" in out.get("fusion", {}):
        out["fusion"]["hidden"] = scale(out["fusion"]["hidden"])
    out["width_multiplier"] = float(width)
    return out


class MultiRateSNN(nn.Module):
    """The C1 architecture: one branch per modality, each on its own arrival clock.

    Exposes ``synops_pairs() -> [(spiking_layer, weight_layer, name)]`` so
    metrics/synops.SynOpsCounter is registered EXPLICITLY rather than by walking
    the graph. Mispaired fan-outs silently corrupt every energy number downstream,
    and nothing else in the pipeline would catch it.
    """

    def __init__(self, cfg: dict, encoders: dict | None = None, clock=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoders = encoders or {}
        self.clock = clock
        neuron_cfg = cfg.get("neuron", {})

        branch_cfg = cfg["branches"]
        self.branch_names = sorted(branch_cfg)
        self.branches = nn.ModuleDict({
            name: SpikingBranch(
                n_inputs=int(branch_cfg[name]["input"]),
                hidden=list(branch_cfg[name]["hidden"]),
                neuron_cfg=neuron_cfg,
                dropout=float(branch_cfg[name].get("dropout", 0.1)),
                name=name,
            )
            for name in self.branch_names
        })

        fusion_cfg = cfg.get("fusion", {})
        self.fusion = AsyncFusion(
            branch_widths={n: self.branches[n].n_outputs for n in self.branch_names},
            hidden=list(fusion_cfg.get("hidden", [128])),
            neuron_cfg=neuron_cfg,
            mode=fusion_cfg.get("mode", "concat"),
            dropout=float(fusion_cfg.get("dropout", 0.1)),
            branch_dropout=float(fusion_cfg.get("branch_dropout", 0.0)),
        )

        readout_cfg = cfg.get("readout", {})
        fallback = readout_cfg.get("classification_fallback", {})
        if fallback.get("enabled", False):
            self.readout = ClassificationReadout(
                self.fusion.n_outputs, int(fallback.get("n_classes", 10)))
            self.regression = False
        else:
            self.readout = LeakyIntegratorReadout(
                self.fusion.n_outputs,
                n_outputs=int(readout_cfg.get("outputs", 18)),
                voltage_decay=float(readout_cfg.get("voltage_decay", 0.05)),
            )
            self.regression = True

        self.warmup_ticks = int(cfg.get("integration", {}).get("warmup_ticks", 0))

    def forward(self, batch: dict[str, torch.Tensor],
                arrival_masks: dict | None = None) -> torch.Tensor:
        """``batch`` maps modality -> spike tensor [B, n_units, T]."""
        outputs = {}
        for name in self.branch_names:
            if name not in batch:
                raise KeyError(f"batch is missing modality {name!r}")
            mask = (arrival_masks or {}).get(name)
            outputs[name] = self.branches[name](batch[name], arrival_mask=mask)

        fused = self.fusion(outputs)
        if self.warmup_ticks > 0 and fused.shape[2] > self.warmup_ticks:
            # Discard the settling transient. Membrane potentials start at zero,
            # so the first ticks describe the initial condition rather than the
            # input, and letting them into the readout adds a constant bias.
            fused = fused[:, :, self.warmup_ticks:]
        return self.readout(fused)

    def synops_pairs(self):
        """Explicit (spiking layer, weight layer it feeds, name) triples.

        The pairing is what turns a spike count into a synaptic-operation count:
        each spike from layer L costs fan-out(L -> L+1) synaptic operations. Pair
        them wrongly and the energy figure is wrong by exactly the ratio of two
        layer widths, which is large and completely invisible.
        """
        pairs = []
        for name in self.branch_names:
            branch = self.branches[name]
            for i, spiking in enumerate(branch.spiking_layers):
                # The weights this layer's spikes are multiplied INTO.
                if i + 1 < len(branch.weight_layers):
                    downstream = branch.weight_layers[i + 1]
                else:
                    downstream = self.fusion.weight_layers[0]
                pairs.append((spiking, downstream, f"branch.{name}.L{i}"))

        for i, spiking in enumerate(self.fusion.spiking_layers):
            downstream = (self.fusion.weight_layers[i + 1]
                          if i + 1 < len(self.fusion.weight_layers)
                          else self.readout.weights)
            pairs.append((spiking, downstream, f"fusion.L{i}"))
        return pairs

    def spike_report(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name in self.branch_names:
            out.update(self.branches[name].spike_counts())
        for i, layer in enumerate(self.fusion.spiking_layers):
            out[f"fusion_L{i}"] = layer.n_spikes
        return out

    def neuron_updates(self) -> int:
        total = 0
        for name in self.branch_names:
            total += sum(l.n_neuron_updates for l in self.branches[name].spiking_layers)
        total += sum(l.n_neuron_updates for l in self.fusion.spiking_layers)
        return total

    def export_to_lava(self, path):
        from ..neuromorphic.lava_build import export_snn
        return export_snn(self, path)
