"""Analytic MAC counting for the CNN baseline.

A MAC is one multiply-accumulate. Unlike SynOps it is data-independent: a
conventional layer performs the same number of MACs on every input, which is
precisely the property the spiking comparison exploits.

Formulas:
    Conv1d   k * C_in * C_out * L_out / groups
    Conv2d   k_h * k_w * C_in * C_out * H_out * W_out / groups
    Linear   N_in * N_out

Counts are per single forward pass = per prediction, so no timestep
normalisation applies on this side. Cross-checked against ``ptflops`` when
``energy.yaml -> counting.cross_check_macs_with_ptflops`` is enabled; a mismatch
means one of the two is wrong and the run should stop rather than pick a number.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


@dataclass
class MacReport:
    per_layer: dict[str, float] = field(default_factory=dict)

    @property
    def total(self) -> float:
        return sum(self.per_layer.values())

    def table(self) -> str:
        lines = ["layer                              MACs"]
        for name, macs in self.per_layer.items():
            lines.append(f"{name:<30} {macs:>12,.0f}")
        lines.append(f"{'TOTAL':<30} {self.total:>12,.0f}")
        return "\n".join(lines)


def count_macs(model: nn.Module, input_shape: tuple[int, ...]) -> MacReport:
    """Count MACs for one forward pass with a dummy input of ``input_shape``.

    ``input_shape`` excludes the batch dimension. Uses shape-capturing hooks so
    output spatial sizes are measured rather than derived, which avoids padding
    and dilation arithmetic errors.
    """
    report = MacReport()
    handles = []

    def make_hook(name: str):
        def hook(module, inputs, output):
            report.per_layer[name] = _layer_macs(module, inputs[0], output)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(1, *input_shape))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return report


def _layer_macs(module: nn.Module, inp: torch.Tensor, out: torch.Tensor) -> float:
    if isinstance(module, nn.Linear):
        # Any leading dims are independent applications of the same matmul.
        leading = int(torch.tensor(out.shape[:-1]).prod()) if out.dim() > 1 else 1
        return float(module.in_features * module.out_features * leading)

    if isinstance(module, nn.Conv1d):
        l_out = out.shape[-1]
        return float(
            module.kernel_size[0]
            * (module.in_channels / module.groups)
            * module.out_channels
            * l_out
        )

    if isinstance(module, nn.Conv2d):
        h_out, w_out = out.shape[-2:]
        return float(
            module.kernel_size[0]
            * module.kernel_size[1]
            * (module.in_channels / module.groups)
            * module.out_channels
            * h_out
            * w_out
        )

    raise TypeError(f"no MAC rule for {type(module).__name__}")


def cross_check_with_ptflops(
    model: nn.Module, input_shape: tuple[int, ...], own_total: float, tol: float = 0.05
) -> None:
    """Compare against ``ptflops``; raise if they disagree beyond ``tol``.

    ptflops reports MACs when ``as_strings=False``. If the two disagree, one is
    wrong -- stop and find out which, rather than reporting whichever is more
    convenient.
    """
    try:
        from ptflops import get_model_complexity_info
    except ImportError:
        log.info("ptflops not installed; skipping MAC cross-check")
        return

    macs, _params = get_model_complexity_info(
        model, input_shape, as_strings=False, print_per_layer_stat=False, verbose=False
    )
    rel = abs(macs - own_total) / max(own_total, 1.0)
    if rel > tol:
        raise ValueError(
            f"MAC count disagreement: ours {own_total:,.0f} vs ptflops {macs:,.0f} "
            f"({rel:.1%} apart, tolerance {tol:.0%}). Resolve before reporting energy."
        )
    log.info("MAC cross-check ok: ours %,.0f, ptflops %,.0f (%.2f%% apart)",
             own_total, macs, rel * 100)


def readout_macs(n_inputs: int, n_outputs: int, timesteps: int) -> float:
    """MACs for the SNN's non-spiking leaky-integrator readout.

    This layer receives graded input and does real multiply-accumulates on every
    timestep, so it is costed as an ANN layer inside the SNN. Small, but not zero
    -- see ``energy.yaml -> counting.include_readout_cost``.
    """
    return float(n_inputs * n_outputs * timesteps)
