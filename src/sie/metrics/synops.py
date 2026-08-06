"""Synaptic-operation (SynOps) counting for spiking networks.

WHAT A SYNOP IS
---------------
In a conventional ANN every connection performs a multiply-accumulate (MAC) on
every inference, regardless of the data. A 256->128 dense layer always costs
256 x 128 = 32,768 MACs.

In a spiking network a connection does work only when the presynaptic neuron
*spikes*. A spike carries no magnitude -- it is a binary event -- so the
postsynaptic operation is a plain accumulate (AC) with no multiplier. If 4% of
neurons spike on a given timestep, only 4% of that layer's connections do
anything at all.

A SynOp is exactly one such event: one spike traversing one synapse.

    SynOps = sum over layers  sum over timesteps  ( spikes emitted ) x ( fan-out )

Two effects compound. Multiplies become adds (~5x cheaper per operation), and
dense activity becomes sparse activity (typically 10-100x fewer operations).
Their product is the entire neuromorphic energy argument.

WHY THERE IS NO LIBRARY FOR THIS
--------------------------------
There isn't a canonical package because the count depends on your topology, your
timestep count and your spike sparsity -- all of which are yours. It is forward
hooks plus bookkeeping, which is what this module is. The ``syops`` package on
PyPI does a version of this for standard feedforward SNNs; it cannot handle the
asynchronous multi-rate branches in this project, so the hook counter here is
authoritative and ``syops`` is only a cross-check.

WHAT MUST NOT BE FORGOTTEN
--------------------------
``NeuronUpdates``. Every LIF neuron leaks its membrane potential on every
timestep whether or not it spikes. Omitting that term is the most common way
neuromorphic energy claims get inflated, and the first thing a competent reviewer
checks. It is counted here and reported separately by ``energy.py``.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fan-out: how many synapses one spike from this layer traverses.
# ---------------------------------------------------------------------------

def dense_fanout(layer: nn.Linear) -> int:
    """Every presynaptic spike reaches every postsynaptic neuron."""
    return layer.out_features


def conv1d_fanout(layer: nn.Conv1d) -> float:
    """Fan-out of one input element in a strided 1-D convolution.

    Each input position participates in ``kernel_size / stride`` output positions
    (ignoring boundary effects), and contributes to every output channel.
    Grouped convolutions divide the channel term.
    """
    k = layer.kernel_size[0]
    s = layer.stride[0]
    return (k / s) * (layer.out_channels / layer.groups)


def conv2d_fanout(layer: nn.Conv2d) -> float:
    kh, kw = layer.kernel_size
    sh, sw = layer.stride
    return (kh / sh) * (kw / sw) * (layer.out_channels / layer.groups)


def infer_fanout(layer: nn.Module) -> float:
    if isinstance(layer, nn.Linear):
        return dense_fanout(layer)
    if isinstance(layer, nn.Conv1d):
        return conv1d_fanout(layer)
    if isinstance(layer, nn.Conv2d):
        return conv2d_fanout(layer)
    raise TypeError(
        f"no fan-out rule for {type(layer).__name__}; add one rather than guessing"
    )


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

@dataclass
class LayerCount:
    """Per-layer accumulator. All counts are totals over the counted batch."""

    name: str
    n_neurons: int = 0
    fanout: float = 0.0
    spikes: float = 0.0        # total spikes emitted
    timesteps: int = 0
    samples: int = 0           # batch elements seen
    # Gate-aware count taken from the module itself. None means the module does
    # not expose one and the shape-derived fallback is used -- which OVERCOUNTS
    # any gated layer, so the fallback is a last resort rather than a default.
    explicit_neuron_updates: float | None = None
    _last_update_reading: float = 0.0

    @property
    def synops(self) -> float:
        return self.spikes * self.fanout

    @property
    def neuron_updates(self) -> float:
        if self.explicit_neuron_updates is not None:
            return float(self.explicit_neuron_updates)
        return float(self.n_neurons) * self.timesteps * self.samples

    @property
    def spike_rate(self) -> float:
        """Mean fraction of neurons active per neuron-timestep."""
        denom = self.neuron_updates
        return self.spikes / denom if denom else 0.0


@dataclass
class SynOpsReport:
    """Whole-model counts, normalised per prediction.

    ``n_predictions`` is mandatory and is the number of 18-DOF outputs produced
    by the counted batch -- NOT the number of timesteps, NOT the number of
    windows unless stride equals window length. Dividing by timesteps instead
    would understate the SNN's cost by a factor of T. See ARCHITECTURE.md 7.4.
    """

    layers: dict[str, LayerCount] = field(default_factory=dict)
    n_predictions: int = 0

    @property
    def total_synops(self) -> float:
        return sum(l.synops for l in self.layers.values())

    @property
    def total_neuron_updates(self) -> float:
        return sum(l.neuron_updates for l in self.layers.values())

    @property
    def total_spikes(self) -> float:
        return sum(l.spikes for l in self.layers.values())

    def per_prediction(self) -> dict[str, float]:
        if self.n_predictions <= 0:
            raise ValueError(
                "n_predictions must be set before normalising. Energy per timestep "
                "or per batch is not a reportable quantity."
            )
        n = self.n_predictions
        return {
            "synops_per_prediction": self.total_synops / n,
            "neuron_updates_per_prediction": self.total_neuron_updates / n,
            "spikes_per_prediction": self.total_spikes / n,
        }

    def check_rates(self) -> list[str]:
        """A binary neuron cannot fire more than once per tick.

        A rate above 1.0 means the spike total and the update total were measured
        over different amounts of work -- not that the network is unusually
        active. Returned rather than raised so the caller can report it alongside
        the numbers instead of losing the whole run.
        """
        problems = []
        for name, layer in self.layers.items():
            if layer.spike_rate > 1.0 + 1e-6:
                problems.append(
                    f"{name}: {layer.spike_rate:.3f} spikes/neuron/tick -- above 1.0 "
                    "is impossible for binary spikes; spikes and neuron updates are "
                    "being counted over different work"
                )
        return problems

    def sparsity_table(self) -> dict[str, float]:
        """Per-layer mean firing rate -- the diagnostic when energy looks wrong."""
        return {name: l.spike_rate for name, l in self.layers.items()}


class SynOpsCounter:
    """Forward-hook based SynOps counter.

    Attach to the *spiking* layers -- the ones whose output is a binary spike
    tensor -- paired with the weight layer the spikes feed into, which is what
    supplies the fan-out.

    Usage::

        counter = SynOpsCounter()
        counter.register(model.branch_emg.lif1, model.branch_emg.fc2, "emg.lif1")
        with counter:
            for batch in loader:
                model(batch)
        report = counter.report(n_predictions=len(loader.dataset))

    The spike tensor is expected as ``[batch, neurons, time]`` or
    ``[batch, neurons]``; both are handled.
    """

    def __init__(self) -> None:
        self._counts: dict[str, LayerCount] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._pending: list[tuple[nn.Module, nn.Module, str]] = []
        self._active = False

    def register(
        self, spiking_layer: nn.Module, downstream_weights: nn.Module, name: str
    ) -> None:
        """Count spikes out of ``spiking_layer`` against ``downstream_weights`` fan-out."""
        self._pending.append((spiking_layer, downstream_weights, name))

    def register_auto(self, model: nn.Module, spike_types: Iterable[type]) -> None:
        """Walk the model, pairing each spiking module with the next weight module.

        Convenience for plain feedforward stacks. Multi-branch models should use
        explicit :meth:`register` calls -- silent mispairing here would corrupt
        every energy number downstream.
        """
        spike_types = tuple(spike_types)
        modules = list(model.named_modules())
        for idx, (name, mod) in enumerate(modules):
            if not isinstance(mod, spike_types):
                continue
            for _, later in modules[idx + 1:]:
                if isinstance(later, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                    self.register(mod, later, name)
                    break
            else:
                log.warning("spiking layer '%s' has no downstream weights; skipped", name)

    def __enter__(self) -> "SynOpsCounter":
        for spiking, weights, name in self._pending:
            fanout = infer_fanout(weights)
            self._counts[name] = LayerCount(name=name, fanout=fanout)
            self._handles.append(
                spiking.register_forward_hook(self._make_hook(name))
            )
        self._active = True
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._active = False

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            spikes = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(spikes):
                return
            c = self._counts[name]
            with torch.no_grad():
                # Binary spikes; sum is the event count. Guard against a layer
                # that is silently emitting graded values -- that would make the
                # AC-vs-MAC substitution invalid and the energy claim false.
                mx = float(spikes.detach().max())
                if mx > 1.0 + 1e-6:
                    log.warning(
                        "layer '%s' emits values up to %.3f -- not binary spikes. "
                        "SynOps counting assumes binary events.", name, mx,
                    )
                c.spikes += float(spikes.detach().sum())

            if spikes.dim() >= 3:            # [batch, neurons, time]
                c.samples += spikes.shape[0]
                c.n_neurons = spikes.shape[1]
                c.timesteps = spikes.shape[-1]
            elif spikes.dim() == 2:          # [batch, neurons], one tick
                c.samples += spikes.shape[0]
                c.n_neurons = spikes.shape[1]
                c.timesteps = 1

            # GATED TICKS COST NOTHING. The hook fires on every __call__,
            # including the ones where the branch held state and emitted nothing,
            # so counting neuron updates from (neurons x timesteps x samples)
            # charges the network for every tick a slow modality slept through --
            # which is precisely the saving claim C1 is about. Read the module's
            # own gate-aware counter instead of recomputing from tensor shapes.
            if hasattr(_module, "n_neuron_updates"):
                # ACCUMULATE THE DELTA, do not overwrite. The module's counter is
                # cumulative within one forward and is reset at the start of the
                # next, so assigning it here records only the LAST forward's
                # updates while spikes keep accumulating across all of them. The
                # ratio then exceeds 1.0 spike per neuron per tick, which is
                # impossible for binary spikes -- the symptom that exposed this.
                current = float(_module.n_neuron_updates)
                delta = current - c._last_update_reading
                if delta < 0:                      # counter was reset: new forward
                    delta = current
                c.explicit_neuron_updates = (c.explicit_neuron_updates or 0.0) + delta
                c._last_update_reading = current

        return hook

    def report(self, n_predictions: int) -> SynOpsReport:
        return SynOpsReport(layers=dict(self._counts), n_predictions=n_predictions)

    def reset(self) -> None:
        for c in self._counts.values():
            c.spikes = 0.0
            c.samples = 0
            c.explicit_neuron_updates = None
            c._last_update_reading = 0.0


# ---------------------------------------------------------------------------
# Encoder cost -- spike generation is not free and must not be excluded.
# ---------------------------------------------------------------------------

def encoder_synops(spike_trains: dict[str, torch.Tensor], fanouts: dict[str, float]) -> float:
    """SynOps injected by the input encoders into the first network layer.

    A paper that counts only hidden-layer activity while feeding a very dense
    input encoding is understating its own cost. ``energy.yaml ->
    counting.include_encoder_cost`` controls whether this is added; the default
    is true and it should stay true.
    """
    total = 0.0
    for modality, spikes in spike_trains.items():
        total += float(spikes.sum()) * fanouts[modality]
    return total


def firing_rate_summary(report: SynOpsReport) -> str:
    """Human-readable sparsity table. If rates are near 1.0 the network is not
    spiking sparsely and there is no energy story to tell."""
    lines = ["layer                         neurons   rate/tick"]
    for name, l in report.layers.items():
        lines.append(f"{name:<28} {l.n_neurons:>8}   {l.spike_rate:>8.4f}")
    return "\n".join(lines)
