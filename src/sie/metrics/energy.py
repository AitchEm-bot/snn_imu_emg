"""Turn operation counts into joules, for the SNN and the CNN, in the same units.

    E_ANN = MACs   x E_MAC
    E_SNN = SynOps x E_AC  +  NeuronUpdates x E_neuron

Constants come from ``configs/energy.yaml``; every one of them is a citation.
Both constant sets are reported:

  * 45 nm CMOS (Horowitz, ISSCC 2014) -- process-normalised, the only fair way to
    cost a spiking and a non-spiking network in the same units.
  * Loihi (Davies et al., IEEE Micro 2018) -- a real-silicon anchor.

Three rules this module enforces rather than trusts:

1. Normalise per prediction. Not per timestep, not per window. An SNN integrates
   over T timesteps to produce one output; dividing by T inflates the result by T.
2. Count neuron updates. LIF neurons leak every timestep whether they spike or not.
3. Compare only at matched accuracy. An SNN that is cheaper and worse is not a
   result, it is a capacity gap.

Every number produced here is a MODEL-BASED ESTIMATE from operation counts and
published per-operation energies. No Loihi silicon was used. That disclaimer is
attached to the output, not left to the reader.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .synops import SynOpsReport

PJ_PER_JOULE = 1e12
ConstantSet = Literal["cmos_45nm", "loihi1"]


@dataclass(frozen=True)
class EnergyConstants:
    """Per-operation energies in picojoules."""

    label: str
    e_mac_pj: float
    e_ac_pj: float
    e_neuron_update_pj: float

    @classmethod
    def cmos_45nm(cls) -> "EnergyConstants":
        """Horowitz, ISSCC 2014. 45 nm, 0.9 V.

        fp32 multiply 3.7 pJ + fp32 add 0.9 pJ = 4.6 pJ per MAC.
        A spike carries no magnitude, so the postsynaptic op is add-only: 0.9 pJ.
        Ratio 5.1x before sparsity is counted.

        THE CAVEAT THAT BOUNDS EVERY RATIO COMPUTED FROM THIS SET. These are
        BARE-DATAPATH arithmetic costs. They exclude memory access, on-chip
        routing and control -- and on any real accelerator those dominate:
        fetching a weight from DRAM costs orders of magnitude more than the
        multiply that consumes it. Both models here are charged datapath-only, so
        the comparison is internally consistent, but the ABSOLUTE numbers are
        lower bounds and the RATIO assumes the two architectures have similar
        memory behaviour. They do not: a sparse event-driven network and a dense
        convolution have very different access patterns, and that difference is
        exactly what this constant set cannot see.

        Contrast Loihi's 23.6 pJ/synop below, which is 26x this figure precisely
        BECAUSE it is a system-level measurement including all of that overhead.
        The two sets are not measuring the same quantity, which is why they are
        never mixed within one ratio.
        """
        return cls("45nm CMOS (Horowitz 2014)", 4.6, 0.9, 0.9)

    @classmethod
    def loihi1(cls) -> "EnergyConstants":
        """Davies et al., IEEE Micro 2018. 14 nm.

        E_MAC is not defined for Loihi -- it has no dense MAC datapath -- so the
        CNN cannot be costed in these units. Use this set for the SNN anchor only
        and keep the head-to-head comparison on the 45 nm set.

        WHY THE SNN LOOKS *MORE* EXPENSIVE HERE THAN AT 45 NM. 23.6 pJ/synop is a
        SYSTEM-level figure -- core logic, SRAM access, spike routing, the lot --
        measured on silicon. Horowitz's 0.9 pJ is a bare adder. So the same
        network costs ~30x more under this set, and that is not a contradiction:
        it is the difference between what a chip actually draws and what the
        arithmetic alone would cost.

        The honest reading is that 45 nm gives the architecture-vs-architecture
        comparison (both datapath-only) and Loihi gives the closest thing to a
        deployable-power estimate. Neither is "the" energy, and quoting whichever
        is more favourable without saying which is the standard way this
        literature overstates itself.
        """
        return cls("Intel Loihi (Davies 2018)", float("nan"), 23.6, 81.0)


def load_constants(which: ConstantSet) -> EnergyConstants:
    return {"cmos_45nm": EnergyConstants.cmos_45nm,
            "loihi1": EnergyConstants.loihi1}[which]()


@dataclass
class EnergyResult:
    """Energy for one model, per single prediction."""

    model: str
    constants: EnergyConstants
    synops_per_pred: float = 0.0
    neuron_updates_per_pred: float = 0.0
    macs_per_pred: float = 0.0
    accuracy: float | None = None          # mean R^2, for the fairness gate
    breakdown: dict[str, float] = field(default_factory=dict)

    @property
    def synaptic_energy_pj(self) -> float:
        return self.synops_per_pred * self.constants.e_ac_pj

    @property
    def neuron_energy_pj(self) -> float:
        return self.neuron_updates_per_pred * self.constants.e_neuron_update_pj

    @property
    def mac_energy_pj(self) -> float:
        # A model that performs no MACs costs nothing for MACs, even on a
        # constant set where E_MAC is undefined (Loihi has no dense MAC datapath,
        # so its e_mac_pj is NaN by design). Without this guard 0 * NaN = NaN and
        # the entire Loihi energy figure comes out NaN.
        if not self.macs_per_pred:
            return 0.0
        return self.macs_per_pred * self.constants.e_mac_pj

    @property
    def total_pj(self) -> float:
        return self.synaptic_energy_pj + self.neuron_energy_pj + self.mac_energy_pj

    @property
    def total_uj(self) -> float:
        return self.total_pj / 1e6

    def as_row(self) -> dict[str, float | str | None]:
        return {
            "model": self.model,
            "constants": self.constants.label,
            "synops/pred": self.synops_per_pred,
            "neuron_updates/pred": self.neuron_updates_per_pred,
            "macs/pred": self.macs_per_pred,
            "E_synaptic_pJ": self.synaptic_energy_pj,
            "E_neuron_pJ": self.neuron_energy_pj,
            "E_mac_pJ": self.mac_energy_pj,
            "E_total_pJ": self.total_pj,
            "E_total_uJ": self.total_uj,
            "accuracy_mean_r2": self.accuracy,
        }


def snn_energy(
    report: SynOpsReport,
    *,
    constants: EnergyConstants,
    encoder_synops_per_pred: float = 0.0,
    readout_macs_per_pred: float = 0.0,
    accuracy: float | None = None,
    model_name: str = "SNN",
) -> EnergyResult:
    """Energy for one spiking prediction.

    ``readout_macs_per_pred`` covers the non-spiking leaky-integrator readout,
    which does real multiply-accumulates. It is small but it is not zero, and
    excluding it would be exactly the kind of selective accounting this module
    exists to prevent.
    """
    per = report.per_prediction()
    return EnergyResult(
        model=model_name,
        constants=constants,
        synops_per_pred=per["synops_per_prediction"] + encoder_synops_per_pred,
        neuron_updates_per_pred=per["neuron_updates_per_prediction"],
        macs_per_pred=readout_macs_per_pred,
        accuracy=accuracy,
        breakdown={
            "hidden_synops": per["synops_per_prediction"],
            "encoder_synops": encoder_synops_per_pred,
            "readout_macs": readout_macs_per_pred,
            "spikes": per["spikes_per_prediction"],
        },
    )


def ann_energy(
    macs_per_pred: float,
    *,
    constants: EnergyConstants,
    accuracy: float | None = None,
    model_name: str = "CNN",
) -> EnergyResult:
    """Energy for one conventional-network prediction."""
    return EnergyResult(
        model=model_name,
        constants=constants,
        macs_per_pred=macs_per_pred,
        accuracy=accuracy,
        breakdown={"macs": macs_per_pred},
    )


# ---------------------------------------------------------------------------
# Comparison, with the fairness gate
# ---------------------------------------------------------------------------

class AccuracyGapError(RuntimeError):
    """Raised when the two models are too far apart in accuracy to compare energy."""


@dataclass
class Comparison:
    snn: EnergyResult
    ann: EnergyResult
    max_accuracy_gap: float = 0.02

    @property
    def accuracy_gap(self) -> float | None:
        if self.snn.accuracy is None or self.ann.accuracy is None:
            return None
        return abs(self.snn.accuracy - self.ann.accuracy)

    @property
    def energy_ratio(self) -> float:
        """How many times cheaper the SNN is. Below 1.0 means it is not."""
        return self.ann.total_pj / self.snn.total_pj if self.snn.total_pj else float("inf")

    def check_fairness(self) -> None:
        gap = self.accuracy_gap
        if gap is None:
            raise AccuracyGapError(
                "accuracy is unset on one or both models; energy cannot be compared"
            )
        if gap > self.max_accuracy_gap:
            leader = "SNN" if (self.snn.accuracy or 0) > (self.ann.accuracy or 0) else "CNN"
            raise AccuracyGapError(
                f"mean R^2 gap {gap:.4f} exceeds tolerance {self.max_accuracy_gap:.4f} "
                f"({leader} ahead). Energy is only comparable at matched accuracy -- "
                f"sweep capacity to find matched operating points, or report the "
                f"Pareto frontier instead of a headline ratio."
            )

    def headline(self) -> str:
        self.check_fairness()
        return (
            f"{self.snn.model}: {self.snn.total_uj:.3f} uJ/prediction\n"
            f"{self.ann.model}: {self.ann.total_uj:.3f} uJ/prediction\n"
            f"ratio: {self.energy_ratio:.2f}x "
            f"(at matched mean R^2, gap {self.accuracy_gap:.4f})\n"
            f"constants: {self.snn.constants.label}\n"
            f"\n{ESTIMATE_DISCLAIMER}"
        )


ESTIMATE_DISCLAIMER = (
    "Energy figures are model-based estimates derived from operation counts and "
    "published per-operation energies. No Intel Loihi silicon was used. "
    "They are not measurements."
)


def pareto_frontier(results: list[EnergyResult]) -> list[EnergyResult]:
    """Points that are not dominated on (higher accuracy, lower energy).

    Report this whenever the fairness gate trips. A frontier is a real result
    even when a single headline ratio is not available.
    """
    scored = [r for r in results if r.accuracy is not None]
    frontier: list[EnergyResult] = []
    for candidate in sorted(scored, key=lambda r: r.total_pj):
        if all(candidate.accuracy > f.accuracy for f in frontier) or not frontier:
            frontier.append(candidate)
    return frontier
