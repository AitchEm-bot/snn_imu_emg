"""Loihi energy constants and the accounting they support.

Numbers are from Davies et al., "Loihi: A Neuromorphic Manycore Processor with
On-Chip Learning", IEEE Micro 2018. They describe Loihi 1 at 14 nm.

THESE ARE ESTIMATES FROM PUBLISHED PER-OPERATION FIGURES, NOT MEASUREMENTS.
Nobody here has run this network on a chip. The honest claim is "estimated energy
per inference under the Loihi 1 cost model", and every figure this module produces
carries that qualifier. A paper that reports these as measured energy is claiming
an experiment that was not performed.
"""
from __future__ import annotations

from dataclasses import dataclass

# Davies et al. 2018, Loihi 1 (14 nm).
ENERGY_PER_SYNOP_PJ = 23.6
ENERGY_PER_NEURON_UPDATE_PJ = 81.0
STATIC_POWER_PER_CORE_MW = 0.11
NEURONS_PER_CORE = 1024


@dataclass
class LoihiEstimate:
    synops: int
    neuron_updates: int
    dynamic_energy_nj: float
    n_cores: int
    note: str = (
        "ESTIMATE from published per-operation figures (Davies et al. 2018), "
        "not a hardware measurement"
    )


def estimate(synops: int, neuron_updates: int, n_neurons: int = 0) -> LoihiEstimate:
    dynamic_pj = synops * ENERGY_PER_SYNOP_PJ + neuron_updates * ENERGY_PER_NEURON_UPDATE_PJ
    cores = max(1, -(-int(n_neurons) // NEURONS_PER_CORE)) if n_neurons else 1
    return LoihiEstimate(
        synops=int(synops),
        neuron_updates=int(neuron_updates),
        dynamic_energy_nj=dynamic_pj / 1000.0,
        n_cores=cores,
    )
