"""Run the exported network under Lava's Loihi simulation and count spikes.

Requires Python 3.10. See lava_build.PYTHON_REQUIREMENT.

The simulation exists to produce SynOps counts under hardware semantics -- fixed
point weights, integer membrane dynamics, discrete ticks. Counts from the float32
PyTorch model are close but not identical, and the difference is exactly the
quantisation effect the paper should report rather than assume away.

WHAT THIS DOES NOT MEASURE. Latency. Lava's CPU backend emulates Loihi's
semantics, not its speed, and a wall-clock number taken from it describes this
laptop. Every timing figure in the project comes from metrics/latency.py, never
from here.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from .lava_build import LavaUnavailable, lava_available, require_lava

log = logging.getLogger(__name__)


def run_simulation(manifest_path, spike_inputs, n_steps: int | None = None, *,
                   arrival_masks=None, n_windows: int = 1, window_ticks: int = 222):
    """Build the graph, run it, and return per-layer fixed-point spike counts.

    ``spike_inputs`` maps modality -> ``[n_units, n_windows * window_ticks]``
    binary array, already merged onto the shared tick grid. ``None`` runs the
    topology on silence, which is only useful as a smoke test.

    ``n_steps`` is accepted for backwards compatibility but the run length is
    determined by the graph: ``n_windows * window_ticks`` ticks of input plus
    the pipeline depth, so the last window's spikes reach the readout instead of
    being cut off by the end of the run. Passing a smaller ``n_steps`` would
    silently truncate the comparison.
    """
    require_lava()
    from lava.magma.core.run_conditions import RunSteps
    from lava.magma.core.run_configs import Loihi2SimCfg

    from .lava_build import build_lava_network

    if arrival_masks is None:
        # No clock grid supplied: every modality active on every tick. This is
        # NOT the project's network -- it is the synchronous control -- so it is
        # recorded in the result rather than passed off as the default.
        arrival_masks = {}

    processes, manifest, meta = build_lava_network(
        manifest_path, arrival_masks=arrival_masks, n_windows=n_windows,
        window_ticks=window_ticks, spike_inputs=spike_inputs)

    steps = int(meta["n_steps"])
    if n_steps is not None and int(n_steps) != steps:
        log.info("n_steps=%s overridden to %d (= %d windows x %d ticks + pipeline "
                 "depth %d); a shorter run would truncate the last window",
                 n_steps, steps, n_windows, window_ticks, meta["pipeline_depth"])

    run_config = Loihi2SimCfg(select_tag="fixed_pt")
    driver = processes["readout"]

    t0 = time.perf_counter()
    driver.run(condition=RunSteps(num_steps=steps), run_cfg=run_config)

    counts: dict[str, int] = {}
    peaks: dict[str, list[int]] = {}
    for key, proc in processes.items():
        if not hasattr(proc, "spike_count"):
            continue
        # branch.emg.lif0 -> emg_L0 ; fusion.lif0 -> fusion_L0, matching
        # MultiRateSNN.spike_report() so the two tables can be joined by name.
        parts = key.split(".")
        layer = (f"{parts[1]}_L{parts[2][3:]}" if parts[0] == "branch"
                 else f"fusion_L{parts[1][3:]}")
        counts[layer] = int(np.sum(proc.spike_count.get()))
        peaks[layer] = [int(v) for v in np.asarray(proc.peak_state.get()).reshape(-1)]

    predictions = np.asarray(processes["readout"].predictions.get(), dtype=float)
    wall = time.perf_counter() - t0
    driver.stop()

    # The two 24-bit state variables fail DIFFERENTLY and only one of them can
    # corrupt a spike count.
    #   u WRAPS modulo 2**23 (subthr_dynamics' wrapped_curr): a large positive
    #     current silently becomes a negative one, so the count is wrong.
    #   v is CLIPPED to +/-(2**23 - 1) (np.clip): it saturates. Hitting the
    #     positive rail would matter, but the rail a neuron reaches in practice
    #     is the NEGATIVE one, and a neuron that deeply inhibited does not spike
    #     in either model -- float32 v just goes further down. Reported, not
    #     conflated with the wraparound.
    limit = 2 ** 23
    u_wrap = {n: pk for n, pk in peaks.items() if pk[0] > 0.5 * limit}
    v_sat = {n: pk for n, pk in peaks.items() if pk[1] >= limit - 1}

    return {
        "spike_counts": counts,
        "predictions": predictions,
        "n_steps": steps,
        "n_windows": int(n_windows),
        "window_ticks": int(window_ticks),
        "pipeline_depth": int(meta["pipeline_depth"]),
        "peak_state_uv": peaks,
        "u_wraparound_risk": u_wrap,
        "v_saturated_at_24bit_rail": sorted(v_sat),
        "weight_step": meta["weight_step"],
        "vth_fixed": meta["vth"],
        "du": meta["du"], "dv": meta["dv"],
        "effective_decays": meta["effective_decays"],
        "wall_clock_s": wall,
        "wall_clock_caveat": (
            "CPU simulation of Loihi semantics. NOT a latency measurement and "
            "never to be reported as one -- it measures this laptop."
        ),
    }


def simulation_status() -> dict:
    """Report whether the simulation can run here, without pretending either way."""
    if lava_available():
        return {"available": True}
    import sys
    return {
        "available": False,
        "interpreter": f"{sys.version_info.major}.{sys.version_info.minor}",
        "required": ">=3.10,<3.11",
        "impact": (
            "SynOps are counted from the PyTorch CUBA model instead. Those counts "
            "are float32 and will differ slightly from fixed-point hardware; the "
            "energy figures are labelled as estimates either way."
        ),
    }
