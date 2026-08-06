"""Run the exported network under Lava's Loihi simulation and count spikes.

Requires Python 3.10. See lava_build.PYTHON_REQUIREMENT.

The simulation exists to produce SynOps counts under hardware semantics -- fixed
point weights, integer membrane dynamics, discrete ticks. Counts from the float32
PyTorch model are close but not identical, and the difference is exactly the
quantisation effect the paper should report rather than assume away.
"""
from __future__ import annotations

import logging

from .lava_build import LavaUnavailable, lava_available, require_lava

log = logging.getLogger(__name__)


def run_simulation(manifest_path, spike_inputs, n_steps: int = 128):
    require_lava()
    from lava.magma.core.run_conditions import RunSteps
    from lava.magma.core.run_configs import Loihi2SimCfg

    from .lava_build import build_lava_network

    processes, manifest = build_lava_network(manifest_path)
    run_config = Loihi2SimCfg(select_tag="fixed_pt")
    first = next(iter(processes.values()))
    first.run(condition=RunSteps(num_steps=n_steps), run_cfg=run_config)
    counts = {name: getattr(p, "spike_count", None) for name, p in processes.items()}
    first.stop()
    return counts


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
