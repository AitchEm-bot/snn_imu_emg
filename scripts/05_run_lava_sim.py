#!/usr/bin/env python
"""Run the exported network under Lava's Loihi simulation.

    python scripts/05_run_lava_sim.py

REQUIRES PYTHON 3.10. lava-nc pins >=3.10,<3.11. If this interpreter is not 3.10
the script reports that clearly and exits 0 -- it is an optional step, and the
energy report falls back to SynOps counted from the PyTorch CUBA model, which is
the same arithmetic at float32 rather than fixed point.

Exiting 0 rather than failing is deliberate: this is a hardware-fidelity check,
not a correctness gate, and making the whole pipeline fail on a missing optional
interpreter would be worse than reporting the gap.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.neuromorphic.lava_build import lava_available, PYTHON_REQUIREMENT  # noqa: E402
from sie.neuromorphic.run_sim import simulation_status                       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=ROOT / "results" / "models" / "snn_lava")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "lava_simulation.json")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("lava")

    status = simulation_status()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if not lava_available():
        log.warning("=" * 66)
        log.warning("LAVA SIMULATION SKIPPED")
        log.warning("  interpreter %s, lava-nc requires %s",
                    status.get("interpreter"), PYTHON_REQUIREMENT)
        log.warning("")
        log.warning("  To enable:  winget install Python.Python.3.10")
        log.warning("              py -3.10 -m venv .venv310")
        log.warning("              .venv310\\Scripts\\pip install lava-nc lava-dl")
        log.warning("")
        log.warning("  %s", status["impact"])
        log.warning("=" * 66)
        args.out.write_text(json.dumps(status, indent=2), encoding="utf-8")
        return 0

    from sie.neuromorphic.run_sim import run_simulation
    if not args.model.with_suffix(".json").exists():
        log.error("no exported model at %s -- run scripts/03_train_snn.py first", args.model)
        return 1

    counts = run_simulation(args.model, None, n_steps=args.steps)
    payload = {"status": "ok", "spike_counts": counts, "n_steps": args.steps}
    args.out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
