"""Windows and spikes for one person, built by the original pipeline and kept as bytes.

A window has 222 ticks, but each sensor only delivers samples on some of them
(all of them for sEMG, 15 for the magnetometer). Only those ticks are stored.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

import batched
from plan import ENCODERS, PEOPLE, ROOT

sys.path.insert(0, str(ROOT / "src"))

from sie import pipeline                                     # noqa: E402


def _split(prepared, split):
    windows = prepared["splits"][split]
    x, ticks = batched.spikes(windows, prepared["encoders"], prepared["grid"])
    y = np.stack([w.target for w in windows]).astype(np.float32)
    return {"x": {m: torch.from_numpy(v) for m, v in x.items()}, "y": torch.from_numpy(y)}, ticks


def build(person: int, config: str, out: str, *, cache: str, windows: int = 8000,
          transfer: bool = False, val_windows: int = 500, test_windows: int | None = None) -> str:
    """Write the training, validation and test windows for one person to ``out``."""
    out = Path(out)
    if out.exists():
        return f"S{person}: ready"
    torch.set_num_threads(1)
    logging.disable(logging.INFO)
    base = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    encoders = yaml.safe_load((ROOT / ENCODERS).read_text(encoding="utf-8"))
    base["normalisation"]["calibrate_targets"] = False        # main protocol: inputs only

    def prepare(people, calibration, recordings=None):
        cfg = copy.deepcopy(base)
        cfg["scope"]["subjects"] = list(people)
        cfg["splits"]["calibration_repetitions"] = calibration
        recordings = recordings or pipeline.load_recordings(Path(cache), list(people), cfg["scope"]["acquisitions"])
        n = windows if people != [person] or not transfer else 8000     # as scripts/09 scores transfer
        return recordings, pipeline._prepare_from(recordings, cfg, encoders, max_windows=n,
                                                  max_val_windows=val_windows, max_test_windows=test_windows)

    data = {"person": person, "windows": windows, "transfer": transfer, "protocols": {}}
    if transfer:
        _, trained = prepare([p for p in PEOPLE if p != person], [])
        data["train"], data["val"] = (_split(trained, k)[0] for k in ("train", "val"))
        data["protocols"]["train"] = trained["split_protocol"]
        del trained
    recordings, strict = prepare([person], [])
    if not transfer:
        data["train"], data["val"] = (_split(strict, k)[0] for k in ("train", "val"))
        data["protocols"]["train"] = strict["split_protocol"]
    _, calibrated = prepare([person], [1], recordings)
    for name, prepared in (("strict", strict), ("calibrated", calibrated)):
        data[name], ticks = _split(prepared, "test")
        data["protocols"][name] = prepared["split_protocol"]
    target = strict["normaliser"].get("__target__") or strict["normaliser"][person]["__target__"]
    data.update(ticks=ticks, n_ticks=int(strict["grid"].n_ticks),
                units={m: int(e.n_units) for m, e in strict["encoders"].items()},
                duty={m: strict["grid"].duty_cycle(m) for m in strict["grid"].arrivals},
                scale=np.asarray(target["scale"]), centre=np.asarray(target["centre"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, out)
    return f"S{person}: {json.dumps({k: len(data[k]['y']) for k in ('train', 'val', 'strict', 'calibrated')})}"
