"""Run several of the original scripts for one person without rebuilding the data.

    python extra_runs/cnn_worker.py job.json

scripts/04 and scripts/09 each spend longer loading, windowing and resampling than
training a small CNN. This runs them unchanged, one after another in one process,
and keeps three things in memory between them: the recordings, the prepared
windows, and the resampled input tensors (on the GPU for training, if there is
one). Window order, starting weights and the training loop are untouched: on a
CPU the trained CNN is identical to the one the script gives on its own
(tests/test_extra_runs.py).
"""
from __future__ import annotations

import copy
import functools
import json
import logging
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import batched
from plan import ROOT

sys.path.insert(0, str(ROOT / "src"))

from sie import pipeline                                     # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() and not os.environ.get("SIE_CNN_CPU") else "cpu"


class _Rows:
    """Stands in for a dataset: the loader draws row numbers, the tensors are indexed at once."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def install_caches(test_windows=None):
    load, prepare_from, make = pipeline.load_recordings, pipeline._prepare_from, pipeline.make_loaders
    recordings, prepared_sets = {}, {}

    @functools.wraps(load)
    def load_recordings(cache_dir, subjects, acquisitions, **kw):
        key = (str(cache_dir), tuple(subjects), tuple(acquisitions), str(kw))
        if key not in recordings:
            recordings.clear()
            prepared_sets.clear()
            recordings[key] = load(cache_dir, subjects, acquisitions, **kw)
        return recordings[key]

    @functools.wraps(prepare_from)
    def _prepare(recs, data_cfg, encoder_cfg, **kw):
        cfg = copy.deepcopy(data_cfg)
        # With nothing to calibrate on, these two settings do nothing; without
        # this the same windows would be built once per script.
        if not cfg.get("splits", {}).get("calibration_repetitions"):
            cfg.setdefault("splits", {})["calibration_repetitions"] = []
            cfg.setdefault("normalisation", {})["calibrate_targets"] = False
        kw = {k: v for k, v in kw.items() if v is not None}
        if test_windows:
            kw["max_test_windows"] = test_windows
        key = json.dumps([id(recs), cfg, encoder_cfg, kw], sort_keys=True, default=str)
        if key not in prepared_sets:
            prepared_sets[key] = prepare_from(recs, data_cfg, encoder_cfg, **kw)
        return prepared_sets[key]

    def make_loaders(prepared, batch_size=32, mode="snn", target_rate_hz=1111, num_workers=0):
        if mode != "cnn":
            return make(prepared, batch_size, mode, target_rate_hz, num_workers)
        store = prepared.setdefault("_tensors", {})

        def tensors(split):
            if split not in store:
                windows = prepared["splits"][split]
                x = torch.from_numpy(batched.common_rate(windows, prepared["clock"], target_rate_hz))
                y = torch.from_numpy(np.stack([w.target for w in windows]).astype(np.float32))
                label = torch.tensor([int(w.label) for w in windows])
                store[split] = tuple(t.to(DEVICE) if split in ("train", "val") else t for t in (x, y, label))
            return store[split]

        def pick(split, rows):
            if split == "train" and prepared["splits"]["calibration"]:
                # scripts/09 only looks at one batch here, to read its shape.
                windows = [prepared["splits"][split][i] for i in rows]
                return torch.from_numpy(batched.common_rate(windows, prepared["clock"], target_rate_hz)), None, None
            x, y, label = tensors(split)
            rows = torch.tensor(rows, device=x.device)
            return x[rows], y[rows], label[rows]

        return {split: DataLoader(_Rows(len(windows)), batch_size=batch_size, shuffle=split == "train",
                                  collate_fn=functools.partial(pick, split),
                                  drop_last=split == "train" and len(windows) > batch_size)
                for split, windows in prepared["splits"].items() if windows}

    pipeline.load_recordings, pipeline._prepare_from, pipeline.make_loaders = load_recordings, _prepare, make_loaders


def run_script(argv, log: Path) -> bool:
    """Run ``argv`` = [script, args...] as if from the command line, output to ``log``."""
    log.parent.mkdir(parents=True, exist_ok=True)
    keep = sys.argv, sys.stdout, sys.stderr
    with log.open("a", encoding="utf-8") as fh:
        sys.argv, sys.stdout, sys.stderr = argv, fh, fh
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)               # or the next script logs to this file
        print(f"$ {' '.join(argv)}   [{DEVICE}, torch {torch.__version__}]")
        try:
            runpy.run_path(argv[0], run_name="__main__")
            return True
        except SystemExit as stop:
            return not stop.code
        except Exception:                                     # noqa: BLE001 -- recorded; the queue goes on
            traceback.print_exc()
            return False
        finally:
            for handler in logging.root.handlers[:]:
                logging.root.removeHandler(handler)
            sys.argv, sys.stdout, sys.stderr = keep


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    os.chdir(ROOT)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    install_caches(job.get("test_windows"))
    failed, started = 0, time.time()
    for step in job["steps"]:
        if Path(step["out"]).exists():
            continue
        argv = [DEVICE if x == "{device}" else x for x in step["argv"]]
        if not run_script(argv, Path(step["log"])):
            failed += 1
            print(f"FAILED {step['out']} -- see {step['log']}", flush=True)
    print(f"{job['name']}: {len(job['steps'])} step(s), {failed} failed, {(time.time() - started) / 60:.1f} min", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
