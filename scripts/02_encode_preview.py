#!/usr/bin/env python
"""Encode a few windows and report what the encoders actually produce.

    python scripts/02_encode_preview.py
    python scripts/02_encode_preview.py --theta-sweep

Run this BEFORE training. Encoder sparsity determines both the energy result and
whether the network can learn at all, and both failure modes are silent: an
encoder that emits almost nothing trains to predict the mean, and one that emits
constantly gives back the entire energy argument. Neither shows up as an error.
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

from sie import pipeline                                    # noqa: E402
from sie.encoding.clock import describe_mismatch            # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--encoder-config", type=Path, default=ROOT / "configs" / "encoders.yaml")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--max-windows", type=int, default=2000,
                    help="training window budget (default 2000)")
    # A preview only reads the train loader, but prepare() materialises every
    # split, so cap them here rather than window the whole held-out acquisition
    # to look at spike rasters.
    ap.add_argument("--max-val-windows", type=int, default=500)
    ap.add_argument("--max-test-windows", type=int, default=500)
    ap.add_argument("--theta-sweep", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "encoding_preview.json")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("encode")

    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    encoder_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))

    rates = {m: s["native_rate_hz"] for m, s in data_cfg["modalities"].items()
             if s.get("role") == "input"}
    print(describe_mismatch(rates))
    print()

    prepared = pipeline.prepare(data_cfg, encoder_cfg, cache_dir=args.cache_dir,
                                max_windows=args.max_windows,
                                max_val_windows=args.max_val_windows,
                                max_test_windows=args.max_test_windows)
    grid = prepared["grid"]
    print(grid.summary())

    loaders = pipeline.make_loaders(prepared, batch_size=16, mode="snn")
    inputs, targets, _ = next(iter(loaders["train"]))

    report = {"tick_grid": {"base_rate_hz": grid.base_rate_hz, "n_ticks": grid.n_ticks,
                            "duty_cycle": {m: grid.duty_cycle(m) for m in grid.arrivals}},
              "modalities": {}}

    print()
    print(f"{'modality':<8}{'units':>7}{'ticks':>7}{'spikes/win':>12}"
          f"{'rate/unit/tick':>16}{'Hz/unit':>10}")
    print("-" * 60)
    for modality, tensor in inputs.items():
        units, ticks = tensor.shape[1], tensor.shape[2]
        per_window = float(tensor.sum()) / tensor.shape[0]
        density = float(tensor.mean())
        hz = density * grid.base_rate_hz
        print(f"{modality:<8}{units:>7}{ticks:>7}{per_window:>12.0f}"
              f"{density:>16.4f}{hz:>10.1f}")
        report["modalities"][modality] = {
            "n_units": units, "spikes_per_window": per_window,
            "density": density, "hz_per_unit": hz,
            "duty_cycle": grid.duty_cycle(modality),
        }

    total = sum(float(t.sum()) for t in inputs.values()) / next(iter(inputs.values())).shape[0]
    report["total_input_spikes_per_window"] = total
    print("-" * 60)
    print(f"{'TOTAL':<8}{'':>7}{'':>7}{total:>12.0f}")
    print()
    print("A modality's duty cycle is the fraction of ticks it is even awake on.")
    print("mag at 0.063 costs nothing on the other 94% of ticks -- that silence is")
    print("the mechanism claim C1 rests on, and it is visible here before any training.")

    if args.theta_sweep:
        print()
        print("DELTA THETA SWEEP (emg) -- sparsity against the percentile knob")
        print(f"{'percentile':>11}{'spikes/win':>12}{'Hz/unit':>10}")
        sweep = encoder_cfg.get("delta", {}).get("theta_percentile_sweep",
                                                 [70, 80, 85, 90, 95, 98])
        results = {}
        for percentile in sweep:
            cfg = json.loads(json.dumps(encoder_cfg))
            cfg.setdefault("delta", {})["theta_percentile"] = percentile
            local = pipeline.prepare(data_cfg, cfg, cache_dir=args.cache_dir,
                                     max_windows=args.max_windows,
                                     max_val_windows=args.max_val_windows,
                                     max_test_windows=args.max_test_windows)
            local_loader = pipeline.make_loaders(local, batch_size=16, mode="snn")
            batch, _, _ = next(iter(local_loader["train"]))
            emg = batch["emg"]
            per_window = float(emg.sum()) / emg.shape[0]
            hz = float(emg.mean()) * local["grid"].base_rate_hz
            print(f"{percentile:>11}{per_window:>12.0f}{hz:>10.1f}")
            results[str(percentile)] = {"spikes_per_window": per_window, "hz_per_unit": hz}
        report["theta_sweep"] = results

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s", args.out)
    log.info("next: python scripts/03_train_snn.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
