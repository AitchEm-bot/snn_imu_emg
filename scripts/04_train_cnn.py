#!/usr/bin/env python
"""Train the CNN baseline -- the "standard AI" side of the research question.

    python scripts/04_train_cnn.py
    python scripts/04_train_cnn.py --width-sweep 0.5 1.0 2.0

It gets the resample_common view: all four streams upsampled to 1111 Hz. That is
not a handicap; it is what a synchronous architecture must do with sensors at
1111, 148 and 74 Hz, and it is the cost the SNN claims to avoid.

The width sweep exists because energy may only be compared at MATCHED accuracy
(energy.yaml -> fairness.max_r2_gap). Comparing a big SNN with a small CNN, or the
reverse, measures capacity rather than architecture.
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
from sie.models.cnn_baseline import Conv1dBaseline          # noqa: E402
from sie.train.loops import fit, run_epoch                   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--encoder-config", type=Path, default=ROOT / "configs" / "encoders.yaml")
    ap.add_argument("--cnn-config", type=Path, default=ROOT / "configs" / "cnn_baseline.yaml")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    # Per-split budgets. Must match scripts/03 for the SNN-vs-CNN comparison to
    # be on the same windows -- the fairness gate compares their test R^2.
    ap.add_argument("--max-windows", type=int, default=6000,
                    help="training window budget (default 6000)")
    ap.add_argument("--max-val-windows", type=int, default=500,
                    help="validation window budget; runs every epoch (default 500)")
    ap.add_argument("--max-test-windows", type=int, default=None,
                    help="test window budget; default is all of the held-out acquisition")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--width-sweep", nargs="+", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="overrides cnn_baseline.yaml -> train.seed. Seeds weight init "
                         "AND the training loop, mirroring scripts/03, so multi-seed "
                         "sweeps measure run-to-run spread on both architectures alike.")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore any existing checkpoint and start from scratch")
    ap.add_argument("--calibration-repetitions", type=int, nargs="*", default=None,
                    help="overrides configs/data.yaml -> splits.calibration_repetitions. "
                         "Repetitions of the test acquisition spent re-fitting the "
                         "normaliser and excluded from test. Pass with no values for "
                         "the strict (uncalibrated) protocol.")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--subjects", nargs="+", type=int, default=None,
                    help="overrides configs/data.yaml -> scope.subjects. One "
                         "subject per run gives the standard per-subject DB8 "
                         "protocol; several at once needs "
                         "normalisation.per_subject, or one person's EMG is "
                         "z-scored by another's amplitude.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("train-cnn")

    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    if args.subjects is not None:
        data_cfg.setdefault("scope", {})["subjects"] = list(args.subjects)
    if args.calibration_repetitions is not None:
        data_cfg.setdefault("splits", {})["calibration_repetitions"] = list(
            args.calibration_repetitions)
    encoder_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    cnn_cfg = yaml.safe_load(args.cnn_config.read_text(encoding="utf-8"))
    train_cfg = cnn_cfg.setdefault("train", {})
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    train_cfg.setdefault("epochs", 30)
    if args.seed is not None:
        train_cfg["seed"] = int(args.seed)
    seed = int(train_cfg.get("seed", 0))

    prepared = pipeline.prepare(data_cfg, encoder_cfg, cache_dir=args.cache_dir,
                                max_windows=args.max_windows,
                                max_val_windows=args.max_val_windows,
                                max_test_windows=args.max_test_windows)
    base_rate = int(encoder_cfg.get("clock", {}).get("base_rate_hz", 1111))
    loaders = pipeline.make_loaders(prepared, mode="cnn", target_rate_hz=base_rate,
                                    batch_size=int(train_cfg.get("batch_size", 32)))

    sample, _, _ = next(iter(loaders["train"]))
    in_channels, n_samples = sample.shape[1], sample.shape[2]
    log.info("common-rate view: %d channels x %d samples @ %d Hz",
             in_channels, n_samples, base_rate)
    log.info("  (mag contributes ~%d interpolated samples per measured one)",
             round(base_rate / data_cfg["modalities"]["mag"]["native_rate_hz"]) - 1)
    cnn_cfg.setdefault("model", {})["input_channels"] = in_channels

    widths = args.width_sweep or [1.0]
    results = {}
    for width in widths:
        # Seed BEFORE construction, as scripts/03 and 07 do: fit() seeds only
        # after, so initialisation would otherwise draw from whatever state the
        # previous width left behind -- widths later in the sweep would not be
        # reproducible in isolation.
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = Conv1dBaseline(cnn_cfg, width_multiplier=width)
        log.info("width x%.2f: %d parameters", width, model.n_parameters())
        ckpt_path = Path(args.out) / "models" / f"cnn_x{width:g}.ckpt"
        model, history = fit(model, loaders["train"], loaders["val"], cnn_cfg,
                             device=args.device, is_snn=False, tag=f"cnn-x{width:g}",
                             checkpoint_path=ckpt_path, resume=not args.no_resume)
        test_report, *_ = run_epoch(model, loaders["test"], None, torch.nn.MSELoss(),
                                    torch.device(args.device), train=False)
        log.info("  test mean R2 (active) %.4f", test_report["mean_r2_active_dofs"])
        results[f"{width:g}"] = {
            "width_multiplier": width,
            "n_parameters": model.n_parameters(),
            "best_val_r2": history["best_val_r2"],
            "test": test_report,
            "input_channels": in_channels,
            "input_samples": n_samples,
        }
        out_dir = Path(args.out) / "models"
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": cnn_cfg,
                    "width_multiplier": width}, out_dir / f"cnn_x{width:g}.pt")

    # MERGE, do not overwrite. The width sweep is the mechanism for finding an
    # accuracy-matched operating point, and it is naturally run incrementally --
    # discovering the SNN landed at 0.82 and then training narrower CNNs to
    # bracket it. Overwriting throws away the widths already measured, so the
    # fairness gate loses the very comparison it exists to make.
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) / "cnn_training.json"
    merged = {}
    if out_path.exists():
        merged = json.loads(out_path.read_text(encoding="utf-8"))
    merged.update(results)
    # Widths accumulate across incremental runs, so the protocol is recorded once
    # at the top rather than per width. A merge that mixes protocols is a bug --
    # the fairness gate would then match the SNN against a CNN measured on a
    # different test set.
    merged["__split_protocol__"] = prepared["split_protocol"]
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    log.info("cnn_training.json now holds widths: %s",
             ", ".join(sorted((k for k in merged if not k.startswith("__")), key=float)))
    log.info("next: python scripts/06_energy_latency_report.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
