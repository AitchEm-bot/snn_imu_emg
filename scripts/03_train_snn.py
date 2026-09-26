#!/usr/bin/env python
"""Train the multi-rate SNN on DB8 finger kinematics.

    python scripts/03_train_snn.py
    python scripts/03_train_snn.py --epochs 5 --max-windows 3000   # fast check

Training uses the PyTorch CUBA-LIF implementation (src/sie/models/neurons.py),
NOT lava-dl -- lava pins Python 3.10 and making it mandatory would block the whole
pipeline on one interpreter. The dynamics are the same; scripts/05_run_lava_sim.py
exports the trained weights for the hardware-faithful simulation.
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
from sie.metrics.regression import regression_report        # noqa: E402
from sie.models.snn_model import MultiRateSNN, apply_width_multiplier  # noqa: E402
from sie.train.loops import fit, run_epoch                   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--encoder-config", type=Path, default=ROOT / "configs" / "encoders.yaml")
    ap.add_argument("--snn-config", type=Path, default=ROOT / "configs" / "snn.yaml")
    ap.add_argument("--width", type=float, default=1.0,
                    help="scale every hidden layer (capacity sweep, VALIDATION.md V8). "
                         "1.0 = the nominal architecture and is bit-identical to not "
                         "passing the flag at all.")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    # Budgets are per split. --max-windows caps TRAINING only; test defaults to the
    # whole held-out acquisition because that is the reported number, and val is
    # capped because it is re-evaluated every epoch.
    ap.add_argument("--max-windows", type=int, default=6000,
                    help="training window budget (default 6000)")
    ap.add_argument("--max-val-windows", type=int, default=500,
                    help="validation window budget; runs every epoch (default 500)")
    ap.add_argument("--max-test-windows", type=int, default=None,
                    help="test window budget; default is all of the held-out acquisition")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="overrides snn.yaml -> train.seed. Seeds weight init AND the "
                         "training loop, matching scripts/07 exactly, so this run can "
                         "serve as one seed of the ablation's phase_accumulator arm.")
    ap.add_argument("--checkpoint-every-improvement", action="store_true", default=True,
                    help="write results/models/snn.ckpt whenever val R2 improves, and "
                         "resume from it if it exists (default on)")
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
    log = logging.getLogger("train-snn")

    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    if args.subjects is not None:
        data_cfg.setdefault("scope", {})["subjects"] = list(args.subjects)
    if args.calibration_repetitions is not None:
        data_cfg.setdefault("splits", {})["calibration_repetitions"] = list(
            args.calibration_repetitions)
    encoder_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    snn_cfg = yaml.safe_load(args.snn_config.read_text(encoding="utf-8"))
    # Applied HERE, before anything reads the config: the model is built from it
    # and the checkpoint stores it, so scripts/06 and 09 rebuild at the right
    # width with no changes of their own.
    snn_cfg = apply_width_multiplier(snn_cfg, args.width)

    if args.epochs is not None:
        snn_cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        snn_cfg["train"]["batch_size"] = args.batch_size
    if args.seed is not None:
        snn_cfg["train"]["seed"] = int(args.seed)
    seed = int(snn_cfg["train"].get("seed", 0))
    device = args.device or snn_cfg["train"].get("device", "cpu")

    prepared = pipeline.prepare(data_cfg, encoder_cfg, cache_dir=args.cache_dir,
                                max_windows=args.max_windows,
                                max_val_windows=args.max_val_windows,
                                max_test_windows=args.max_test_windows)
    loaders = pipeline.make_loaders(prepared, mode="snn",
                                    batch_size=int(snn_cfg["train"]["batch_size"]))
    masks = pipeline.arrival_masks(prepared["grid"])

    # The encoders decide the branch input widths. Taking them from the config
    # instead would let a theta or n_fields change silently mismatch the network.
    for modality, encoder in prepared["encoders"].items():
        if modality in snn_cfg["branches"]:
            configured = int(snn_cfg["branches"][modality]["input"])
            if configured != encoder.n_units:
                log.warning("branch %s: config says %d inputs, encoder emits %d -- "
                            "using the encoder", modality, configured, encoder.n_units)
            snn_cfg["branches"][modality]["input"] = encoder.n_units
    snn_cfg["branches"] = {m: snn_cfg["branches"][m] for m in prepared["encoders"]
                           if m in snn_cfg["branches"]}

    # Seed BEFORE the model is built. fit() seeds too, but only after construction,
    # so weight initialisation would otherwise draw from whatever global RNG state
    # the process happened to be in. scripts/07 already does this; matching it here
    # is what lets this run stand in as one seed of the phase_accumulator arm.
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MultiRateSNN(snn_cfg, encoders=prepared["encoders"], clock=prepared["clock"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("SNN: %d trainable parameters across %d branches",
             n_params, len(model.branch_names))

    ckpt_path = Path(args.out) / "models" / "snn.ckpt"
    model, history = fit(model, loaders["train"], loaders["val"], snn_cfg,
                         device=device, is_snn=True, arrival_masks=masks, tag="snn",
                         checkpoint_path=ckpt_path, resume=not args.no_resume)

    test_report, y_true, y_pred = run_epoch(
        model, loaders["test"], None, torch.nn.MSELoss(), torch.device(device),
        train=False, is_snn=True, arrival_masks=masks)

    log.info("-" * 62)
    log.info("test mean R2 (active DOFs) %.4f over %d of %d DOFs",
             test_report["mean_r2_active_dofs"], test_report["n_active_dofs"],
             test_report["n_dofs"])
    log.info("test RMSE %.4f  MAE %.4f", test_report["rmse_mean"], test_report["mae_mean"])

    out_dir = Path(args.out)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": snn_cfg,
                "branch_inputs": {m: e.n_units for m, e in prepared["encoders"].items()}},
               out_dir / "models" / "snn.pt")
    model.export_to_lava(out_dir / "models" / "snn_lava")

    (out_dir / "snn_training.json").write_text(json.dumps({
        "n_parameters": n_params,
        "best_val_r2": history["best_val_r2"],
        "test": test_report,
        "spike_report": model.spike_report(),
        "split_protocol": prepared["split_protocol"],
        "n_windows": {k: len(v) for k, v in prepared["splits"].items()},
        "duty_cycle": {m: prepared["grid"].duty_cycle(m) for m in prepared["grid"].arrivals},
    }, indent=2), encoding="utf-8")
    log.info("next: python scripts/04_train_cnn.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
