#!/usr/bin/env python
"""Score already-trained models under BOTH test-time protocols.

    python scripts/09_protocol_comparison.py

The question this exists to answer is not "which number is better" but "how much
of the cross-session loss is calibration, and how much is real". Two protocols,
same weights, same held-out session, differing only in what the inputs are
centred on:

    strict       the held-out session is normalised with A1+A2's statistics
    calibrated   repetition 1 of the held-out session re-fits the normaliser and
                 is EXCLUDED from test; repetition 2 is scored through it

NO RETRAINING. Training uses A1+A2 statistics under either protocol, so the
weights are identical and only evaluation moves. That is also what makes this a
fair comparison: nothing about the model was tuned for either condition.

Both numbers belong in the paper. The strict number is what the device does with
no calibration step, the calibrated number is what it does with one, and the gap
between them is the cost of donning the band.
"""
from __future__ import annotations

import argparse
import copy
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
from sie.models.snn_model import MultiRateSNN               # noqa: E402
from sie.train.loops import run_epoch                       # noqa: E402

log = logging.getLogger("protocol")


def _score(model, loader, *, is_snn, masks=None):
    report, *_ = run_epoch(model, loader, None, torch.nn.MSELoss(),
                           torch.device("cpu"), train=False, is_snn=is_snn,
                           arrival_masks=masks)
    r2 = np.asarray(report["r2_per_dof"], dtype=float)
    # Pre-registered metric edge (VALIDATION.md section 2, amended 2026-09-09):
    # R2 is NaN BY DESIGN for a DOF with zero variance in the scored slice, so
    # the median is taken over the DEFINED DOFs and the undefined count is
    # recorded. Identical to np.median whenever all 18 DOFs are defined --
    # true for every subject scored before the amendment. A plain median would
    # let one dead DOF turn the headline metric NaN.
    defined = np.isfinite(r2)
    return {"mean_active": float(report["mean_r2_active_dofs"]),
            "median_per_dof": float(np.nanmedian(r2)) if defined.any() else None,
            "n_undefined_dofs": int((~defined).sum()),
            "worst_dof": float(np.nanmin(r2)) if defined.any() else None,
            "n_dofs_above_half": int((r2 > 0.5).sum()),
            "rmse_mean": float(report["rmse_mean"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--encoder-config", type=Path, default=ROOT / "configs" / "encoders.yaml")
    ap.add_argument("--cnn-config", type=Path, default=ROOT / "configs" / "cnn_baseline.yaml")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--cnn-models", type=Path,
                    default=ROOT / "results" / "probe" / "cnn_xsession" / "models")
    ap.add_argument("--snn-checkpoint", type=Path,
                    default=ROOT / "results" / "probe" / "lc_snn_4000" / "models" / "snn.pt")
    ap.add_argument("--max-windows", type=int, default=4000,
                    help="MUST match the budget the models were trained at: it sets "
                         "the train subsample, which sets the encoder calibration")
    ap.add_argument("--max-val-windows", type=int, default=500)
    ap.add_argument("--calibration-repetitions", type=int, nargs="+", default=[1])
    ap.add_argument("--no-calibrate-targets", action="store_true",
                    help="under the calibrated protocol, re-centre INPUTS on the "
                         "calibration slice but keep TARGETS in training statistics "
                         "-- what a device without a glove can do. Default "
                         "re-centres both, which is what every calibrated number so "
                         "far used.")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "probe" / "protocol_comparison.json")
    ap.add_argument("--subjects", nargs="+", type=int, default=None,
                    help="overrides configs/data.yaml -> scope.subjects. One "
                         "subject per run gives the standard per-subject DB8 "
                         "protocol; several at once needs "
                         "normalisation.per_subject, or one person's EMG is "
                         "z-scored by another's amplitude.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    if args.subjects is not None:
        data_cfg.setdefault("scope", {})["subjects"] = list(args.subjects)
    enc_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    cnn_cfg = yaml.safe_load(args.cnn_config.read_text(encoding="utf-8"))

    recs = pipeline.load_recordings(args.cache_dir, data_cfg["scope"]["subjects"],
                                    data_cfg["scope"]["acquisitions"])

    payload = {"protocols": {}, "max_windows": args.max_windows,
               "calibration_repetitions": list(args.calibration_repetitions),
               "calibrate_targets": not args.no_calibrate_targets}

    for label, calib in (("strict", []),
                         ("calibrated", list(args.calibration_repetitions))):
        cfg = copy.deepcopy(data_cfg)
        cfg.setdefault("splits", {})["calibration_repetitions"] = calib
        cfg.setdefault("normalisation", {})["calibrate_targets"] = (
            not args.no_calibrate_targets)
        prepared = pipeline._prepare_from(recs, cfg, enc_cfg,
                                          max_windows=args.max_windows,
                                          max_val_windows=args.max_val_windows)
        protocol = prepared["split_protocol"]
        log.info("%s: test n=%d, calibration n=%d", label,
                 protocol["n_windows_used"]["test"],
                 protocol["n_windows_used"]["calibration"])

        entry = {"split_protocol": protocol, "cnn": {}, "snn": None}

        base = int(enc_cfg.get("clock", {}).get("base_rate_hz", 1111))
        cnn_loaders = pipeline.make_loaders(prepared, mode="cnn",
                                            target_rate_hz=base, batch_size=32)
        sample, _, _ = next(iter(cnn_loaders["train"]))
        cnn_cfg.setdefault("model", {})["input_channels"] = sample.shape[1]

        for ck in sorted(args.cnn_models.glob("cnn_x*.ckpt")):
            width = float(ck.stem.replace("cnn_x", ""))
            model = Conv1dBaseline(cnn_cfg, width_multiplier=width)
            model.load_state_dict(torch.load(ck, map_location="cpu",
                                             weights_only=False)["best_state"])
            key = "%g" % width
            entry["cnn"][key] = _score(model, cnn_loaders["test"], is_snn=False)
            log.info("  cnn x%-5g mean %+.4f  median %+.4f", width,
                     entry["cnn"][key]["mean_active"],
                     entry["cnn"][key]["median_per_dof"])

        if args.snn_checkpoint.exists():
            state = torch.load(args.snn_checkpoint, map_location="cpu",
                               weights_only=False)
            snn_cfg = state["config"]
            for modality, encoder in prepared["encoders"].items():
                if modality in snn_cfg["branches"]:
                    snn_cfg["branches"][modality]["input"] = encoder.n_units
            snn_cfg["branches"] = {m: snn_cfg["branches"][m]
                                   for m in prepared["encoders"]
                                   if m in snn_cfg["branches"]}
            model = MultiRateSNN(snn_cfg, encoders=prepared["encoders"],
                                 clock=prepared["clock"])
            model.load_state_dict(state["state_dict"])
            snn_loaders = pipeline.make_loaders(prepared, mode="snn", batch_size=32)
            masks = pipeline.arrival_masks(prepared["grid"])
            entry["snn"] = _score(model, snn_loaders["test"], is_snn=True, masks=masks)
            log.info("  snn        mean %+.4f  median %+.4f",
                     entry["snn"]["mean_active"], entry["snn"]["median_per_dof"])

        payload["protocols"][label] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    st = payload["protocols"]["strict"]
    ca = payload["protocols"]["calibrated"]
    bar = "=" * 78
    print("\n" + bar)
    print("TEST-TIME PROTOCOL COMPARISON -- same weights, same session, both scored")
    print(bar)
    head = "%12s %24s %26s" % ("model", "STRICT mean/median", "CALIBRATED mean/median")
    print(head)
    print("-" * 78)
    for k in sorted(st["cnn"], key=float):
        a, b = st["cnn"][k], ca["cnn"][k]
        print("%12s %11.4f /%10.4f %13.4f /%10.4f" % (
            "CNN x" + k, a["mean_active"], a["median_per_dof"],
            b["mean_active"], b["median_per_dof"]))
    if st["snn"] and ca["snn"]:
        a, b = st["snn"], ca["snn"]
        print("%12s %11.4f /%10.4f %13.4f /%10.4f" % (
            "SNN", a["mean_active"], a["median_per_dof"],
            b["mean_active"], b["median_per_dof"]))
    print("-" * 78)
    print("  strict     test n=%6d  calibration n=%d" % (
        st["split_protocol"]["n_windows_used"]["test"],
        st["split_protocol"]["n_windows_used"]["calibration"]))
    print("  calibrated test n=%6d  calibration n=%d" % (
        ca["split_protocol"]["n_windows_used"]["test"],
        ca["split_protocol"]["n_windows_used"]["calibration"]))
    print("\n  Both are real results. The strict column is the device with no")
    print("  calibration step; the calibrated column is the device with one.")
    print("  Report both -- the gap is the cost of donning the band.")
    print(bar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
