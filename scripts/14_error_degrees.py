#!/usr/bin/env python
"""Score saved models in the glove's own units (R0). No training.

Same windows and protocols as scripts/09 (strict, and calibrated inputs-only).
Predictions are mapped back through the training statistics of the targets, then
scored per joint and, if --doa exists, per degree of actuation. Models already in
--out are skipped, so it can be re-run after new models are trained.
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
from sie.metrics.regression import r2_per_dof               # noqa: E402
from sie.models.cnn_baseline import Conv1dBaseline          # noqa: E402
from sie.models.snn_model import MultiRateSNN               # noqa: E402

log = logging.getLogger("degrees")


def errors(y_true, y_pred):
    mae, r2 = np.abs(y_true - y_pred).mean(axis=0), r2_per_dof(y_true, y_pred)
    return {"mae": float(mae.mean()), "median_r2": float(np.nanmedian(r2)),
            "mean_r2": float(np.nanmean(r2)), "mae_each": mae.tolist(), "r2_each": r2.tolist()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-config", type=Path, required=True)
    ap.add_argument("--encoder-config", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--subject", type=int, required=True)
    ap.add_argument("--roots", nargs="+", type=Path, required=True,
                    help="folders holding cnn_s<seed>/models and snn_s<seed>/models")
    ap.add_argument("--doa", type=Path, help="JSON, 18 x 5: glove channels to degrees of actuation")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    files = {f.resolve().relative_to(ROOT / "results" / "uni").as_posix(): f for root in args.roots
             for pattern in ("cnn_s*/models/cnn_x*.pt", "snn_s*/models/snn.pt")
             for f in sorted(root.glob(pattern))}
    files = {k: f for k, f in files.items() if k not in results}
    log.info("%d model(s) to score", len(files))
    if not files:
        return 0
    doa = np.array(json.loads(args.doa.read_text(encoding="utf-8"))) \
        if args.doa and args.doa.exists() else None

    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    enc_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    recs = pipeline.load_recordings(args.cache_dir, [args.subject], data_cfg["scope"]["acquisitions"])
    data_cfg["normalisation"]["calibrate_targets"] = False

    for label, calib in (("strict", []), ("calibrated", [1])):
        cfg = copy.deepcopy(data_cfg)
        cfg["splits"]["calibration_repetitions"] = calib
        prepared = pipeline._prepare_from(recs, cfg, enc_cfg, max_windows=8000, max_val_windows=500)
        target = prepared["normaliser"]["__target__"]
        masks = pipeline.arrival_masks(prepared["grid"])

        models = {"cnn": {}, "snn": {}}
        for key, f in files.items():
            state = torch.load(f, map_location="cpu", weights_only=False)
            if f.name == "snn.pt":
                model = MultiRateSNN(state["config"], encoders=prepared["encoders"], clock=prepared["clock"])
            else:
                model = Conv1dBaseline(state["config"], width_multiplier=state["width_multiplier"])
            model.load_state_dict(state["state_dict"])
            models[f.name[:3]][key] = model.eval()

        # One pass over the test windows per input view, shared by all models.
        for mode, group in models.items():
            if not group:
                continue
            truth, preds = [], {k: [] for k in group}
            with torch.no_grad():
                for x, y, _ in pipeline.make_loaders(prepared, mode=mode, batch_size=256)["test"]:
                    truth.append(y.numpy())
                    for key, model in group.items():
                        preds[key].append((model(x, masks) if mode == "snn" else model(x)).numpy())
            y_true = np.concatenate(truth) * target["scale"] + target["centre"]
            for key, parts in preds.items():
                y_pred = np.concatenate(parts) * target["scale"] + target["centre"]
                results.setdefault(key, {})[label] = {
                    "joints": errors(y_true, y_pred),
                    "doa": None if doa is None else errors(y_true @ doa, y_pred @ doa)}
                log.info("%-10s %s  MAE %.2f", label, key, results[key][label]["joints"]["mae"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
