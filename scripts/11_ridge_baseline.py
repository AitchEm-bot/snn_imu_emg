#!/usr/bin/env python
"""Ridge regression on standard windowed features -- the baseline nobody ran.

    python scripts/11_ridge_baseline.py

DB8's own authors decoded finger kinematics with linear models. Before any claim
about a network -- spiking or not -- the question is how much of the accuracy a
linear decoder already gets, at essentially no compute. If the answer is "most
of it", both networks are overkill and the architecture comparison is a
comparison between two ways of overspending.

Features per 200 ms window, all standard in the EMG literature:
    EMG  (per channel)  RMS, mean absolute value, waveform length, zero crossings
    IMU  (per channel)  mean, standard deviation
Ridge is closed-form; alpha is chosen on the validation split. Same splits, same
budgets, same two test-time protocols as scripts/09, so the numbers sit in the
same table as the networks'.

Energy: the linear layer is n_features x 18 MACs per prediction, and the feature
extraction is a handful of adds per sample. Reported as an ESTIMATE alongside the
networks' figures, with the same per-operation constants, and labelled as such.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie import pipeline                                    # noqa: E402
from sie.metrics.regression import regression_report        # noqa: E402

log = logging.getLogger("ridge")

ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
E_MAC_PJ, E_AC_PJ = 4.6, 0.9            # Horowitz 2014, 45 nm; same as energy.yaml


def _emg_features(x: np.ndarray) -> np.ndarray:
    """x: [n_samples, n_channels] -> [n_channels * 4]."""
    rms = np.sqrt(np.mean(x ** 2, axis=0))
    mav = np.mean(np.abs(x), axis=0)
    wl = np.sum(np.abs(np.diff(x, axis=0)), axis=0)
    zc = np.sum(np.diff(np.signbit(x).astype(np.int8), axis=0) != 0, axis=0)
    return np.concatenate([rms, mav, wl, zc.astype(np.float64)])


def _imu_features(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x.mean(axis=0), x.std(axis=0)])


def featurise(windows, modalities):
    rows, ops = [], 0
    for w in windows:
        parts = []
        for m in modalities:
            arr = w.inputs[m].astype(np.float64)
            if m == "emg":
                parts.append(_emg_features(arr))
                ops += arr.size * 4            # rough: 4 ops per sample
            else:
                parts.append(_imu_features(arr))
                ops += arr.size * 2
        rows.append(np.concatenate(parts))
    X = np.stack(rows)
    y = np.stack([w.target for w in windows]).astype(np.float64)
    return X, y, ops / max(len(windows), 1)


def ridge_fit(X, y, alpha):
    """Closed form with bias. X standardised by the caller."""
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    n_feat = Xb.shape[1]
    reg = alpha * np.eye(n_feat)
    reg[-1, -1] = 0.0                        # do not shrink the bias
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def ridge_predict(W, X):
    return np.hstack([X, np.ones((X.shape[0], 1))]) @ W


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--encoder-config", type=Path, default=ROOT / "configs" / "encoders.yaml")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--max-windows", type=int, default=4000)
    ap.add_argument("--max-val-windows", type=int, default=500)
    ap.add_argument("--calibration-repetitions", type=int, nargs="+", default=[1])
    ap.add_argument("--subjects", nargs="+", type=int, default=None)
    ap.add_argument("--label", default="full",
                    help="arm name for the output table (full / emg_only / imu_only)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "probe" / "ridge_baseline.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    if args.subjects is not None:
        data_cfg.setdefault("scope", {})["subjects"] = list(args.subjects)
    enc_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    recs = pipeline.load_recordings(args.cache_dir, data_cfg["scope"]["subjects"],
                                    data_cfg["scope"]["acquisitions"])

    result = {"label": args.label, "max_windows": args.max_windows, "protocols": {}}
    for proto, calib in (("strict", []), ("calibrated", list(args.calibration_repetitions))):
        cfg = copy.deepcopy(data_cfg)
        cfg.setdefault("splits", {})["calibration_repetitions"] = calib
        prepared = pipeline._prepare_from(recs, cfg, enc_cfg,
                                          max_windows=args.max_windows,
                                          max_val_windows=args.max_val_windows)
        mods = list(prepared["input_modalities"])
        Xtr, ytr, _ = featurise(prepared["splits"]["train"], mods)
        Xva, yva, _ = featurise(prepared["splits"]["val"], mods)
        Xte, yte, ops_per_pred = featurise(prepared["splits"]["test"], mods)

        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd

        best = None
        for alpha in ALPHAS:
            W = ridge_fit(Xtr, ytr, alpha)
            r = regression_report(yva, ridge_predict(W, Xva))["mean_r2_active_dofs"]
            if best is None or r > best[1]:
                best = (alpha, r, W)
        alpha, val_r2, W = best
        rep = regression_report(yte, ridge_predict(W, Xte))
        r2 = np.asarray(rep["r2_per_dof"], dtype=float)

        n_feat = Xtr.shape[1]
        linear_macs = n_feat * ytr.shape[1]
        energy_nj = (linear_macs * E_MAC_PJ + ops_per_pred * E_AC_PJ) / 1000.0

        result["protocols"][proto] = {
            "alpha": alpha, "val_r2": float(val_r2),
            "test_mean_r2": float(rep["mean_r2_active_dofs"]),
            "test_median_r2": float(np.median(r2)),
            "n_dofs_above_half": int((r2 > 0.5).sum()),
            "n_features": int(n_feat),
            "linear_macs_per_prediction": int(linear_macs),
            "feature_ops_per_prediction": float(ops_per_pred),
            "energy_nj_per_prediction_estimate": float(energy_nj),
            "n_test": int(len(yte)),
            "split_protocol": prepared["split_protocol"],
        }
        log.info("%-10s alpha=%g  val %.4f  TEST mean %.4f  median %.4f  (%d feats, ~%.0f nJ)",
                 proto, alpha, val_r2, rep["mean_r2_active_dofs"], np.median(r2),
                 n_feat, energy_nj)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing[args.label] = result
    args.out.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    st, ca = result["protocols"]["strict"], result["protocols"]["calibrated"]
    print("\n" + "=" * 72)
    print(f"RIDGE BASELINE -- {args.label}  ({st['n_features']} features, "
          f"~{ca['energy_nj_per_prediction_estimate']:.0f} nJ/pred ESTIMATED)")
    print("=" * 72)
    print(f"{'protocol':>12} {'mean R2':>9} {'median':>8} {'>0.5 DOFs':>10} {'alpha':>7}")
    print("-" * 72)
    for name, r in (("strict", st), ("calibrated", ca)):
        print(f"{name:>12} {r['test_mean_r2']:>9.4f} {r['test_median_r2']:>8.4f} "
              f"{r['n_dofs_above_half']:>7}/18 {r['alpha']:>7g}")
    print("-" * 72)
    print("  Compare: SNN 0.5544 / CNN x0.25 0.6948 calibrated (RESULTS.md A.2).")
    print("  Energy is an estimate from per-op constants; feature extraction")
    print("  is counted as adds, the linear layer as MACs. Not hardware-measured.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
