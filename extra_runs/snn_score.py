"""Score trained spiking networks and count their spikes, in the original file formats.

Writes what scripts/09 (accuracy) and scripts/06 (energy) would, so every script
that reads those files works on these too. The formulas come from src/sie; only
the forward pass is the stacked one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from plan import ROOT
from stacked_snn import StackedSNN, build_model, predict

sys.path.insert(0, str(ROOT / "src"))

from sie.metrics import energy as energy_mod                # noqa: E402
from sie.metrics.regression import r2_per_dof, regression_report  # noqa: E402
from sie.metrics.synops import LayerCount, SynOpsReport     # noqa: E402


def _entry(y, pred, scale, centre):
    """scripts/09's score, plus the error in the glove's own units (scripts/14)."""
    report = regression_report(y, pred)
    r2 = np.asarray(report["r2_per_dof"], float)
    ok = np.isfinite(r2)
    true, guess = y * scale + centre, pred * scale + centre
    mae, each = np.abs(true - guess).mean(0), r2_per_dof(true, guess)
    glove = {"mae": float(mae.mean()), "median_r2": float(np.nanmedian(each)),
             "mean_r2": float(np.nanmean(each)), "mae_each": mae.tolist(), "r2_each": each.tolist()}
    return report, {"mean_active": float(report["mean_r2_active_dofs"]),
                    "median_per_dof": float(np.nanmedian(r2)) if ok.any() else None,
                    "n_undefined_dofs": int((~ok).sum()),
                    "worst_dof": float(np.nanmin(r2)) if ok.any() else None,
                    "n_dofs_above_half": int((r2 > 0.5).sum()),
                    "rmse_mean": float(report["rmse_mean"])}, glove


def _energy(model, counts, i, n, data, r2):
    """scripts/06's SNN block from the spike totals of model ``i`` over ``n`` predictions."""
    layers = {}
    for spiking, weights, name in model.synops_pairs():
        sensor = name.split(".")[1] if name.startswith("branch.") else None
        steps = len(data["ticks"][sensor]) if sensor else data["n_ticks"]
        layers[name] = LayerCount(name=name, n_neurons=spiking.n_neurons, fanout=float(weights.out_features),
                                  spikes=float(counts[name][i]), timesteps=steps, samples=n)
    report = SynOpsReport(layers=layers, n_predictions=n)
    if report.check_rates():
        raise ValueError(report.check_rates())
    encoder = sum(float(counts[f"input.{m}"][i]) * model.branches[m].weight_layers[0].out_features
                  for m in model.branch_names) / n
    per = report.per_prediction()
    cost = {k: energy_mod.snn_energy(report, constants=c, encoder_synops_per_pred=encoder,
                                     readout_macs_per_pred=0.0, accuracy=r2).total_pj
            for k, c in (("45nm", energy_mod.EnergyConstants.cmos_45nm()),
                         ("loihi1", energy_mod.EnergyConstants.loihi1()))}
    return {"hidden_synops_per_prediction": per["synops_per_prediction"],
            "encoder_synops_per_prediction": encoder,
            "total_synops_per_prediction": per["synops_per_prediction"] + encoder,
            "neuron_updates_per_prediction": per["neuron_updates_per_prediction"],
            "spikes_per_prediction": per["spikes_per_prediction"],
            "energy_pj_per_prediction_45nm": cost["45nm"],
            "energy_pj_per_prediction_loihi1": cost["loihi1"],
            "mean_r2_active_dofs": r2, "n_predictions_counted": n,
            "sparsity_per_layer": report.sparsity_table(), "duty_cycle": data["duty"],
            "counted_whole_test_set": True}


def score(states: list[dict], cfg: dict, data: dict, device) -> list[dict]:
    """Score networks of one shape on one person. ``states`` are state dicts."""
    models = [build_model(cfg, 0) for _ in states]
    for m, s in zip(models, states):
        m.load_state_dict(s)
    net = StackedSNN(models, data["ticks"], data["n_ticks"], device)
    out = [{"protocols": {}, "glove": {}} for _ in states]
    for name in ("strict", "calibrated"):
        y = data[name]["y"].numpy()
        pred, counts = predict(net, data[name]["x"], count=name == "calibrated")
        for i, o in enumerate(out):
            report, entry, o["glove"][name] = _entry(y, pred[i], data["scale"], data["centre"])
            o["protocols"][name] = {"split_protocol": data["protocols"][name], "cnn": {}, "snn": entry}
            if name == "strict":
                o["test"] = report
            else:
                o["energy"] = _energy(models[i], counts, i, len(y), data, o["test"]["mean_r2_active_dofs"])
    return out


def write(result: dict, tree: Path, person: int, seed: int) -> None:
    """protocol_*.io.json and energy_*.json, energy last: its presence means "done"."""
    (tree / f"protocol_s{person}.seed{seed}.io.json").write_text(json.dumps(
        {"protocols": result["protocols"], "max_windows": 8000, "calibration_repetitions": [1],
         "calibrate_targets": False, "glove_units": result["glove"],
         "scored_by": "extra_runs/snn_score.py"}, indent=2), encoding="utf-8")
    (tree / f"energy_s{person}.seed{seed}.json").write_text(json.dumps(
        {"snn": result["energy"], "cnn": {}, "scored_by": "extra_runs/snn_score.py",
         "estimate_disclaimer": "Energy is ESTIMATED from published per-operation figures, not measured."},
        indent=2), encoding="utf-8")
