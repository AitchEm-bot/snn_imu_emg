#!/usr/bin/env python
"""The answer to the second half of the research question: energy and latency.

    python scripts/06_energy_latency_report.py

Counts SynOps for the SNN and MACs for the CNN, converts both with the SAME
published constants, and refuses to report a ratio unless the two models are
within energy.yaml -> fairness.max_r2_gap of each other on accuracy.

THAT REFUSAL IS THE POINT. Any architecture can be made cheaper by being worse.
An energy ratio between models of different accuracy measures the accuracy
difference, and it is the easiest number in this field to quote misleadingly.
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

from sie import pipeline                                       # noqa: E402
from sie.metrics import energy as energy_mod                   # noqa: E402
from sie.metrics import macs as macs_mod                       # noqa: E402
from sie.metrics.synops import SynOpsCounter, firing_rate_summary  # noqa: E402
from sie.metrics.latency import algorithmic_latency, measure_wall_clock  # noqa: E402
from sie.models.cnn_baseline import Conv1dBaseline             # noqa: E402
from sie.models.snn_model import MultiRateSNN                  # noqa: E402
from sie.neuromorphic.run_sim import simulation_status         # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--encoder-config", type=Path, default=ROOT / "configs" / "encoders.yaml")
    ap.add_argument("--energy-config", type=Path, default=ROOT / "configs" / "energy.yaml")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--max-windows", type=int, default=1000)
    ap.add_argument("--batches", type=int, default=6)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("energy")

    energy_cfg = yaml.safe_load(args.energy_config.read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    encoder_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    results_dir = Path(args.results)

    snn_ckpt = results_dir / "models" / "snn.pt"
    if not snn_ckpt.exists():
        log.error("no trained SNN -- run scripts/03_train_snn.py")
        return 1
    snn_state = torch.load(snn_ckpt, map_location="cpu", weights_only=False)

    prepared = pipeline.prepare(data_cfg, encoder_cfg, cache_dir=args.cache_dir,
                                max_windows=args.max_windows)
    masks = pipeline.arrival_masks(prepared["grid"])
    snn_loader = pipeline.make_loaders(prepared, mode="snn", batch_size=16)["test"]

    model = MultiRateSNN(snn_state["config"], encoders=prepared["encoders"],
                         clock=prepared["clock"])
    model.load_state_dict(snn_state["state_dict"])
    model.eval()

    # ------------------------------------------------------------- SNN SynOps
    # Explicit layer pairing, not a graph walk: each spiking layer is registered
    # against the weight layer its spikes actually feed.
    log.info("counting SynOps over %d batches ...", args.batches)
    counter = SynOpsCounter()
    for spiking, weights, name in model.synops_pairs():
        counter.register(spiking, weights, name=name)

    n_predictions = 0
    encoder_spikes = {m: 0.0 for m in model.branch_names}
    with torch.no_grad(), counter:
        for i, (inputs, targets, _) in enumerate(snn_loader):
            if i >= args.batches:
                break
            model(inputs, masks)
            n_predictions += targets.shape[0]
            # INPUT spikes, for the encoder->first-layer cost. These synapses have
            # no spiking module upstream, so no hook sees them; without this they
            # are missing from the total entirely, and they are the LARGEST term.
            for modality in model.branch_names:
                encoder_spikes[modality] += float(inputs[modality].sum())

    synops_report = counter.report(n_predictions=n_predictions)
    per_prediction = synops_report.per_prediction()

    # Encoder fan-out is the width of each branch's FIRST weight layer.
    encoder_fanouts = {m: float(model.branches[m].weight_layers[0].out_features)
                       for m in model.branch_names}
    encoder_synops_total = sum(encoder_spikes[m] * encoder_fanouts[m]
                               for m in model.branch_names)
    encoder_synops_per_pred = encoder_synops_total / max(n_predictions, 1)

    hidden_synops = per_prediction["synops_per_prediction"]
    log.info("  hidden  %.3e SynOps/prediction", hidden_synops)
    log.info("  encoder %.3e SynOps/prediction  (%.2fx the hidden term)",
             encoder_synops_per_pred,
             encoder_synops_per_pred / hidden_synops if hidden_synops else float("nan"))
    log.info("  neuron updates %.3e/prediction (gated ticks excluded)",
             per_prediction["neuron_updates_per_prediction"])
    log.info("\n%s", firing_rate_summary(synops_report))
    for problem in synops_report.check_rates():
        log.error("  IMPOSSIBLE FIRING RATE -- %s", problem)

    # The fusion -> readout synapses are ALREADY counted as SynOps (fusion.L0 is
    # paired against readout.weights). Costing them again as a dense MAC array
    # would double-count them, and would wrongly assume graded input where the
    # input is binary spikes. So the readout contributes no extra MACs here.
    readout_macs_per_pred = 0.0

    # ---------------------------------------------------------------- CNN MACs
    cnn_results = {}
    cnn_json = results_dir / "cnn_training.json"
    cnn_trained = json.loads(cnn_json.read_text(encoding="utf-8")) if cnn_json.exists() else {}
    for width_key, payload in cnn_trained.items():
        cnn_cfg = torch.load(results_dir / "models" / f"cnn_x{width_key}.pt",
                             map_location="cpu", weights_only=False)["config"]
        cnn = Conv1dBaseline(cnn_cfg, width_multiplier=float(width_key))
        mac_report = macs_mod.count_macs(
            cnn, (payload["input_channels"], payload["input_samples"]))
        cnn_results[width_key] = {"macs_per_prediction": float(mac_report.total), **payload}
        log.info("  CNN x%s: %.3e MACs per prediction", width_key, mac_report.total)

    # ---------------------------------------------------------------- energy
    # ONE TECHNOLOGY NODE FOR THE COMPARISON.
    # Loihi is 14 nm and has no dense MAC datapath, so E_MAC is undefined there --
    # energy.EnergyConstants.loihi1() literally sets it to NaN. Costing the SNN on
    # Loihi and the CNN on 45 nm CMOS and then dividing compares two process nodes
    # as much as two architectures, and on these counts it flips the sign of the
    # result. The head-to-head therefore runs on 45 nm for BOTH; the Loihi figure
    # is reported separately as a hardware anchor, never as a ratio numerator.
    cmos = energy_mod.EnergyConstants.cmos_45nm()
    loihi = energy_mod.EnergyConstants.loihi1()

    snn_r2 = snn_state.get("test_r2")
    if snn_r2 is None:
        training = json.loads((results_dir / "snn_training.json").read_text(encoding="utf-8"))
        snn_r2 = training["test"]["mean_r2_active_dofs"]

    snn_cmos = energy_mod.snn_energy(
        synops_report, constants=cmos,
        encoder_synops_per_pred=encoder_synops_per_pred,
        readout_macs_per_pred=readout_macs_per_pred,
        accuracy=float(snn_r2), model_name="multi-rate SNN @45nm")
    snn_loihi = energy_mod.snn_energy(
        synops_report, constants=loihi,
        encoder_synops_per_pred=encoder_synops_per_pred,
        readout_macs_per_pred=0.0,
        accuracy=float(snn_r2), model_name="multi-rate SNN @Loihi1")

    # ---------------------------------------------------------------- latency
    base_rate = int(encoder_cfg.get("clock", {}).get("base_rate_hz", 1111))
    latency = algorithmic_latency(200.0, prepared["grid"].n_ticks, base_rate)
    wall = measure_wall_clock(
        lambda x: model(x, masks),
        [(inputs,) for i, (inputs, _, _) in enumerate(snn_loader) if i < 8],
        device="cpu")
    latency.wall_clock_ms_per_sample = wall.get("wall_clock_ms_per_sample")
    latency.wall_clock_device = "cpu (simulation)"
    latency.n_samples_timed = wall.get("n_samples_timed", 0)

    # ----------------------------------------------------------- the verdict
    payload = {
        "snn": {
            "hidden_synops_per_prediction": hidden_synops,
            "encoder_synops_per_prediction": encoder_synops_per_pred,
            "total_synops_per_prediction": hidden_synops + encoder_synops_per_pred,
            "neuron_updates_per_prediction": per_prediction["neuron_updates_per_prediction"],
            "spikes_per_prediction": per_prediction["spikes_per_prediction"],
            "energy_pj_per_prediction_45nm": snn_cmos.total_pj,
            "energy_pj_per_prediction_loihi1": snn_loihi.total_pj,
            "mean_r2_active_dofs": float(snn_r2),
            "n_predictions_counted": n_predictions,
            "sparsity_per_layer": synops_report.sparsity_table(),
            "duty_cycle": {m: prepared["grid"].duty_cycle(m)
                           for m in prepared["grid"].arrivals},
            "max_windows_used": args.max_windows,
        },
        "cnn": cnn_results,
        "constants": {"comparison_basis": "45nm CMOS for BOTH models",
                      "cmos_45nm": vars(cmos), "loihi1": vars(loihi)},
        "latency": {
            "algorithmic_ms": latency.algorithmic_ms,
            "window_ms": latency.window_ms,
            "n_ticks": latency.n_ticks,
            "tick_ms": latency.tick_ms,
            "note": "ticks span the window; they are NOT added to it",
            "wall_clock_ms_per_sample": latency.wall_clock_ms_per_sample,
            "wall_clock_caveat": "simulation wall clock, NOT hardware latency",
        },
        "lava_simulation": simulation_status(),
        "estimate_disclaimer": energy_cfg.get(
            "estimate_disclaimer",
            "Energy is ESTIMATED from published per-operation figures, not measured "
            "on hardware."),
    }

    comparisons = []
    max_gap = float((energy_cfg.get("fairness") or {}).get("max_r2_gap", 0.02))
    for width_key, cnn_payload in cnn_results.items():
        cnn_r2 = float(cnn_payload["test"]["mean_r2_active_dofs"])
        cnn_result = energy_mod.ann_energy(
            cnn_payload["macs_per_prediction"], constants=cmos,
            accuracy=cnn_r2, model_name=f"CNN x{width_key}")
        gap = abs(float(snn_r2) - cnn_r2)
        entry = {
            "cnn_width": width_key,
            "snn_r2": float(snn_r2), "cnn_r2": cnn_r2, "r2_gap": gap,
            "snn_energy_pj_45nm": snn_cmos.total_pj,
            "cnn_energy_pj_45nm": cnn_result.total_pj,
            "fair": gap <= max_gap,
        }
        if entry["fair"]:
            entry["energy_ratio_cnn_over_snn"] = (
                cnn_result.total_pj / snn_cmos.total_pj if snn_cmos.total_pj else None)
        else:
            entry["energy_ratio_cnn_over_snn"] = None
            entry["why_withheld"] = (
                f"R2 gap {gap:.3f} exceeds the {max_gap} fairness limit. An energy "
                "ratio between models of different accuracy measures the accuracy "
                "difference, not the architecture."
            )
            # Reported anyway, clearly labelled, because withholding it entirely
            # invites someone to compute it themselves without the caveat.
            entry["ratio_if_accuracy_were_matched"] = (
                cnn_result.total_pj / snn_cmos.total_pj if snn_cmos.total_pj else None)
        comparisons.append(entry)
    payload["comparisons"] = comparisons

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    (results_dir / "energy_latency.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")

    print()
    print("=" * 78)
    print("ENERGY AND LATENCY")
    print("=" * 78)
    print(f"  SynOps/prediction   hidden {hidden_synops:.3e} + encoder "
          f"{encoder_synops_per_pred:.3e} = {hidden_synops + encoder_synops_per_pred:.3e}")
    print(f"  neuron updates      {per_prediction['neuron_updates_per_prediction']:.3e}"
          "  (gated ticks excluded)")
    print()
    print(f"  SNN @ 45nm CMOS     {snn_cmos.total_pj / 1000:10.1f} nJ/prediction   "
          f"R2 {float(snn_r2):.4f}")
    print(f"  SNN @ Loihi 1       {snn_loihi.total_pj / 1000:10.1f} nJ/prediction   "
          "(14nm anchor -- NOT a ratio numerator)")
    if not cnn_results:
        print("  CNN  not trained yet -- run scripts/04_train_cnn.py")
    for entry in comparisons:
        print(f"  CNN x{entry['cnn_width']} @ 45nm    "
              f"{entry['cnn_energy_pj_45nm'] / 1000:10.1f} nJ/prediction   "
              f"R2 {entry['cnn_r2']:.4f}   gap {entry['r2_gap']:.4f}")
        if entry["fair"]:
            print(f"       -> {entry['energy_ratio_cnn_over_snn']:.1f}x  "
                  "(accuracy-matched, ratio reportable)")
        else:
            print(f"       -> RATIO WITHHELD (would be "
                  f"{entry['ratio_if_accuracy_were_matched']:.1f}x): "
                  f"{entry['why_withheld']}")
    print()
    print(latency.summary())
    print()
    print(f"  {payload['estimate_disclaimer']}")
    if not payload["lava_simulation"]["available"]:
        print(f"  {payload['lava_simulation']['impact']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
