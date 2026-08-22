#!/usr/bin/env python
"""The C1 ablation: does multi-rate encoding actually buy anything?

    python scripts/07_ablation_rates.py

Three arms, identical everywhere else:

    phase_accumulator   each modality on its own arrival clock  (the claim)
    resample_common     everything upsampled to 1111 Hz          (the control)
    downsample_common   everything decimated to 74 Hz            (the other control)

IF THE CONTROLS MATCH OR BEAT THE CLAIM ON THE ACCURACY-PER-JOULE PLANE, CLAIM C1
IS NOT SUPPORTED, AND THAT IS THE RESULT. This script exists to be capable of
falsifying the project's central contribution; an ablation that can only confirm
is not an ablation.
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
from sie.models.snn_model import MultiRateSNN               # noqa: E402
from sie.metrics.synops import SynOpsCounter                 # noqa: E402
from sie.train.loops import fit, run_epoch                   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--encoder-config", type=Path, default=ROOT / "configs" / "encoders.yaml")
    ap.add_argument("--snn-config", type=Path, default=ROOT / "configs" / "snn.yaml")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--max-windows", type=int, default=3000,
                    help="training window budget per arm (default 3000)")
    ap.add_argument("--max-val-windows", type=int, default=500)
    ap.add_argument("--max-test-windows", type=int, default=None,
                    help="test window budget; default is all of the held-out acquisition")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--arms", nargs="+",
                    default=["phase_accumulator", "resample_common", "downsample_common"])
    ap.add_argument("--seed", type=int, default=None,
                    help="overrides snn.yaml -> train.seed. Seeds weight init AND the "
                         "training loop, so a multi-seed sweep measures run-to-run "
                         "spread rather than one arbitrary initialisation.")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto = cuda when available. NOTE: this model is a 222-tick "
                         "Python loop over ~9 small layers, so it is kernel-launch "
                         "bound; measured on this machine CUDA runs 953 ms/batch32 "
                         "against 571 ms single-threaded on CPU. CPU throughput is "
                         "flat in thread count, so the fast way to run a sweep is N "
                         "single-threaded CPU processes in parallel, not cuda.")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore any existing checkpoint and start from scratch")
    ap.add_argument("--calibration-repetitions", type=int, nargs="*", default=None,
                    help="overrides configs/data.yaml -> splits.calibration_repetitions. "
                         "Repetitions of the test acquisition spent re-fitting the "
                         "normaliser and excluded from test. Pass with no values for "
                         "the strict (uncalibrated) protocol.")
    # Encoder overrides, for the SNN sweep the CNN already had (RESULTS.md A.8).
    # Applied to every arm in this run so arms stay comparable with each other.
    ap.add_argument("--n-fields", type=int, default=None,
                    help="override encoders.yaml -> rate.n_fields (IMU receptive fields; "
                         "sets ~87%% of the encoder SynOps)")
    ap.add_argument("--theta-percentile", type=float, default=None,
                    help="override encoders.yaml -> delta.theta_percentile (EMG threshold)")
    ap.add_argument("--base-rate", type=int, default=None,
                    help="override encoders.yaml -> clock.base_rate_hz for the "
                         "phase_accumulator arm; inputs faster than it are resampled "
                         "down, slower ones keep their gating")
    ap.add_argument("--save-model", action="store_true",
                    help="write <out-stem>.<arm>.s<seed>.pt and the encoder config "
                         "used, so scripts/09 can re-score the run under other protocols")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "ablation_rates.json")
    ap.add_argument("--subjects", nargs="+", type=int, default=None,
                    help="overrides configs/data.yaml -> scope.subjects. One "
                         "subject per run gives the standard per-subject DB8 "
                         "protocol; several at once needs "
                         "normalisation.per_subject, or one person's EMG is "
                         "z-scored by another's amplitude.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("ablation")

    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    if args.subjects is not None:
        data_cfg.setdefault("scope", {})["subjects"] = list(args.subjects)
    if args.calibration_repetitions is not None:
        data_cfg.setdefault("splits", {})["calibration_repetitions"] = list(
            args.calibration_repetitions)
    encoder_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    snn_cfg = yaml.safe_load(args.snn_config.read_text(encoding="utf-8"))
    snn_cfg["train"]["epochs"] = args.epochs
    if args.seed is not None:
        snn_cfg["train"]["seed"] = int(args.seed)
    seed = int(snn_cfg["train"]["seed"])

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device: %s   seed: %d", device, seed)

    results = {}
    for arm in args.arms:
        log.info("=" * 62)
        log.info("ARM: %s", arm)
        local_encoder = json.loads(json.dumps(encoder_cfg))
        if args.n_fields is not None:
            local_encoder.setdefault("rate", {})["n_fields"] = int(args.n_fields)
        if args.theta_percentile is not None:
            local_encoder.setdefault("delta", {})["theta_percentile"] = float(args.theta_percentile)
        if args.base_rate is not None and arm == "phase_accumulator":
            local_encoder.setdefault("clock", {})["base_rate_hz"] = int(args.base_rate)

        # Identical budgets across arms, or the arms differ by how much data they
        # saw as well as by how they clock it, and the comparison means nothing.
        budgets = dict(max_windows=args.max_windows,
                       max_val_windows=args.max_val_windows,
                       max_test_windows=args.max_test_windows)

        try:
            if arm == "phase_accumulator":
                prepared = pipeline.prepare(
                    data_cfg, local_encoder, cache_dir=args.cache_dir, **budgets)
            elif arm == "resample_common":
                # Everything UP to the fastest rate. The slow streams now arrive on
                # every tick and the network pays for every one -- that is the cost
                # a synchronous architecture cannot avoid, and it is what C1 claims
                # to escape. The data is genuinely resampled, not relabelled.
                local_encoder.setdefault("clock", {})["strategy"] = "resample_common"
                local_encoder["clock"]["base_rate_hz"] = 1111
                prepared = pipeline.prepare_retimed(
                    data_cfg, local_encoder, cache_dir=args.cache_dir,
                    target_rate_hz=1111, **budgets)
            elif arm == "downsample_common":
                # Everything DOWN to the slowest rate. Cheap, but EMG bandwidth is
                # gone -- and EMG is where the finger-movement information lives.
                local_encoder.setdefault("clock", {})["strategy"] = "resample_common"
                local_encoder["clock"]["base_rate_hz"] = 74
                prepared = pipeline.prepare_retimed(
                    data_cfg, local_encoder, cache_dir=args.cache_dir,
                    target_rate_hz=74, **budgets)
            else:
                raise ValueError(f"unknown arm {arm!r}")
        except Exception as exc:
            log.error("  arm failed to prepare: %s", exc)
            results[arm] = {"error": str(exc)}
            continue

        grid = prepared["grid"]
        duty = {m: grid.duty_cycle(m) for m in grid.arrivals}
        log.info("  base %d Hz, %d ticks, duty %s", grid.base_rate_hz, grid.n_ticks,
                 {k: round(v, 3) for k, v in duty.items()})

        loaders = pipeline.make_loaders(prepared, mode="snn", batch_size=32)
        masks = pipeline.arrival_masks(grid)

        cfg = json.loads(json.dumps(snn_cfg))
        for modality, encoder in prepared["encoders"].items():
            if modality in cfg["branches"]:
                cfg["branches"][modality]["input"] = encoder.n_units
        cfg["branches"] = {m: cfg["branches"][m] for m in prepared["encoders"]
                           if m in cfg["branches"]}

        # Seed BEFORE the model is built. fit() seeds too, but it does so after
        # construction (train/loops.py), so weight initialisation would otherwise
        # draw from whatever global RNG state the process happened to be in --
        # making "three seeds" three identical training recipes over three
        # uncontrolled initialisations, which is not the quantity we want to
        # report a std over.
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = MultiRateSNN(cfg, encoders=prepared["encoders"], clock=prepared["clock"])
        # One checkpoint per (out-file, arm, seed) so nine parallel runs never
        # collide, and so a killed sweep resumes each arm where it stopped.
        ckpt_path = args.out.with_name(f"{args.out.stem}.{arm}.s{seed}.ckpt")
        model, history = fit(model, loaders["train"], loaders["val"], cfg,
                             device=device, is_snn=True, arrival_masks=masks, tag=arm,
                             checkpoint_path=ckpt_path, resume=not args.no_resume)
        test_report, *_ = run_epoch(model, loaders["test"], None, torch.nn.MSELoss(),
                                    torch.device(device), train=False, is_snn=True,
                                    arrival_masks=masks)

        # SynOps over the WHOLE test set, normalised per prediction. The per-layer
        # counters reset on every forward, so reading them after the loop gives the
        # last batch only -- and batch sizes differ between arms, which would make
        # the headline efficiency ratio a function of the batch size.
        counter = SynOpsCounter()
        for spiking, weights, name in model.synops_pairs():
            counter.register(spiking, weights, name=name)
        n_pred = 0
        encoder_spikes = {m: 0.0 for m in model.branch_names}
        with torch.no_grad(), counter:
            for inputs, targets, _ in loaders["test"]:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                model(inputs, masks)
                n_pred += targets.shape[0]
                for m in model.branch_names:
                    encoder_spikes[m] += float(inputs[m].sum())
        report = counter.report(n_predictions=max(n_pred, 1))
        per_pred = report.per_prediction()
        encoder_synops = sum(
            encoder_spikes[m] * model.branches[m].weight_layers[0].out_features
            for m in model.branch_names) / max(n_pred, 1)
        total_synops = per_pred["synops_per_prediction"] + encoder_synops

        results[arm] = {
            "duty_cycles": duty,
            "n_ticks": grid.n_ticks,
            "base_rate_hz": grid.base_rate_hz,
            "test_mean_r2": test_report["mean_r2_active_dofs"],
            "hidden_synops_per_prediction": per_pred["synops_per_prediction"],
            "encoder_synops_per_prediction": encoder_synops,
            "total_synops_per_prediction": total_synops,
            "neuron_updates_per_prediction": per_pred["neuron_updates_per_prediction"],
            "n_predictions": n_pred,
            "n_parameters": sum(p.numel() for p in model.parameters()),
            # Provenance, so a run can be placed without reading the shell history.
            "seed": seed,
            "device": device,
            "max_windows": args.max_windows,
            "split_protocol": prepared["split_protocol"],
            "epochs_requested": args.epochs,
            "encoder_overrides": {"n_fields": args.n_fields,
                                  "theta_percentile": args.theta_percentile,
                                  "base_rate_hz": args.base_rate},
            "epochs_run": len(history["history"]),
            "best_val_r2": history["best_val_r2"],
            "n_windows": {k: len(v) for k, v in prepared["splits"].items()},
            "test_r2_per_dof": test_report["r2_per_dof"],
            "test_worst_dof_r2": test_report["worst_dof_r2"],
            "test_rmse_mean": test_report["rmse_mean"],
        }
        log.info("  test R2 %.4f   %.3e SynOps/prediction",
                 test_report["mean_r2_active_dofs"], total_synops)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    if args.save_model and "model" in locals():
        # Last arm trained in this process. The sweep runs one arm per process, so
        # this is the arm; a multi-arm run should not pass --save-model.
        torch.save({"state_dict": model.state_dict(), "config": cfg,
                    "branch_inputs": {m: e.n_units for m, e in prepared["encoders"].items()}},
                   args.out.with_name(f"{args.out.stem}.{arm}.s{seed}.pt"))
        args.out.with_name(f"{args.out.stem}.{arm}.s{seed}.encoders.yaml").write_text(
            yaml.safe_dump(local_encoder, sort_keys=False), encoding="utf-8")

    print()
    print("=" * 74)
    print("C1 ABLATION -- multi-rate encoding against synchronous controls")
    print("=" * 74)
    print(f"{'arm':<22}{'test R2':>10}{'SynOps/pred':>14}{'R2 per MSynOp':>16}")
    print("-" * 74)
    for arm, payload in results.items():
        if "error" in payload:
            print(f"{arm:<22}{'FAILED':>10}   {payload['error'][:40]}")
            continue
        synops = payload["total_synops_per_prediction"]
        efficiency = payload["test_mean_r2"] / (synops / 1e6) if synops else float("nan")
        print(f"{arm:<22}{payload['test_mean_r2']:>10.4f}{synops:>14.3e}{efficiency:>16.4f}")
    print()
    print("If a synchronous control matches or beats phase_accumulator on")
    print("accuracy-per-SynOp, claim C1 is NOT supported. Report that outcome.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
