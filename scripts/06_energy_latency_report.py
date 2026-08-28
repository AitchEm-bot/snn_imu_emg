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
import os
import sys
from itertools import islice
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
    ap.add_argument("--snn-dir", type=Path, default=None,
                    help="directory holding snn_training.json and models/snn.pt "
                         "(default: --results). run_uni.sh trains the SNN and the "
                         "CNN of one (subject, seed) into sibling directories.")
    ap.add_argument("--cnn-dir", type=Path, default=None,
                    help="directory holding cnn_training.json and models/cnn_x*.pt "
                         "(default: --results)")
    ap.add_argument("--out", type=Path, default=None,
                    help="where to write the report (default: <results>/energy_latency.json)")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--max-windows", type=int, default=1000,
                    help="training window budget; sets the encoder calibration (default 1000)")
    ap.add_argument("--max-val-windows", type=int, default=500)
    ap.add_argument("--max-test-windows", type=int, default=None,
                    help="test window budget; default is all of the held-out acquisition")
    # DEFAULT IS THE WHOLE TEST SET. 73% of the SNN's energy is the encoder term,
    # which is DATA-DEPENDENT: it is a spike count, so a small unshuffled sample
    # measures whatever those few windows happened to contain. The old default of
    # 6 batches x 16 counted 96 predictions out of a 687-window test split and the
    # energy figure was reported without that n. Cap it if you need a fast run;
    # do not cap it for a reported number.
    ap.add_argument("--batches", type=int, default=0,
                    help="test batches to count SynOps over; 0 or -1 = the ENTIRE "
                         "test set (default). A positive value caps it.")
    ap.add_argument("--timing-batches", type=int, default=8,
                    help="batches used for the wall-clock timing of BOTH models")
    ap.add_argument("--timing-warmup", type=int, default=2,
                    help="leading timing batches discarded, for BOTH models")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="batch size for SynOps counting and for BOTH models' timing")
    ap.add_argument("--calibration-repetitions", type=int, nargs="*", default=None,
                    help="overrides configs/data.yaml -> splits.calibration_repetitions, "
                         "so SynOps are counted over the same test windows the "
                         "quoted accuracies were measured on")
    ap.add_argument("--timing-note", default="",
                    help="recorded verbatim next to the wall-clock numbers, e.g. what "
                         "else was running on the machine while they were measured")
    ap.add_argument("--subjects", nargs="+", type=int, default=None,
                    help="overrides configs/data.yaml -> scope.subjects. One "
                         "subject per run gives the standard per-subject DB8 "
                         "protocol; several at once needs "
                         "normalisation.per_subject, or one person's EMG is "
                         "z-scored by another's amplitude.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("energy")

    # Validate before the expensive work, not after. Counting SynOps over the whole
    # held-out acquisition takes minutes; discovering then that the timing flags
    # were unusable wastes all of it. measure_wall_clock discards the warm-up
    # batches and returns a stub dict with no percentile keys if none survive.
    if int(args.timing_batches) <= int(args.timing_warmup):
        log.error("--timing-batches (%d) must exceed --timing-warmup (%d), or every "
                  "batch is discarded as warm-up and nothing is timed.",
                  args.timing_batches, args.timing_warmup)
        return 1

    energy_cfg = yaml.safe_load(args.energy_config.read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    if args.subjects is not None:
        data_cfg.setdefault("scope", {})["subjects"] = list(args.subjects)
    if args.calibration_repetitions is not None:
        data_cfg.setdefault("splits", {})["calibration_repetitions"] = list(
            args.calibration_repetitions)
    encoder_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    results_dir = Path(args.results)
    snn_dir = Path(args.snn_dir) if args.snn_dir is not None else results_dir
    cnn_dir = Path(args.cnn_dir) if args.cnn_dir is not None else results_dir
    out_path = Path(args.out) if args.out is not None else results_dir / "energy_latency.json"

    snn_ckpt = snn_dir / "models" / "snn.pt"
    if not snn_ckpt.exists():
        log.error("no trained SNN -- run scripts/03_train_snn.py")
        return 1
    snn_state = torch.load(snn_ckpt, map_location="cpu", weights_only=False)

    prepared = pipeline.prepare(data_cfg, encoder_cfg, cache_dir=args.cache_dir,
                                max_windows=args.max_windows,
                                max_val_windows=args.max_val_windows,
                                max_test_windows=args.max_test_windows)
    masks = pipeline.arrival_masks(prepared["grid"])
    base_rate = int(encoder_cfg.get("clock", {}).get("base_rate_hz", 1111))
    batch_size = int(args.batch_size)
    snn_loader = pipeline.make_loaders(prepared, mode="snn",
                                       batch_size=batch_size)["test"]
    # Same windows, same split, the resample_common view the CNN is forced onto.
    # Built here so the CNN can be timed on the SAME machine under the SAME load
    # as the SNN, back to back in one process -- the only way the two wall-clock
    # numbers are comparable at all.
    cnn_loader = pipeline.make_loaders(prepared, mode="cnn", target_rate_hz=base_rate,
                                       batch_size=batch_size)["test"]
    n_test_windows = len(prepared["splits"]["test"])

    model = MultiRateSNN(snn_state["config"], encoders=prepared["encoders"],
                         clock=prepared["clock"])
    model.load_state_dict(snn_state["state_dict"])
    model.eval()

    # ------------------------------------------------------------- SNN SynOps
    # Explicit layer pairing, not a graph walk: each spiking layer is registered
    # against the weight layer its spikes actually feed.
    batch_cap = args.batches if args.batches and args.batches > 0 else None
    if batch_cap is None:
        log.info("counting SynOps over the ENTIRE test set (%d windows, batch %d) ...",
                 n_test_windows, batch_size)
    else:
        log.warning("counting SynOps over only %d batches (%d predictions) -- this is a "
                    "CAPPED run; the encoder term is data-dependent, so a reported "
                    "number should use the full test set (--batches 0)",
                    batch_cap, batch_cap * batch_size)
    counter = SynOpsCounter()
    for spiking, weights, name in model.synops_pairs():
        counter.register(spiking, weights, name=name)

    n_predictions = 0
    n_batches_counted = 0
    encoder_spikes = {m: 0.0 for m in model.branch_names}
    with torch.no_grad(), counter:
        for i, (inputs, targets, _) in enumerate(snn_loader):
            if batch_cap is not None and i >= batch_cap:
                break
            model(inputs, masks)
            n_batches_counted += 1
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
    cnn_models = {}
    cnn_json = cnn_dir / "cnn_training.json"
    cnn_trained = json.loads(cnn_json.read_text(encoding="utf-8")) if cnn_json.exists() else {}
    # Dunder keys are file-level metadata (e.g. __split_protocol__), not widths.
    cnn_meta = {k: v for k, v in cnn_trained.items() if k.startswith("__")}
    cnn_trained = {k: v for k, v in cnn_trained.items() if not k.startswith("__")}
    for width_key, payload in cnn_trained.items():
        ckpt = torch.load(cnn_dir / "models" / f"cnn_x{width_key}.pt",
                          map_location="cpu", weights_only=False)
        cnn = Conv1dBaseline(ckpt["config"], width_multiplier=float(width_key))
        # The TRAINED weights, not a fresh init: this same instance is timed below,
        # and the model that is timed must be the model that produced the R2.
        cnn.load_state_dict(ckpt["state_dict"])
        cnn.eval()
        mac_report = macs_mod.count_macs(
            cnn, (payload["input_channels"], payload["input_samples"]))
        cnn_results[width_key] = {"macs_per_prediction": float(mac_report.total), **payload}
        cnn_models[width_key] = cnn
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
    snn_training = {}
    if (snn_dir / "snn_training.json").exists():
        snn_training = json.loads((snn_dir / "snn_training.json").read_text(encoding="utf-8"))
    if snn_r2 is None:
        snn_r2 = snn_training["test"]["mean_r2_active_dofs"]

    # The fairness gate divides two accuracies that were measured elsewhere, at
    # training time. If those runs used a different split than this one, the gate
    # compares two different experiments and every ratio below is meaningless --
    # so say so loudly rather than emitting a number that looks fine.
    this_protocol = prepared["split_protocol"]
    protocol_mismatches = []
    for source, recorded in (("snn_training.json", snn_training.get("split_protocol")),
                             ("cnn_training.json", cnn_meta.get("__split_protocol__"))):
        if recorded is None:
            protocol_mismatches.append(
                f"{source} records no split protocol -- it predates the "
                f"held-out-acquisition fix and its R2 is NOT comparable")
        elif (recorded.get("test_acquisitions") != this_protocol["test_acquisitions"]
              or recorded.get("val_repetitions") != this_protocol["val_repetitions"]):
            protocol_mismatches.append(
                f"{source} used test_acquisitions="
                f"{recorded.get('test_acquisitions')}, val_repetitions="
                f"{recorded.get('val_repetitions')}; this run uses "
                f"{this_protocol['test_acquisitions']} / "
                f"{this_protocol['val_repetitions']}")
    for problem in protocol_mismatches:
        log.error("SPLIT PROTOCOL MISMATCH: %s", problem)
    if protocol_mismatches:
        log.error("Accuracy numbers from different splits are not comparable. "
                  "Re-run scripts/03 and scripts/04 before trusting the ratio.")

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
    #
    # TWO AXES, AND THEY DISAGREE. Read this before quoting either.
    #
    # ALGORITHMIC. The SNN's 222 ticks at 0.900 ms SPAN the 200 ms window -- they
    # are not run after it (ARCHITECTURE.md 8). The CNN buffers the same 200 ms
    # window and then runs one forward pass. Both therefore wait 200 ms for the
    # same signal before any prediction exists, so at equal window length there is
    # NO algorithmic latency advantage for the SNN. C3 is not supported on this
    # axis, and this script reports that rather than picking a formula that hides
    # it. Nothing in the reported path emits an early SNN readout:
    # readout.py:40-44 averages the LAST `average_last` ticks of the window, so the
    # output depends on the final tick. A shorter-window SNN would be a different
    # experiment with a different R2, and it has not been run.
    #
    # WALL CLOCK. Software timing on this CPU, not hardware latency, and not
    # comparable to a chip. Both models are timed in THIS process, back to back,
    # on the same batches-per-model count, batch size and warm-up, so whatever
    # load the machine is under applies to both.

    # 200 ms is what the pipeline actually uses -- `_prepare_from` takes
    # length_ms=200 as a default and nothing here overrides it (pipeline.py:181).
    # data.yaml -> windows.length_ms agrees, but it is not the value being read,
    # so the literal is kept rather than implying the config drives it.
    window_ms = 200.0
    latency = algorithmic_latency(window_ms, prepared["grid"].n_ticks, base_rate)

    timing_n = int(args.timing_batches)
    timing_warmup = int(args.timing_warmup)
    snn_timing_batches = [(inputs,) for inputs, _, _ in islice(snn_loader, timing_n)]
    cnn_timing_batches = [(inputs,) for inputs, _, _ in islice(cnn_loader, timing_n)]

    wall = measure_wall_clock(lambda x: model(x, masks), snn_timing_batches,
                              device="cpu", warmup_batches=timing_warmup)
    latency.wall_clock_ms_per_sample = wall.get("wall_clock_ms_per_sample")
    latency.wall_clock_device = "cpu (simulation)"
    latency.n_samples_timed = wall.get("n_samples_timed", 0)

    # Same machine, same device, same batch size, same batch count, same warm-up.
    cnn_wall = {}
    for width_key, cnn in cnn_models.items():
        cnn_wall[width_key] = measure_wall_clock(
            cnn, cnn_timing_batches, device="cpu", warmup_batches=timing_warmup)
        log.info("  CNN x%s wall clock %.3f ms/sample (median), p90 %.3f",
                 width_key, cnn_wall[width_key]["wall_clock_ms_per_sample"],
                 cnn_wall[width_key]["wall_clock_p90_ms"])

    # The CNN's algorithmic latency, on the same basis: it must buffer the whole
    # window before its single forward pass. 222 samples at 1111 Hz IS the 200 ms
    # window, exactly as the SNN's 222 ticks are -- same number, same reason.
    cnn_samples = next((int(p["input_samples"]) for p in cnn_results.values()),
                       prepared["grid"].n_ticks)
    cnn_latency = algorithmic_latency(window_ms, cnn_samples, base_rate)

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
            # --- energy sample provenance (audit M5) --------------------------
            "n_batches_counted": n_batches_counted,
            "batch_size": batch_size,
            "n_test_windows_available": n_test_windows,
            "counted_whole_test_set": batch_cap is None,
            "energy_sample_note": (
                f"SynOps and therefore energy are counted over n_predictions="
                f"{n_predictions} test windows"
                + (" -- the ENTIRE test split." if batch_cap is None
                   else f" -- a CAPPED subsample of the {n_test_windows}-window test "
                        "split; not a reportable figure.")
                + " The encoder term is data-dependent (a spike count), so n matters; "
                  "quote it wherever the energy number appears."
            ),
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
            # ---- SNN vs CNN, the comparison that did not exist before ---------
            "comparison": {
                "measurement_protocol": {
                    "device": "cpu",
                    "batch_size": batch_size,
                    "batches_per_model": timing_n,
                    "warmup_batches_discarded": timing_warmup,
                    "timed_batches": max(timing_n - timing_warmup, 0),
                    "same_process_back_to_back": True,
                    "statistic": "median ms/sample, plus p90",
                    "label": "software wall-clock on CPU, not hardware latency",
                },
                "snn": {
                    "algorithmic_ms": latency.algorithmic_ms,
                    "algorithmic_basis": (
                        f"{latency.n_ticks} ticks x {latency.tick_ms:.3f} ms span the "
                        f"{window_ms:.0f} ms window; the network integrates each sample "
                        "as it arrives, so the ticks are NOT added to the window"),
                    "wall_clock_ms_per_sample_median": wall.get("wall_clock_ms_per_sample"),
                    "wall_clock_p90_ms": wall.get("wall_clock_p90_ms"),
                    "n_samples_timed": wall.get("n_samples_timed", 0),
                },
                "cnn": {
                    "algorithmic_ms": cnn_latency.algorithmic_ms,
                    "algorithmic_basis": (
                        f"the CNN must BUFFER the whole {window_ms:.0f} ms window "
                        f"({cnn_samples} samples at {base_rate} Hz on the "
                        "resample_common view) before its single forward pass"),
                    "per_width": {
                        width_key: {
                            "wall_clock_ms_per_sample_median":
                                w.get("wall_clock_ms_per_sample"),
                            "wall_clock_p90_ms": w.get("wall_clock_p90_ms"),
                            "n_samples_timed": w.get("n_samples_timed", 0),
                        }
                        for width_key, w in cnn_wall.items()
                    },
                },
                "algorithmic_verdict_c3": (
                    "NOT SUPPORTED at matched window length. Both models wait the same "
                    f"{window_ms:.0f} ms of signal before a prediction exists: the SNN's "
                    f"{latency.n_ticks} ticks SPAN the window rather than following it, "
                    "and the CNN buffers the same window for one forward pass. The "
                    "algorithmic latencies are equal, so there is no SNN latency "
                    "advantage on this axis. No asymmetry was found in the code: the "
                    "readout averages the LAST average_last ticks of the window "
                    "(src/sie/models/readout.py:40-44), so the SNN has no valid earlier "
                    "readout in the reported path, and the CNN's resample_common view is "
                    "computed on the already-buffered window "
                    "(src/sie/pipeline.py:163-171), so it needs no buffer the SNN does "
                    "not. A shorter-window SNN would be a different experiment with a "
                    "different R2 and has not been run."
                ),
                "wall_clock_caveat": (
                    "Software wall-clock on CPU, NOT hardware latency, and NOT a "
                    "neuromorphic figure: the SNN number times a Python/PyTorch "
                    "simulation of Loihi semantics, which is faithful, not fast. It is "
                    "never added to the algorithmic figure. The machine was also under "
                    "concurrent load during measurement (see machine_load); both models "
                    "were timed under that same load, back to back, so the comparison is "
                    "like-for-like, but the absolute numbers need a quiet-machine re-run "
                    "before they go in a paper."
                ),
            },
        },
        "lava_simulation": simulation_status(),
        "machine_load": {
            "logical_cpus": os.cpu_count(),
            "note": args.timing_note,
        },
        "estimate_disclaimer": energy_cfg.get(
            "estimate_disclaimer",
            "Energy is ESTIMATED from published per-operation figures, not measured "
            "on hardware."),
    }

    comparisons = []
    max_gap = float((energy_cfg.get("fairness") or {}).get("max_r2_gap", 0.02))
    # WHAT THE GATE IS AND IS NOT MEASURING. The R2 values on both sides come from
    # results/snn_training.json and results/cnn_training.json, where they were
    # computed over the FULL test split at training time. They are NOT recomputed
    # here and they do NOT depend on --batches: growing the SynOps sample changes
    # the ENERGY number and therefore the ratio, and changes nothing about the
    # accuracy matching. Anyone re-running with a bigger --batches and reporting a
    # new ratio must not imply the accuracy match was re-measured.
    # Which protocol produced these numbers. The gate reads R^2 out of two other
    # JSON files; if those were written under a different split than this run, the
    # comparison is between two different experiments and the ratio is meaningless.
    payload["split_protocol"] = prepared["split_protocol"]
    payload["split_protocol_mismatches"] = protocol_mismatches
    payload["accuracies_comparable"] = not protocol_mismatches
    payload["fairness_gate"] = {
        "max_r2_gap": max_gap,
        "match_on": (energy_cfg.get("fairness") or {}).get("match_on", "mean_r2"),
        "snn_r2_source": "results/snn_training.json -> test.mean_r2_active_dofs",
        "cnn_r2_source": "results/cnn_training.json -> <width>.test.mean_r2_active_dofs",
        "r2_measured_over": "the full test split, at training time",
        "r2_depends_on_energy_sample": False,
        "note": (
            "The gate compares accuracies that were measured over the whole test set "
            "when each model was trained. Changing --batches changes only how many "
            "predictions the SynOps/energy are counted over; it cannot move either R2 "
            "and therefore cannot change which comparisons pass the gate. What changes "
            "is the energy per prediction, hence the ratio at an already-matched point."
        ),
    }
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

    payload["sources"] = {"snn_dir": str(snn_dir), "cnn_dir": str(cnn_dir)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    print()
    print("=" * 78)
    print("ENERGY AND LATENCY")
    print("=" * 78)
    print(f"  counted over        n_predictions = {n_predictions}"
          f" ({n_batches_counted} batches x {batch_size})"
          + ("  = the ENTIRE test split" if batch_cap is None
             else f"  -- CAPPED, of {n_test_windows} available"))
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

    # ------------------------------------------------- SNN vs CNN latency
    print()
    print("-" * 78)
    print("LATENCY, SNN vs CNN")
    print("-" * 78)
    print(f"  protocol            cpu, batch {batch_size}, {timing_n} batches "
          f"({timing_warmup} warm-up discarded), median ms/sample + p90")
    print(f"  {'model':<16}{'algorithmic':>13}{'wall median':>14}{'wall p90':>11}"
          f"{'n timed':>10}")
    print(f"  {'SNN (multi-rate)':<16}{latency.algorithmic_ms:>10.1f} ms"
          f"{wall.get('wall_clock_ms_per_sample', float('nan')):>11.2f} ms"
          f"{wall.get('wall_clock_p90_ms', float('nan')):>8.2f} ms"
          f"{wall.get('n_samples_timed', 0):>10}")
    for width_key in sorted(cnn_wall, key=float):
        w = cnn_wall[width_key]
        print(f"  {'CNN x' + width_key:<16}{cnn_latency.algorithmic_ms:>10.1f} ms"
              f"{w['wall_clock_ms_per_sample']:>11.2f} ms"
              f"{w['wall_clock_p90_ms']:>8.2f} ms"
              f"{w['n_samples_timed']:>10}")
    print()
    print("  ALGORITHMIC -- C3 IS NOT SUPPORTED at matched window length. Both models")
    print(f"  wait the same {window_ms:.0f} ms of signal: the SNN's {latency.n_ticks} ticks SPAN")
    print("  the window, the CNN buffers the same window for one forward pass. Equal.")
    print("  No asymmetry exists in the code -- readout.py:40-44 averages the LAST ticks,")
    print("  so there is no early SNN readout; pipeline.py:163-171 resamples the CNN's")
    print("  view from the already-buffered window, so it needs no extra buffer.")
    print()
    print("  WALL CLOCK -- software wall-clock on CPU, NOT hardware latency. The SNN")
    print("  figure times a Python simulation of Loihi semantics: faithful, not fast.")
    print("  Never added to the algorithmic figure.")
    if args.timing_note:
        print(f"  machine load: {args.timing_note}")
    print()
    print(f"  {payload['estimate_disclaimer']}")
    if not payload["lava_simulation"]["available"]:
        print(f"  {payload['lava_simulation']['impact']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
