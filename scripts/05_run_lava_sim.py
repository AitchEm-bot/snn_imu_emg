#!/usr/bin/env python
"""Run the exported network under Lava's Loihi simulation.

    ..\\.venv310\\Scripts\\python scripts/05_run_lava_sim.py

REQUIRES PYTHON 3.10. lava-nc pins >=3.10,<3.11. If this interpreter is not 3.10
the script reports that clearly and exits 0 -- it is an optional step, and the
energy report falls back to SynOps counted from the PyTorch CUBA model, which is
the same arithmetic at float32 rather than fixed point.

Exiting 0 rather than failing is deliberate: this is a hardware-fidelity check,
not a correctness gate, and making the whole pipeline fail on a missing optional
interpreter would be worse than reporting the gap.

WHAT IT PRODUCES
----------------
1. Per-layer spike counts from the fixed-point Lava graph.
2. ``verify_equivalence``: those counts against the float32 PyTorch model at
   relative tolerance 0.02, per layer. Exit 1 if any layer misses -- a graph
   that does not reproduce the trained network is not a fidelity check, it is a
   different experiment, and the energy recomputation below is only run when it
   passes.
3. The QUANTISATION DELTA: energy per prediction from float32 counts vs from
   fixed-point counts, on the SAME windows, with the same published per-op
   constants from configs/energy.yaml.

WHAT IT DOES NOT PRODUCE: latency. Lava's CPU backend emulates Loihi's
semantics, not its speed. Every energy figure here is still an ESTIMATE from
published per-operation constants (Horowitz 2014 / Davies 2018) -- fixed point
firms up the OPERATION COUNT, not the joules-per-operation, and no silicon is
involved at any point.

TICK COUNT. 222, from the clock grid: a 200 ms window at 1111 Hz. NOT
``snn.yaml -> lava.run_condition_steps: 128``, which nothing reads and which
ARCHITECTURE.md 8 documents as stale.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.neuromorphic.lava_build import lava_available, PYTHON_REQUIREMENT  # noqa: E402
from sie.neuromorphic.run_sim import simulation_status                       # noqa: E402

# 222 ticks x 0.900 ms IS the 200 ms window -- ARCHITECTURE.md 8. The ticks span
# the window; they are not run after it.
DEFAULT_N_TICKS = 222


def _fanouts(model) -> dict[str, int]:
    """Fan-out per spiking layer, mirroring MultiRateSNN.synops_pairs() exactly.

    One spike from layer L costs fan-out(L -> L+1) synaptic operations. Pair
    them wrongly and every energy number is wrong by the ratio of two layer
    widths, invisibly. Keyed by spike_report()'s names so the torch table and
    the Lava table can be joined.
    """
    out: dict[str, int] = {}
    for name in model.branch_names:
        branch = model.branches[name]
        for i in range(len(branch.spiking_layers)):
            downstream = (branch.weight_layers[i + 1]
                          if i + 1 < len(branch.weight_layers)
                          else model.fusion.weight_layers[0])
            out[f"{name}_L{i}"] = int(downstream.out_features)
    for i in range(len(model.fusion.spiking_layers)):
        downstream = (model.fusion.weight_layers[i + 1]
                      if i + 1 < len(model.fusion.weight_layers)
                      else model.readout.weights)
        out[f"fusion_L{i}"] = int(downstream.out_features)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=ROOT / "results" / "models" / "snn_lava")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "results" / "models" / "snn.pt")
    ap.add_argument("--data-config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--encoder-config", type=Path, default=ROOT / "configs" / "encoders.yaml")
    ap.add_argument("--energy-config", type=Path, default=ROOT / "configs" / "energy.yaml")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    # Must match scripts/03 and scripts/06: it selects the window subsample,
    # which sets the train split, which sets the encoder calibration the SynOps
    # are counted from.
    ap.add_argument("--max-windows", type=int, default=4000)
    ap.add_argument("--max-val-windows", type=int, default=500)
    # The one place a full held-out acquisition is genuinely too expensive: the
    # fixed-point sim steps every window through 222 ticks in Python, so all
    # 13,218 A3 windows would be ~19x the work of the old 687-window test split
    # for a fidelity check that does not move any headline number. Strided, so
    # this is a uniform sample of A3 rather than a prefix of it.
    ap.add_argument("--max-test-windows", type=int, default=1000,
                    help="test windows for the equivalence check (default 1000)")
    ap.add_argument("--n-ticks", type=int, default=DEFAULT_N_TICKS)
    # 0 = the whole test split. Mean R^2 over a short prefix of it is not the
    # published accuracy and must not be presented as it: the first 96 windows
    # score 0.60 and the first 8 score -57, because consecutive retained windows
    # sit 640 ms apart and a short prefix catches a stretch where the hand
    # barely moves, so the R^2 denominator (target variance) nearly vanishes.
    ap.add_argument("--eval-windows", type=int, default=0)
    # Memory, not speed: the whole split is ~700 MB of input tensors on the
    # torch side and the same again in Lava's ring buffers.
    ap.add_argument("--chunk-windows", type=int, default=128)
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "lava_crosscheck.json")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    log = logging.getLogger("lava")
    torch.set_num_threads(max(1, int(args.threads)))

    status = simulation_status()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if not lava_available():
        log.warning("=" * 66)
        log.warning("LAVA SIMULATION SKIPPED")
        log.warning("  interpreter %s, lava-nc requires %s",
                    status.get("interpreter"), PYTHON_REQUIREMENT)
        log.warning("")
        log.warning("  To enable:  winget install Python.Python.3.10")
        log.warning("              py -3.10 -m venv ..\\.venv310")
        log.warning("              ..\\.venv310\\Scripts\\pip install lava-nc lava-dl pyyaml")
        log.warning("")
        log.warning("  %s", status["impact"])
        log.warning("=" * 66)
        args.out.write_text(json.dumps(status, indent=2), encoding="utf-8")
        return 0

    from sie import pipeline
    from sie.metrics import energy as energy_mod
    from sie.metrics.regression import regression_report
    from sie.models.snn_model import MultiRateSNN
    from sie.neuromorphic.lava_build import export_snn, verify_equivalence

    if not args.checkpoint.exists():
        log.error("no trained SNN at %s -- run scripts/03_train_snn.py first",
                  args.checkpoint)
        return 1

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    encoder_cfg = yaml.safe_load(args.encoder_config.read_text(encoding="utf-8"))
    energy_cfg = yaml.safe_load(args.energy_config.read_text(encoding="utf-8"))

    prepared = pipeline.prepare(data_cfg, encoder_cfg, cache_dir=args.cache_dir,
                                max_windows=args.max_windows,
                                max_val_windows=args.max_val_windows,
                                max_test_windows=args.max_test_windows)
    grid = prepared["grid"]
    if grid.n_ticks != args.n_ticks:
        log.warning("clock grid has %d ticks, --n-ticks says %d; using the GRID, "
                    "which is what the network actually ran on",
                    grid.n_ticks, args.n_ticks)
    n_ticks = int(grid.n_ticks)
    masks = pipeline.arrival_masks(grid)

    model = MultiRateSNN(state["config"], encoders=prepared["encoders"],
                         clock=prepared["clock"])
    model.load_state_dict(state["state_dict"])
    model.eval()

    # Same loader, same batch size, same (unshuffled) order as scripts/06.
    loader = pipeline.make_loaders(prepared, mode="snn", batch_size=16)["test"]
    n_available = len(prepared["splits"]["test"])
    n_eval = n_available if args.eval_windows <= 0 else min(args.eval_windows,
                                                            n_available)

    targets_all: list = []
    # Encoder -> first-layer spikes, accumulated as the chunks stream past.
    # No spiking module is upstream of these synapses so no hook sees them, and
    # they are the LARGEST SynOps term in the model.
    encoder_spikes = {m: 0.0 for m in model.branch_names}

    def chunks():
        """Yield (inputs, masks) chunks of at most --chunk-windows windows."""
        pending_in, pending_y, held = [], [], 0
        emitted = 0
        for batch_in, batch_y, _ in loader:
            pending_in.append(batch_in)
            pending_y.append(batch_y)
            held += batch_y.shape[0]
            if held < args.chunk_windows and emitted + held < n_eval:
                continue
            take = min(held, n_eval - emitted)
            merged = {m: torch.cat([c[m] for c in pending_in], dim=0)[:take]
                      for m in model.branch_names}
            targets_all.append(torch.cat(pending_y, dim=0)[:take].numpy())
            for modality, tensor in merged.items():
                encoder_spikes[modality] += float(tensor.sum())
            emitted += take
            pending_in, pending_y, held = [], [], 0
            yield merged, masks
            if emitted >= n_eval:
                return

    log.info("evaluating %d of %d test windows x %d ticks, in chunks of %d",
             n_eval, n_available, n_ticks, args.chunk_windows)

    export_snn(model, args.model)

    # ------------------------------------------------------ equivalence check
    # The float32 reference forward happens inside verify_equivalence, chunk by
    # chunk, so both models see exactly the same windows in the same order and
    # neither pass has to hold the whole split in memory.
    log.info("building and running the Lava graph (fixed point, Loihi2SimCfg) ...")
    t0 = time.perf_counter()
    check = verify_equivalence(model, args.model, chunks(), tolerance=args.tolerance)
    log.info("equivalence pass took %.1f min", (time.perf_counter() - t0) / 60)

    # Out of the JSON payload: float arrays, not summaries.
    lava_predictions = np.asarray(check.pop("predictions"), dtype=float)
    float_predictions = np.asarray(check.pop("torch_predictions"), dtype=float)
    targets = np.concatenate(targets_all, axis=0)
    torch_counts = {r["layer"]: int(r["torch_float32"]) for r in check["per_layer"]}
    neuron_updates = int(check["neuron_updates"])
    n_eval = int(check["n_windows"])
    sim = check["simulation"]

    print()
    print("=" * 78)
    print("PER-LAYER SPIKE COUNTS -- float32 PyTorch vs fixed-point Lava")
    print(f"  {n_eval} test windows x {n_ticks} ticks   tolerance {args.tolerance}")
    print("=" * 78)
    print(f"  {'layer':<12}{'torch fp32':>13}{'lava fixed':>13}{'rel diff':>11}   ok")
    for row in check["per_layer"]:
        print(f"  {row['layer']:<12}{row['torch_float32']:>13,.0f}"
              f"{row['lava_fixed_point']:>13,.0f}{row['relative_difference']:>11.4f}"
              f"   {'PASS' if row['within_tolerance'] else 'FAIL'}")
    print(f"  {'TOTAL':<12}{check['total_spikes_torch_float32']:>13,.0f}"
          f"{check['total_spikes_lava_fixed_point']:>13,.0f}"
          f"{check['total_relative_difference']:>11.4f}")
    print(f"\n  VERDICT: {'PASS' if check['passed'] else 'FAIL'} "
          f"(worst layer {check['worst_relative_difference']:.4f})")
    if sim["u_wraparound_risk"]:
        print(f"  WARNING the 24-bit CURRENT register approached wraparound, which "
              f"would corrupt these counts: {sim['u_wraparound_risk']}")
    if sim["v_saturated_at_24bit_rail"]:
        print(f"  NOTE 24-bit voltage saturated (clipped, not wrapped) in: "
              f"{', '.join(sim['v_saturated_at_24bit_rail'])}. float32 v has no "
              f"rail; the neurons that reach it are far below threshold in both "
              f"models, so it does not move a spike count.")
    print("=" * 78)

    payload: dict = {
        "status": "ok",
        "interpreter": f"{sys.version_info.major}.{sys.version_info.minor}."
                       f"{sys.version_info.micro}",
        "n_eval_windows": int(n_eval),
        "n_ticks_per_window": n_ticks,
        "n_test_windows_available": len(prepared["splits"]["test"]),
        "max_windows": int(args.max_windows),
        "split_protocol": prepared["split_protocol"],
        "equivalence": check,
        "spike_counts_fixed_point": check["simulation"]["spike_counts"],
        "spike_counts_float32": torch_counts,
        "neuron_updates": neuron_updates,
        "duty_cycle": {m: grid.duty_cycle(m) for m in grid.arrivals},
        "disclaimer": (
            "Energy figures are model-based ESTIMATES from operation counts and "
            "published per-operation energies (Horowitz ISSCC 2014, 45 nm; Davies "
            "et al. IEEE Micro 2018, Loihi 1). NOT HARDWARE-MEASURED. No Loihi "
            "silicon was used. The fixed-point simulation firms up the OPERATION "
            "COUNT, not the joules per operation, and says nothing about latency."
        ),
    }

    if not check["passed"]:
        payload["energy"] = None
        payload["stopped_because"] = (
            "verify_equivalence FAILED: at least one layer's fixed-point spike "
            f"count differs from float32 by more than {args.tolerance} relative. "
            "Energy was NOT recomputed from these counts -- a graph that does not "
            "reproduce the trained network would produce a number describing a "
            "different network."
        )
        args.out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        log.error("equivalence FAILED -- stopping before the energy recomputation")
        log.info("wrote %s", args.out)
        return 1

    # ------------------------------------------------------------ the energy
    # Same constants, same normalisation, same conventions as
    # scripts/06_energy_latency_report.py: 45 nm for the head-to-head, Loihi 1
    # as a separate silicon anchor, readout MACs zero because the
    # fusion -> readout synapses are ALREADY counted as SynOps (fusion_L0 is
    # paired against readout.weights) and costing them again would double-count.
    fanouts = _fanouts(model)
    lava_counts = check["simulation"]["spike_counts"]
    hidden_float = sum(torch_counts[k] * fanouts[k] for k in fanouts)
    hidden_fixed = sum(lava_counts[k] * fanouts[k] for k in fanouts)

    # Encoder -> first-layer synapses, IDENTICAL in both columns: the encoders
    # run outside the network (TickGridDataset.__getitem__), on the same
    # windows, so quantisation cannot touch them.
    encoder_fanouts = {m: float(model.branches[m].weight_layers[0].out_features)
                       for m in model.branch_names}
    encoder_synops = sum(encoder_spikes[m] * encoder_fanouts[m]
                         for m in model.branch_names)

    cmos = energy_mod.EnergyConstants.cmos_45nm()
    loihi = energy_mod.EnergyConstants.loihi1()

    float_report = regression_report(targets, float_predictions)
    # The Lava readout is a real Process with real membrane potentials, so the
    # quantised accuracy is MEASURED here, not estimated. If the graph had not
    # produced readout values the honest move is to say so, not to model it.
    fixed_predictions = lava_predictions
    if fixed_predictions.shape != float_predictions.shape:
        log.error("Lava readout returned %s, expected %s -- fixed-point accuracy "
                  "NOT reported rather than estimated",
                  fixed_predictions.shape, float_predictions.shape)
        fixed_report = None
    else:
        fixed_report = regression_report(targets, fixed_predictions)

    def build(hidden, accuracy, constants, label):
        return energy_mod.EnergyResult(
            model=label, constants=constants,
            synops_per_pred=(hidden + encoder_synops) / n_eval,
            neuron_updates_per_pred=neuron_updates / n_eval,
            macs_per_pred=0.0, accuracy=accuracy,
            breakdown={"hidden_synops": hidden / n_eval,
                       "encoder_synops": encoder_synops / n_eval})

    r2_float = float_report["mean_r2_active_dofs"]
    r2_fixed = fixed_report["mean_r2_active_dofs"] if fixed_report else None
    e_float = build(hidden_float, r2_float, cmos, "SNN float32 @45nm")
    e_fixed = build(hidden_fixed, r2_fixed, cmos, "SNN fixed-point @45nm")
    e_float_loihi = build(hidden_float, r2_float, loihi, "SNN float32 @Loihi1")
    e_fixed_loihi = build(hidden_fixed, r2_fixed, loihi, "SNN fixed-point @Loihi1")

    delta_pj = e_fixed.total_pj - e_float.total_pj
    payload["energy"] = {
        "n_predictions": int(n_eval),
        "constants_45nm": vars(cmos),
        "constants_loihi1": vars(loihi),
        "encoder_synops_per_prediction": encoder_synops / n_eval,
        "encoder_synops_identical_in_both_columns": True,
        "neuron_updates_per_prediction": neuron_updates / n_eval,
        "neuron_updates_identical_in_both_columns": True,
        "float32": {
            "hidden_synops_per_prediction": hidden_float / n_eval,
            "total_synops_per_prediction": (hidden_float + encoder_synops) / n_eval,
            "energy_pj_per_prediction_45nm": e_float.total_pj,
            "energy_nj_per_prediction_45nm": e_float.total_pj / 1000.0,
            "energy_nj_per_prediction_loihi1": e_float_loihi.total_pj / 1000.0,
            "mean_r2_active_dofs": r2_float,
        },
        "fixed_point": {
            "hidden_synops_per_prediction": hidden_fixed / n_eval,
            "total_synops_per_prediction": (hidden_fixed + encoder_synops) / n_eval,
            "energy_pj_per_prediction_45nm": e_fixed.total_pj,
            "energy_nj_per_prediction_45nm": e_fixed.total_pj / 1000.0,
            "energy_nj_per_prediction_loihi1": e_fixed_loihi.total_pj / 1000.0,
            "mean_r2_active_dofs": r2_fixed,
        },
        "quantisation_delta": {
            "energy_pj_per_prediction_45nm": delta_pj,
            "energy_nj_per_prediction_45nm": delta_pj / 1000.0,
            "relative": delta_pj / e_float.total_pj if e_float.total_pj else None,
            "r2_delta": (r2_fixed - r2_float) if r2_fixed is not None else None,
            "note": (
                "fixed-point minus float32, same windows, same constants. "
                "Positive means quantisation made the network MORE expensive. "
                "Only the hidden-layer SynOps move: the encoder term and the "
                "neuron-update term are structurally identical in both columns."
            ),
        },
        "accuracy_float32_full_report": float_report,
        "accuracy_fixed_point_full_report": fixed_report,
    }

    print()
    print("=" * 78)
    print(f"ENERGY PER PREDICTION -- 45 nm CMOS, n = {n_eval} predictions")
    print("=" * 78)
    print(f"  {'':<22}{'float32':>16}{'fixed point':>16}{'delta':>14}")
    print(f"  {'hidden SynOps':<22}{hidden_float / n_eval:>16,.0f}"
          f"{hidden_fixed / n_eval:>16,.0f}{(hidden_fixed - hidden_float) / n_eval:>14,.0f}")
    print(f"  {'encoder SynOps':<22}{encoder_synops / n_eval:>16,.0f}"
          f"{encoder_synops / n_eval:>16,.0f}{0:>14,.0f}")
    print(f"  {'neuron updates':<22}{neuron_updates / n_eval:>16,.0f}"
          f"{neuron_updates / n_eval:>16,.0f}{0:>14,.0f}")
    print(f"  {'energy nJ/pred':<22}{e_float.total_pj / 1000:>16,.1f}"
          f"{e_fixed.total_pj / 1000:>16,.1f}{delta_pj / 1000:>14,.1f}")
    print(f"  {'  (Loihi 1 anchor)':<22}{e_float_loihi.total_pj / 1000:>16,.1f}"
          f"{e_fixed_loihi.total_pj / 1000:>16,.1f}"
          f"{(e_fixed_loihi.total_pj - e_float_loihi.total_pj) / 1000:>14,.1f}")
    print(f"  {'mean R2 active DOFs':<22}{r2_float:>16.4f}"
          f"{(f'{r2_fixed:.4f}' if r2_fixed is not None else 'n/a'):>16}"
          f"{(f'{r2_fixed - r2_float:+.4f}' if r2_fixed is not None else ''):>14}")
    print()
    print(f"  {payload['disclaimer']}")
    print("=" * 78)

    args.out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
