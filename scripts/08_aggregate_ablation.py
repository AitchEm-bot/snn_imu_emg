#!/usr/bin/env python
"""Aggregate the multi-seed C1 ablation sweep and emit the verdict + figure.

    python scripts/08_aggregate_ablation.py

Reads every ``results/ablation/<arm>_seed<seed>.json`` written by
``scripts/07_ablation_rates.py``, groups the runs by arm, and reports across
seeds: mean +/- sample std of test R^2, SynOps/prediction, R^2 per MSynOp and
ESTIMATED energy per prediction, plus the training diagnostics that decide
whether a number is trustworthy (epochs run vs the epoch ceiling, best val R^2,
worst-DOF R^2).

THE POINT OF THIS SCRIPT IS TO BE ABLE TO RETURN A NEGATIVE RESULT. The C1
claim is that per-modality clocking (``phase_accumulator``) buys accuracy per
joule over synchronous controls. If a control matches its accuracy at lower
energy, that is the headline and this script prints it as such.

Two honesty rules are enforced in code rather than left to the writer:

1. Every energy number is an ESTIMATE from operation counts and published
   per-operation energies (``configs/energy.yaml``). No silicon was measured.
   The disclaimer is attached to stdout and to the JSON, not to a footnote.
2. The accuracy verdict is a DESCRIPTIVE overlap check on n=3 seeds, never a
   significance test. Three seeds cannot support a significance claim, and the
   output says so wherever the verdict appears.

A partial sweep is a first-class input: missing runs are reported, not crashed
on, and the output is stamped ``complete: false``.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.metrics import energy as energy_mod                    # noqa: E402

log = logging.getLogger("aggregate")

# Display order == the argument of the ablation: proposal first, then controls.
ARM_ORDER = ["phase_accumulator", "resample_common", "downsample_common"]
ARM_ROLE = {
    "phase_accumulator": "proposed (per-modality clocks)",
    "resample_common": "control (all streams up to 1111 Hz)",
    "downsample_common": "control (all streams down to 74 Hz)",
}
EXPECTED_SEEDS = [20260801, 20260802, 20260803]

# The reference number from RESULTS.md section 2/3: the headline SNN run. The
# phase_accumulator arm at snn.yaml's own seed re-runs that recipe through the
# ablation harness, so it doubles as a harness consistency check.
HEADLINE_SNN_R2 = 0.8221
HEADLINE_SEED = 20260801
HEADLINE_TOLERANCE = 0.02

FNAME_RE = re.compile(r"^(?P<arm>.+)_seed(?P<seed>-?\d+)\.json$")

OVERLAP_RULE = (
    "OVERLAP RULE (descriptive, not a significance test): for each pair of arms "
    "take the interval [mean - 1 SD, mean + 1 SD] of test_mean_r2 over seeds "
    "(sample SD, ddof=1). If the two intervals share any value the pair is "
    "called a TIE on accuracy; if they are disjoint, NO TIE. With n=3 seeds "
    "this is a description of run-to-run spread ONLY -- no statistical "
    "significance is claimed or claimable at this n. An arm with fewer than 2 "
    "seeds has no spread estimate at all, so any pair involving it is reported "
    "UNDETERMINED rather than separated -- two point estimates are almost always "
    "disjoint and calling that NO TIE would be an artefact of the missing seeds."
)


# ---------------------------------------------------------------------------
# constants: read from the config, never hand-rolled
# ---------------------------------------------------------------------------

def load_energy_constants(energy_config: Path) -> tuple[energy_mod.EnergyConstants, dict]:
    """Build ``EnergyConstants`` from ``configs/energy.yaml``'s active set.

    The constants are read from the config so that editing the config moves
    every number in this report. ``metrics/energy.py`` carries the same values
    as classmethod defaults; we compare against them and warn on drift rather
    than silently preferring one source.
    """
    cfg = yaml.safe_load(energy_config.read_text(encoding="utf-8"))
    which = cfg.get("active_set", "cmos_45nm")
    block = cfg.get(which)
    if not isinstance(block, dict):
        raise SystemExit(f"energy config {energy_config} has no block for active_set {which!r}")

    e_ac = block.get("e_ac_pj", block.get("e_synop_pj"))
    e_neuron = block.get("e_neuron_update_pj")
    e_mac = block.get("e_mac_pj", float("nan"))
    if e_ac is None or e_neuron is None:
        raise SystemExit(f"energy config block {which!r} lacks e_ac_pj/e_neuron_update_pj")

    constants = energy_mod.EnergyConstants(
        label=str(block.get("label", which)),
        e_mac_pj=float(e_mac),
        e_ac_pj=float(e_ac),
        e_neuron_update_pj=float(e_neuron),
    )

    # Drift check against the module's own citation-carrying defaults.
    try:
        builtin = energy_mod.load_constants(which)
    except KeyError:
        builtin = None
    if builtin is not None:
        for field in ("e_ac_pj", "e_neuron_update_pj"):
            a, b = getattr(constants, field), getattr(builtin, field)
            if not (math.isnan(a) and math.isnan(b)) and a != b:
                log.warning("energy constant %s differs: config %.4g vs metrics/energy.py %.4g "
                            "-- using the CONFIG value", field, a, b)

    meta = {
        "active_set": which,
        "label": constants.label,
        "e_ac_pj": constants.e_ac_pj,
        "e_neuron_update_pj": constants.e_neuron_update_pj,
        "source": str(energy_config.relative_to(ROOT)) if energy_config.is_relative_to(ROOT)
                  else str(energy_config),
        "formula": "E_pred = total_synops_per_prediction * e_ac_pj "
                   "+ neuron_updates_per_prediction * e_neuron_update_pj",
        "estimate_disclaimer": (cfg.get("disclosure") or {}).get(
            "estimate_disclaimer", energy_mod.ESTIMATE_DISCLAIMER).strip(),
    }
    return constants, meta


def run_energy_pj(run: dict, constants: energy_mod.EnergyConstants) -> float:
    """Estimated pJ per prediction for one run, via metrics/energy.py arithmetic.

    Readout MACs are not recorded by 07_ablation_rates.py, so they are zero
    here. That makes every arm's energy a *lower bound* by the same missing
    term -- consistent across arms, so the between-arm comparison holds, but
    not directly comparable to the readout-inclusive number in
    results/energy_latency.json.
    """
    result = energy_mod.EnergyResult(
        model="SNN",
        constants=constants,
        synops_per_pred=float(run["total_synops_per_prediction"]),
        neuron_updates_per_pred=float(run["neuron_updates_per_prediction"]),
        macs_per_pred=0.0,
        accuracy=float(run["test_mean_r2"]),
    )
    return result.total_pj


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------

def discover(ablation_dir: Path) -> tuple[dict[str, dict[int, dict]], list[str]]:
    """Return ``{arm: {seed: run_payload}}`` plus a list of human-readable notes."""
    notes: list[str] = []
    runs: dict[str, dict[int, dict]] = {}
    if not ablation_dir.is_dir():
        notes.append(f"ablation dir {ablation_dir} does not exist -- zero runs found")
        return runs, notes

    for path in sorted(ablation_dir.glob("*_seed*.json"), key=lambda p: p.name):
        m = FNAME_RE.match(path.name)
        if not m:
            notes.append(f"skipped {path.name}: filename does not match <arm>_seed<seed>.json")
            continue
        fname_arm, fname_seed = m.group("arm"), int(m.group("seed"))
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            # A run still writing its file, or a crashed run. Not fatal.
            notes.append(f"skipped {path.name}: unreadable ({exc.__class__.__name__}: {exc})")
            continue
        if not isinstance(payload, dict) or not payload:
            notes.append(f"skipped {path.name}: empty or not a JSON object")
            continue

        for arm, run in payload.items():
            if not isinstance(run, dict):
                notes.append(f"skipped {path.name}[{arm}]: not an object")
                continue
            if "error" in run:
                notes.append(f"FAILED RUN {path.name}[{arm}]: {run['error']}")
                continue
            missing = [k for k in ("test_mean_r2", "total_synops_per_prediction",
                                   "neuron_updates_per_prediction") if k not in run]
            if missing:
                notes.append(f"skipped {path.name}[{arm}]: missing keys {missing}")
                continue
            seed = int(run.get("seed", fname_seed))
            if arm != fname_arm:
                notes.append(f"note {path.name}: inner key {arm!r} != filename arm {fname_arm!r} "
                             f"-- grouped under the inner key")
            if seed != fname_seed:
                notes.append(f"note {path.name}: inner seed {seed} != filename seed {fname_seed} "
                             f"-- grouped under the inner seed")
            slot = runs.setdefault(arm, {})
            if seed in slot:
                notes.append(f"duplicate run for {arm} seed {seed} -- kept {path.name}")
            run = dict(run)
            run["_source_file"] = path.name
            slot[seed] = run
    return runs, notes


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def mean_std(values: list[float]) -> dict:
    """Mean and SAMPLE std (ddof=1). std is None when n < 2 -- one seed has no spread."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0, "values": []}
    std = float(np.std(arr, ddof=1)) if arr.size >= 2 else None
    return {"mean": float(arr.mean()), "std": std, "n": int(arr.size),
            "values": [float(v) for v in arr]}


def band(stat: dict) -> tuple[float, float] | None:
    """[mean - 1 SD, mean + 1 SD]; a single seed collapses to a point."""
    if stat["mean"] is None:
        return None
    s = stat["std"] or 0.0
    return (stat["mean"] - s, stat["mean"] + s)


def bands_overlap(a: tuple[float, float] | None, b: tuple[float, float] | None) -> bool | None:
    if a is None or b is None:
        return None
    return a[0] <= b[1] and b[0] <= a[1]


def summarise_arm(arm: str, seed_runs: dict[int, dict],
                  constants: energy_mod.EnergyConstants) -> dict:
    seeds = sorted(seed_runs)
    runs = [seed_runs[s] for s in seeds]

    def col(key: str) -> list[float]:
        out = []
        for r in runs:
            v = r.get(key)
            out.append(float(v) if isinstance(v, (int, float)) else float("nan"))
        return out

    r2 = col("test_mean_r2")
    synops = col("total_synops_per_prediction")
    updates = col("neuron_updates_per_prediction")
    energies = [run_energy_pj(r, constants) for r in runs]
    eff = [a / (b / 1e6) if b else float("nan") for a, b in zip(r2, synops)]

    epochs_run = col("epochs_run")
    epochs_req = col("epochs_requested")
    ceiling_seeds = [s for s, er, eq in zip(seeds, epochs_run, epochs_req)
                     if not math.isnan(er) and not math.isnan(eq) and er >= eq]

    return {
        "role": ARM_ROLE.get(arm, "unlabelled arm"),
        "seeds_present": seeds,
        "n_runs": len(seeds),
        "source_files": [r.get("_source_file") for r in runs],
        "test_mean_r2": mean_std(r2),
        "total_synops_per_prediction": mean_std(synops),
        "neuron_updates_per_prediction": mean_std(updates),
        "r2_per_msynop": mean_std(eff),
        "estimated_energy_pj_per_prediction": mean_std(energies),
        "estimated_energy_nj_per_prediction": mean_std([e / 1e3 for e in energies]),
        "epochs_run": mean_std(epochs_run),
        "epochs_requested": mean_std(epochs_req),
        "hit_epoch_ceiling_seeds": ceiling_seeds,
        "hit_epoch_ceiling": bool(ceiling_seeds),
        "best_val_r2": mean_std(col("best_val_r2")),
        "test_worst_dof_r2": mean_std(col("test_worst_dof_r2")),
        "test_rmse_mean": mean_std(col("test_rmse_mean")),
        "n_ticks": sorted({int(r["n_ticks"]) for r in runs if "n_ticks" in r}),
        "base_rate_hz": sorted({int(r["base_rate_hz"]) for r in runs if "base_rate_hz" in r}),
        "n_predictions": sorted({int(r["n_predictions"]) for r in runs if "n_predictions" in r}),
        "n_parameters": sorted({int(r["n_parameters"]) for r in runs if "n_parameters" in r}),
        "max_windows": sorted({int(r["max_windows"]) for r in runs if "max_windows" in r}),
        # Runs are globbed off disk and accumulate across sessions, so a stale
        # file from before the held-out-acquisition fix would otherwise be
        # averaged in beside a current one. Distinct entries here mean the arm's
        # mean is taken over runs that did not share a test set.
        "split_protocols": sorted({
            json.dumps(r.get("split_protocol", {}).get("test_acquisitions", "UNRECORDED"),
                       sort_keys=True)
            for r in runs}),
    }


def verdicts(summary: dict[str, dict]) -> dict:
    """Pairwise overlap verdicts on accuracy and on estimated energy."""
    arms = [a for a in ARM_ORDER if a in summary] + \
           [a for a in summary if a not in ARM_ORDER]
    pairs = []
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            # A single-seed arm has no spread; a point-vs-point comparison would
            # read NO TIE almost by construction, so it is withheld instead.
            enough = summary[a]["n_runs"] >= 2 and summary[b]["n_runs"] >= 2
            acc = bands_overlap(band(summary[a]["test_mean_r2"]),
                                band(summary[b]["test_mean_r2"])) if enough else None
            eng = bands_overlap(band(summary[a]["estimated_energy_pj_per_prediction"]),
                                band(summary[b]["estimated_energy_pj_per_prediction"])) \
                if enough else None
            pairs.append({
                "arms": [a, b],
                "accuracy_verdict": None if acc is None else ("TIE" if acc else "NO TIE"),
                "verdict_withheld_reason": None if enough else
                    "fewer than 2 seeds on at least one arm -- no spread estimate",
                "energy_bands_overlap": eng,
                "delta_mean_r2": (summary[a]["test_mean_r2"]["mean"] -
                                  summary[b]["test_mean_r2"]["mean"])
                if summary[a]["test_mean_r2"]["mean"] is not None
                and summary[b]["test_mean_r2"]["mean"] is not None else None,
            })

    known = [p for p in pairs if p["accuracy_verdict"] is not None]
    # Say how many pairs the verdict actually covers. "TIE across all arms" would
    # be a false summary while some pairs are still one-seeded and undecidable.
    scope = ("across all 3 pairs of arms" if len(known) == len(pairs) == 3
             else f"across the {len(known)} of {len(pairs)} arm-pairs that have "
                  f">= 2 seeds on both sides")
    if not known:
        overall = ("UNDETERMINED (no pair of arms yet has >= 2 seeds on both sides, "
                   "so no spread can be compared)")
    elif all(p["accuracy_verdict"] == "TIE" for p in known):
        overall = f"TIE on accuracy {scope}"
    elif all(p["accuracy_verdict"] == "NO TIE" for p in known):
        overall = f"NO TIE on accuracy: every pair is separated, {scope}"
    else:
        sep = ["/".join(p["arms"]) for p in known if p["accuracy_verdict"] == "NO TIE"]
        overall = (f"MIXED ({scope}): separated pairs = " + ", ".join(sep))

    return {"rule": OVERLAP_RULE, "overall_accuracy_verdict": overall, "pairwise": pairs,
            "n_seeds_per_arm": {a: summary[a]["n_runs"] for a in arms},
            "significance_claim": "none -- n=3 seeds does not support a significance test"}


def c1_reading(summary: dict[str, dict], vd: dict, complete: bool) -> list[str]:
    """The plain-language reading of what the numbers say about claim C1."""
    lines: list[str] = []
    prop = "phase_accumulator"
    if prop not in summary:
        lines.append("phase_accumulator has no runs yet -- C1 cannot be read from this data.")
        return lines

    prop_r2 = summary[prop]["test_mean_r2"]["mean"]
    prop_e = summary[prop]["estimated_energy_pj_per_prediction"]["mean"]
    controls = [a for a in summary if a != prop]
    if not controls:
        lines.append("No control arm present yet -- C1 cannot be read from this data.")
        return lines

    prefix = "PROVISIONAL (partial sweep): " if not complete else ""
    for ctrl in [a for a in ARM_ORDER if a in controls] + \
                [a for a in controls if a not in ARM_ORDER]:
        c_r2 = summary[ctrl]["test_mean_r2"]["mean"]
        c_e = summary[ctrl]["estimated_energy_pj_per_prediction"]["mean"]
        pair = next(p for p in vd["pairwise"] if set(p["arms"]) == {prop, ctrl})
        tie = pair["accuracy_verdict"]
        ratio = (prop_e / c_e) if c_e else float("nan")
        if tie == "TIE" and c_e < prop_e:
            lines.append(
                f"{prefix}{ctrl} MATCHES phase_accumulator on accuracy "
                f"(bands overlap; mean R2 {c_r2:.4f} vs {prop_r2:.4f}) at "
                f"{ratio:.2f}x LESS estimated energy "
                f"({c_e/1e3:,.0f} vs {prop_e/1e3:,.0f} nJ/prediction). "
                f"On the accuracy-per-joule plane C1 is NOT SUPPORTED against this control.")
        elif tie == "TIE":
            lines.append(
                f"{prefix}{ctrl} matches phase_accumulator on accuracy "
                f"(bands overlap; mean R2 {c_r2:.4f} vs {prop_r2:.4f}) but costs "
                f"{c_e/prop_e:.2f}x MORE estimated energy "
                f"({c_e/1e3:,.0f} vs {prop_e/1e3:,.0f} nJ/prediction). "
                f"C1 is supported against this control on energy at equal accuracy.")
        elif tie == "NO TIE" and prop_r2 > c_r2:
            lines.append(
                f"{prefix}phase_accumulator is ahead of {ctrl} on accuracy "
                f"(bands disjoint; {prop_r2:.4f} vs {c_r2:.4f}) at "
                f"{prop_e/1e3:,.0f} vs {c_e/1e3:,.0f} nJ/prediction estimated.")
        elif tie == "NO TIE":
            lines.append(
                f"{prefix}{ctrl} BEATS phase_accumulator on accuracy "
                f"(bands disjoint; {c_r2:.4f} vs {prop_r2:.4f}) at "
                f"{c_e/1e3:,.0f} vs {prop_e/1e3:,.0f} nJ/prediction estimated. "
                f"C1 is NOT SUPPORTED against this control.")
        else:
            lines.append(
                f"{prefix}{ctrl}: accuracy verdict UNDETERMINED (fewer than 2 seeds on "
                f"one of the arms, so there is no spread to compare). Point estimates so "
                f"far: R2 {c_r2:.4f} at {c_e/1e3:,.0f} nJ vs phase_accumulator "
                f"{prop_r2:.4f} at {prop_e/1e3:,.0f} nJ per prediction, estimated.")
    return lines


def harness_check(summary: dict[str, dict], runs: dict[str, dict[int, dict]]) -> dict:
    """Did phase_accumulator at the headline seed reproduce RESULTS.md's R2?"""
    out = {"reference_r2": HEADLINE_SNN_R2, "reference_source": "RESULTS.md section 2 (SNN, 45 epochs)",
           "tolerance": HEADLINE_TOLERANCE, "seed": HEADLINE_SEED,
           "observed_r2": None, "delta": None, "within_tolerance": None,
           "arm_mean_r2": None, "arm_mean_delta": None,
           "note": "Same recipe, different harness and epoch budget; this is a "
                   "consistency check, not a replication."}
    arm = summary.get("phase_accumulator")
    if arm is None:
        out["note"] = "phase_accumulator absent -- no consistency check possible."
        return out
    out["arm_mean_r2"] = arm["test_mean_r2"]["mean"]
    if out["arm_mean_r2"] is not None:
        out["arm_mean_delta"] = out["arm_mean_r2"] - HEADLINE_SNN_R2
    run = runs.get("phase_accumulator", {}).get(HEADLINE_SEED)
    if run is not None:
        out["observed_r2"] = float(run["test_mean_r2"])
        out["delta"] = out["observed_r2"] - HEADLINE_SNN_R2
        out["within_tolerance"] = abs(out["delta"]) <= HEADLINE_TOLERANCE
    return out


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------

def fmt(stat: dict, spec: str, scale: float = 1.0) -> str:
    if stat["mean"] is None:
        return "n/a"
    m = stat["mean"] / scale
    if stat["std"] is None:
        return f"{m:{spec}} +/- n/a"
    return f"{m:{spec}} +/- {stat['std'] / scale:{spec}}"


def print_report(summary: dict, vd: dict, completeness: dict, const_meta: dict,
                 reading: list[str], hcheck: dict, notes: list[str]) -> None:
    arms = [a for a in ARM_ORDER if a in summary] + [a for a in summary if a not in ARM_ORDER]
    W = 100
    print()
    print("=" * W)
    print("C1 ABLATION -- AGGREGATE OVER SEEDS  (multi-rate encoding vs synchronous controls)")
    print("=" * W)
    print(f"runs found: {completeness['n_found']}/{completeness['n_expected']}"
          f"   complete: {completeness['complete']}")
    if completeness["missing"]:
        print("MISSING RUNS (this report is PARTIAL):")
        for arm, seeds in completeness["missing"].items():
            print(f"    {arm:<20} seeds {', '.join(str(s) for s in seeds)}")

    # Every arm must have been scored on the same test set, or the comparison
    # between arms is not a comparison of clocking strategies. Runs are read off
    # disk by glob, so a file left over from an earlier protocol looks exactly
    # like a current one.
    protocols = sorted({p for s in summary.values() for p in s.get("split_protocols", [])})
    if len(protocols) > 1 or protocols == ['"UNRECORDED"']:
        print()
        print("!! SPLIT PROTOCOL PROBLEM -- these arms are NOT comparable:")
        for protocol in protocols:
            arms_with = [a for a, s in summary.items()
                         if protocol in s.get("split_protocols", [])]
            label = ("UNRECORDED (predates the held-out-acquisition fix)"
                     if protocol == '"UNRECORDED"' else f"test_acquisitions={protocol}")
            print(f"    {label:<58} {', '.join(sorted(arms_with))}")
        print("   Delete the stale run files and re-run the sweep.")
    print()

    print("-" * W)
    print("ACCURACY AND ESTIMATED ENERGY   (mean +/- sample SD, ddof=1, across seeds)")
    print("-" * W)
    print(f"{'arm':<20}{'n':>3}{'test R2':>18}{'SynOps/pred (M)':>22}"
          f"{'R2 per MSynOp':>18}{'est. energy nJ/pred':>24}")
    for arm in arms:
        s = summary[arm]
        print(f"{arm:<20}{s['n_runs']:>3}"
              f"{fmt(s['test_mean_r2'], '.4f'):>18}"
              f"{fmt(s['total_synops_per_prediction'], '.3f', 1e6):>22}"
              f"{fmt(s['r2_per_msynop'], '.4f'):>18}"
              f"{fmt(s['estimated_energy_pj_per_prediction'], ',.1f', 1e3):>24}")
    print()
    print(f"energy model: {const_meta['label']}  ({const_meta['active_set']}, "
          f"from {const_meta['source']})")
    print(f"  {const_meta['formula']}")
    print(f"  e_ac_pj = {const_meta['e_ac_pj']}   "
          f"e_neuron_update_pj = {const_meta['e_neuron_update_pj']}")
    print("  ESTIMATED, NOT HARDWARE-MEASURED. " + const_meta["estimate_disclaimer"])
    print()

    print("-" * W)
    print("TRAINING DIAGNOSTICS   (is the number trustworthy?)")
    print("-" * W)
    print(f"{'arm':<20}{'epochs_run':>18}{'ceiling':>10}{'best_val_R2':>18}"
          f"{'worst-DOF R2':>18}{'ticks':>8}{'Hz':>8}")
    for arm in arms:
        s = summary[arm]
        ceiling = "HIT" if s["hit_epoch_ceiling"] else "no"
        print(f"{arm:<20}{fmt(s['epochs_run'], '.1f'):>18}{ceiling:>10}"
              f"{fmt(s['best_val_r2'], '.4f'):>18}"
              f"{fmt(s['test_worst_dof_r2'], '.4f'):>18}"
              f"{'/'.join(str(t) for t in s['n_ticks']):>8}"
              f"{'/'.join(str(t) for t in s['base_rate_hz']):>8}")
    ceil_arms = [a for a in arms if summary[a]["hit_epoch_ceiling"]]
    if ceil_arms:
        print()
        for a in ceil_arms:
            print(f"  !! {a} hit the {int(summary[a]['epochs_requested']['mean'] or 0)}-epoch "
                  f"ceiling on seeds {summary[a]['hit_epoch_ceiling_seeds']} without "
                  f"early-stopping -- that arm may NOT be converged and its R2 is a "
                  f"lower bound.")
    else:
        print()
        print("  all present runs early-stopped before the epoch ceiling.")
    print()

    print("-" * W)
    print("ACCURACY VERDICT")
    print("-" * W)
    for line in OVERLAP_RULE.split(". "):
        if line.strip():
            print("  " + line.strip().rstrip(".") + ".")
    print()
    for p in vd["pairwise"]:
        a, b = p["arms"]
        v = p["accuracy_verdict"] or "UNDETERMINED"
        d = p["delta_mean_r2"]
        dtxt = f"   d(mean R2) = {d:+.4f}" if d is not None else ""
        why = f"   [{p['verdict_withheld_reason']}]" if p.get("verdict_withheld_reason") else ""
        print(f"  {a:<20} vs {b:<20} {v:<12}{dtxt}{why}")
    print()
    print(f"  OVERALL: {vd['overall_accuracy_verdict']}")
    print(f"  seeds per arm: {vd['n_seeds_per_arm']}")
    print()

    print("-" * W)
    print("WHAT THIS SAYS ABOUT CLAIM C1")
    print("-" * W)
    for line in reading:
        print("  * " + line)
    print()

    print("-" * W)
    print("HARNESS CONSISTENCY CHECK   (phase_accumulator vs the RESULTS.md headline)")
    print("-" * W)
    print(f"  reference: R2 {hcheck['reference_r2']:.4f}  ({hcheck['reference_source']})")
    if hcheck["observed_r2"] is not None:
        verdict = "WITHIN" if hcheck["within_tolerance"] else "OUTSIDE"
        print(f"  seed {hcheck['seed']}: R2 {hcheck['observed_r2']:.4f}  "
              f"delta {hcheck['delta']:+.4f}  -> {verdict} +/-{hcheck['tolerance']}")
    else:
        print(f"  seed {hcheck['seed']}: not present yet")
    if hcheck["arm_mean_r2"] is not None:
        print(f"  arm mean over seeds: R2 {hcheck['arm_mean_r2']:.4f}  "
              f"delta {hcheck['arm_mean_delta']:+.4f}")
    print(f"  {hcheck['note']}")
    print()

    if notes:
        print("-" * W)
        print("NOTES FROM DISCOVERY")
        print("-" * W)
        for n in notes:
            print("  - " + n)
        print()
    print("=" * W)


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------

# Palette: dataviz reference instance, categorical slots 1-3 (blue/orange/aqua).
# Validated all-pairs in both modes with scripts/validate_palette.js:
#   light  worst CVD dE 9.2, worst normal-vision dE 24.0
#   dark   worst CVD dE 9.4, worst normal-vision dE 20.9
# Aqua is sub-3:1 on the light surface, so the relief rule applies -- every
# point carries a visible direct label and the stdout/JSON table is the twin.
THEME = {
    "light": {
        "page": "#f9f9f7", "surface": "#fcfcfb",
        "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7", "bandfill": "#e1e0d9",
        "series": {"phase_accumulator": "#2a78d6", "resample_common": "#eb6834",
                   "downsample_common": "#1baf7a"},
    },
    "dark": {
        "page": "#0d0d0d", "surface": "#1a1a19",
        "ink": "#ffffff", "ink2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835", "bandfill": "#383835",
        "series": {"phase_accumulator": "#3987e5", "resample_common": "#d95926",
                   "downsample_common": "#199e70"},
    },
}
FALLBACK_SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]


def make_figure(summary: dict, vd: dict, const_meta: dict, completeness: dict,
                out_path: Path, mode: str = "light") -> Path | None:
    """Accuracy vs estimated energy: one point per arm, error bars on both axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    arms = [a for a in ARM_ORDER if a in summary] + [a for a in summary if a not in ARM_ORDER]
    plotted = [a for a in arms
               if summary[a]["test_mean_r2"]["mean"] is not None
               and summary[a]["estimated_energy_pj_per_prediction"]["mean"] is not None]
    if not plotted:
        log.warning("no arm has both an R2 and an energy figure -- figure skipped")
        return None

    t = THEME[mode]
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(9.0, 6.0), dpi=200)
    fig.patch.set_facecolor(t["page"])
    ax.set_facecolor(t["surface"])

    xs, ys, xerr, yerr = {}, {}, {}, {}
    for arm in plotted:
        e = summary[arm]["estimated_energy_pj_per_prediction"]
        r = summary[arm]["test_mean_r2"]
        xs[arm] = e["mean"] / 1e3                      # nJ per prediction
        ys[arm] = r["mean"]
        xerr[arm] = (e["std"] or 0.0) / 1e3
        yerr[arm] = r["std"] or 0.0

    # The honest reading, drawn: a band at the PROPOSED arm's mean +/- 1 SD. Any
    # control whose marker sits inside this band is tied with it on accuracy by
    # the stated rule, and the reader can see that without arithmetic.
    ref = "phase_accumulator" if "phase_accumulator" in plotted else None
    if ref is not None:
        lo, hi = ys[ref] - yerr[ref], ys[ref] + yerr[ref]
        ax.axhspan(lo, hi, color=t["bandfill"], alpha=0.9, zorder=0, linewidth=0)
        ax.axhline(ys[ref], color=t["axis"], linewidth=1.0, zorder=1)

    # THE SHARPEST READING OF THE ABLATION, DRAWN. Join the two CONTROLS with a
    # straight line and see where the proposed arm falls relative to it. If
    # multi-rate clocking bought anything beyond what its energy budget buys, the
    # blue point would sit ABOVE this line. It sits on it, and the residual is
    # reported in the annotation so nobody has to take the picture's word for it.
    # This does not depend on the n<=3 overlap statistics at all.
    controls = [a for a in plotted if a != ref]
    if ref is not None and len(controls) == 2:
        c_lo, c_hi = sorted(controls, key=lambda a: xs[a])
        span = xs[c_hi] - xs[c_lo]
        if span > 0:
            frac = (xs[ref] - xs[c_lo]) / span
            predicted = ys[c_lo] + frac * (ys[c_hi] - ys[c_lo])
            residual = ys[ref] - predicted
            sd = yerr[ref] or float("nan")
            ax.plot([xs[c_lo], xs[c_hi]], [ys[c_lo], ys[c_hi]],
                    linestyle=(0, (6, 4)), linewidth=1.6, color=t["axis"],
                    zorder=2, dash_capstyle="round")
            ax.annotate(
                f"line through the two controls\n"
                f"proposed arm sits {residual:+.4f} R2 off it"
                + (f" ({abs(residual) / sd:.2f} SD)" if sd == sd and sd > 0 else ""),
                xy=(xs[ref], predicted),
                # Parked low-left, clear of the arm labels that sit just under
                # their own markers; the leader line carries the association.
                xytext=(xs[ref] - 0.42 * span, predicted - 5.6 * (sd if sd == sd else 0.004)),
                fontsize=9.5, color=t["muted"], linespacing=1.35,
                ha="center", va="top", zorder=6,
                arrowprops=dict(arrowstyle="-", color=t["axis"], linewidth=1.0,
                                shrinkA=2, shrinkB=4),
            )

    ax.set_axisbelow(True)
    ax.grid(True, which="major", color=t["grid"], linewidth=0.8, linestyle="-")

    for arm in plotted:
        colour = t["series"].get(arm) or FALLBACK_SERIES[plotted.index(arm) % 3]
        ax.errorbar(xs[arm], ys[arm], xerr=xerr[arm] or None, yerr=yerr[arm] or None,
                    fmt="o", markersize=9, color=colour, ecolor=colour,
                    elinewidth=2.0, capsize=4, capthick=2.0,
                    markeredgecolor=t["surface"], markeredgewidth=2.0, zorder=5)

    # Axis ranges. x is a ratio scale -> anchored at zero, so the energy gap is
    # read at true proportion. y is NOT zero-based (R2 near 0.8 would be a
    # sliver), so a minimum span is enforced: a hair-thin y-range would magnify
    # a 0.01 R2 difference into a visual gulf, which is exactly the dishonesty
    # this figure exists to avoid.
    xmax = max(xs[a] + xerr[a] for a in plotted)
    ax.set_xlim(0, xmax * 1.18)
    y_lo = min(ys[a] - yerr[a] for a in plotted)
    y_hi = max(ys[a] + yerr[a] for a in plotted)
    min_span = 0.12
    centre = (y_lo + y_hi) / 2
    span = max(y_hi - y_lo + 0.05, min_span)
    ax.set_ylim(centre - span / 2, centre + span / 2)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(t["axis"])
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(colors=t["muted"], labelsize=9, length=4, width=1.0)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(t["muted"])

    # Direct labels: three points, so each is labelled (form ladder 1-3) -- and
    # aqua is sub-3:1 on the light surface, so labels are the required relief.
    # Text wears ink tokens, never the series colour; the marker carries identity.
    # Placement: centred above by default, flipped below when two points sit
    # close together in x, and pulled inboard near either edge so nothing is
    # clipped by the axes.
    x_lo, x_hi = ax.get_xlim()
    order = sorted(plotted, key=lambda a: xs[a])
    # Strict alternation in x-order: horizontal neighbours never share a band,
    # so two wide labels cannot overprint each other however close the points.
    flip = {a: (i % 2 == 1) for i, a in enumerate(order)}
    for arm in plotted:
        n = summary[arm]["n_runs"]
        sd_txt = f" +/-{yerr[arm]:.3f}" if yerr[arm] else ""
        frac = (xs[arm] - x_lo) / (x_hi - x_lo)
        ha = "left" if frac < 0.18 else ("right" if frac > 0.80 else "center")
        dx = 8 if ha == "left" else (-8 if ha == "right" else 0)
        below = flip[arm]
        ax.annotate(f"{arm}\nR2 {ys[arm]:.3f}{sd_txt} | {xs[arm]:,.0f} nJ | n={n}",
                    xy=(xs[arm], ys[arm]),
                    xytext=(dx, -16 if below else 16), textcoords="offset points",
                    color=t["ink"], fontsize=9, linespacing=1.4,
                    ha=ha, va="top" if below else "bottom", zorder=6)

    handles = [Line2D([], [], marker="o", linestyle="none", markersize=8,
                      markerfacecolor=t["series"].get(a) or FALLBACK_SERIES[i % 3],
                      markeredgecolor=t["surface"], markeredgewidth=1.5,
                      label=f"{a} - {ARM_ROLE.get(a, '')}")
               for i, a in enumerate(plotted)]
    leg = ax.legend(handles=handles, loc="lower left", frameon=False,
                    fontsize=9, labelcolor=t["ink2"], handletextpad=0.6)
    leg.set_zorder(7)

    ax.set_xlabel("Estimated energy per prediction (nJ) -- model-based estimate, "
                  "NOT hardware-measured", color=t["ink2"], fontsize=10, labelpad=10)
    ax.set_ylabel("Test mean R2 (18-DOF finger angles)", color=t["ink2"],
                  fontsize=10, labelpad=10)

    partial = "" if completeness["complete"] else \
        f" [PARTIAL SWEEP: {completeness['n_found']}/{completeness['n_expected']} runs]"
    fig.suptitle("C1 ablation: multi-rate clocking buys no accuracy per joule"
                 if _tie_headline(summary, vd) else
                 "C1 ablation: accuracy vs estimated energy per prediction",
                 x=0.058, y=0.972, ha="left", color=t["ink"], fontsize=15,
                 fontweight="bold")
    ax.set_title("\n".join(textwrap.wrap(_subtitle(summary, vd) + partial, 92)),
                 loc="left", color=t["ink2"], fontsize=10, pad=12)

    caption_parts = [
        ("Shaded band = phase_accumulator mean +/- 1 SD in R2; an arm whose vertical "
         "error bar overlaps this band is TIED with the proposed arm by the rule below. "
         if ref is not None and yerr.get(ref) else
         "No reference band drawn: phase_accumulator has no multi-seed spread yet. ")
        + "Error bars = +/- 1 SD across seeds (sample SD, ddof=1), both axes.",
        f"Band overlap is a DESCRIPTIVE tie test on n<=3 seeds, NOT a significance test. "
        f"y-axis is not zero-based (span {span:.2f} R2); the energy axis is.",
        f"Energy = SynOps x {const_meta['e_ac_pj']} pJ + neuron updates x "
        f"{const_meta['e_neuron_update_pj']} pJ ({const_meta['label']}), datapath only, "
        f"readout MACs excluded. ESTIMATED, NOT HARDWARE-MEASURED.",
    ]
    caption = "\n".join("\n".join(textwrap.wrap(p, 148)) for p in caption_parts)
    fig.text(0.058, 0.022, caption, ha="left", va="bottom", color=t["muted"],
             fontsize=7.0, linespacing=1.6)

    fig.subplots_adjust(left=0.105, right=0.975, top=0.845, bottom=0.27)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("figure -> %s", out_path)
    return out_path


def _tie_headline(summary: dict, vd: dict) -> bool:
    """True when a cheaper arm ties phase_accumulator -- the negative result."""
    prop = "phase_accumulator"
    if prop not in summary:
        return False
    pe = summary[prop]["estimated_energy_pj_per_prediction"]["mean"]
    if pe is None:
        return False
    for p in vd["pairwise"]:
        if prop not in p["arms"] or p["accuracy_verdict"] != "TIE":
            continue
        other = p["arms"][0] if p["arms"][1] == prop else p["arms"][1]
        oe = summary[other]["estimated_energy_pj_per_prediction"]["mean"]
        if oe is not None and oe < pe:
            return True
    return False


def _subtitle(summary: dict, vd: dict) -> str:
    prop = "phase_accumulator"
    if _tie_headline(summary, vd):
        pe = summary[prop]["estimated_energy_pj_per_prediction"]["mean"]
        cheapest = min(
            (a for a in summary
             if summary[a]["estimated_energy_pj_per_prediction"]["mean"] is not None),
            key=lambda a: summary[a]["estimated_energy_pj_per_prediction"]["mean"])
        ce = summary[cheapest]["estimated_energy_pj_per_prediction"]["mean"]
        return (f"{cheapest} matches the proposed arm's accuracy at "
                f"{pe / ce:.1f}x less estimated energy")
    return vd["overall_accuracy_verdict"]


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablation-dir", type=Path, default=ROOT / "results" / "ablation",
                    help="directory of <arm>_seed<seed>.json files from 07_ablation_rates.py")
    ap.add_argument("--energy-config", type=Path, default=ROOT / "configs" / "energy.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "ablation_rates.json",
                    help="aggregate JSON (canonical path)")
    ap.add_argument("--figure", type=Path,
                    default=ROOT / "results" / "figures" / "ablation_accuracy_vs_energy.png")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--dark-variant", action="store_true", default=True,
                    help="also render a dark-mode PNG beside the figure")
    ap.add_argument("--no-dark-variant", dest="dark_variant", action="store_false")
    ap.add_argument("--expect-seeds", type=int, nargs="+", default=EXPECTED_SEEDS)
    ap.add_argument("--expect-arms", nargs="+", default=ARM_ORDER)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    constants, const_meta = load_energy_constants(args.energy_config)
    runs, notes = discover(args.ablation_dir)

    summary = {arm: summarise_arm(arm, seed_runs, constants)
               for arm, seed_runs in runs.items() if seed_runs}

    missing: dict[str, list[int]] = {}
    for arm in args.expect_arms:
        absent = [s for s in args.expect_seeds if s not in runs.get(arm, {})]
        if absent:
            missing[arm] = absent
    n_expected = len(args.expect_arms) * len(args.expect_seeds)
    n_found = sum(len(v) for v in runs.values())
    completeness = {
        "expected_arms": list(args.expect_arms),
        "expected_seeds": list(args.expect_seeds),
        "n_expected": n_expected,
        "n_found": n_found,
        "complete": not missing,
        "missing": missing,
        "present": {a: sorted(runs.get(a, {})) for a in args.expect_arms},
        "unexpected_arms": sorted(set(runs) - set(args.expect_arms)),
    }

    vd = verdicts(summary) if summary else {
        "rule": OVERLAP_RULE, "overall_accuracy_verdict": "UNDETERMINED (no runs found)",
        "pairwise": [], "n_seeds_per_arm": {},
        "significance_claim": "none -- no runs"}
    reading = c1_reading(summary, vd, completeness["complete"]) if summary else \
        ["No runs found; nothing can be said about C1 yet."]
    hcheck = harness_check(summary, runs)

    figure_paths: list[str] = []
    if not args.no_figure and summary:
        p = make_figure(summary, vd, const_meta, completeness, args.figure, mode="light")
        if p:
            figure_paths.append(str(p))
        if args.dark_variant:
            dark = args.figure.with_name(args.figure.stem + "_dark" + args.figure.suffix)
            p = make_figure(summary, vd, const_meta, completeness, dark, mode="dark")
            if p:
                figure_paths.append(str(p))

    aggregate = {
        "_what": "Aggregate of the multi-seed C1 rate ablation "
                 "(results/ablation/<arm>_seed<seed>.json), produced by "
                 "scripts/08_aggregate_ablation.py.",
        "_energy_disclaimer": "ALL ENERGY FIGURES ARE ESTIMATED, NOT HARDWARE-MEASURED. "
                              + const_meta["estimate_disclaimer"],
        "_statistics": "mean +/- sample standard deviation (ddof=1) across seeds. "
                       "std is null when n < 2.",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dir": str(args.ablation_dir),
        "completeness": completeness,
        "energy_model": const_meta,
        "arms": summary,
        "verdict": vd,
        "c1_reading": reading,
        "harness_consistency_check": hcheck,
        "figures": figure_paths,
        "discovery_notes": notes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(aggregate, indent=2, default=str), encoding="utf-8")

    print_report(summary, vd, completeness, const_meta, reading, hcheck, notes)
    print(f"aggregate -> {args.out}")
    for p in figure_paths:
        print(f"figure    -> {p}")
    if not completeness["complete"]:
        print("\nTHIS REPORT IS PARTIAL. Re-run when the remaining sweep files land.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
