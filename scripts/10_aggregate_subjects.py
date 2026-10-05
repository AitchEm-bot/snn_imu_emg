#!/usr/bin/env python
"""Aggregate the validation campaign into the FACTOR TABLE that answers the RQ.

    python scripts/10_aggregate_subjects.py --results results/uni

THE RESEARCH QUESTION (VALIDATION.md section 0):

    Which design factors govern the accuracy and estimated energy cost of
    EMG+IMU finger-kinematics regression when it must generalise across
    sessions -- and does a spiking architecture change the trade-off between
    them?

One block per factor, each read from what run_uni.sh writes:

    protocol       V1     protocol_s<S>.seed<SD>.{io,both}.json   (+ within-session
                          val R2 from s<S>/{snn,cnn}_s<SD>/*_training.json)
    architecture_emg V7   emg_only/{protocol,energy}_s<S>.seed<SD>*.json -- the
                          same matched-pair code on EMG-only inputs
    architecture   V2 V3  the same scores + energy_s<S>.seed<SD>.json
    sensors        V4     s<S>/<arm>/protocol.{io,both}.json vs the stage-2 CNN
    encoding       V5     c1/s<S>_<arm>_<SD>.json (07: SynOps, calibrated-both)
                          + c1/s<S>_<arm>_<SD>.io.json (09: inputs-only)
    training_data  V6     pretrain_hold<S>/protocol.{io,both}.json vs the
                          subject's own stage-2 SNN

Pre-registered reductions (VALIDATION.md section 2), applied identically to
every factor:
  * metric = MEDIAN per-DOF R2 (the mean is carried in summary.json, never
    headlined);
  * calibrated INPUTS-ONLY ("io") is the headline; calibrated-both and strict
    are reported alongside;
  * seeds are averaged within a subject FIRST, then subjects are summarised as
    mean +/- SD across people, n printed on every row;
  * an energy ratio is quoted only between models within |delta median| <= 0.02;
    otherwise the two neighbouring widths are reported as a BRACKET;
  * amputees (DB8 subjects 11, 12) are never pooled with able-bodied subjects;
  * numbers from different split protocols are never averaged -- mismatches are
    listed and the affected rows withheld (exit status 1).

A factor whose stage has not run prints "not run" and is absent from
summary.json; partial stages are reported with the n they have. Every energy
figure is an ESTIMATE from published per-operation constants (configs/
energy.yaml), never a hardware measurement.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import statistics as st
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("aggregate")

RQ = ("Which design factors govern the accuracy and estimated energy cost of "
      "EMG+IMU finger-kinematics regression when it must generalise across "
      "sessions -- and does a spiking architecture change the trade-off between "
      "them?")
FACTORS = (
    ("protocol", "evaluation protocol & calibration", "V1"),
    ("architecture", "architecture: spiking vs conventional", "V2 V3"),
    ("sensors", "sensor set", "V4"),
    ("encoding", "temporal encoding / clock", "V5"),
    ("training_data", "training data: cross-subject", "V6"),
    ("architecture_emg", "architecture x sensor set: EMG-only", "V7"),
    ("capacity", "capacity frontier, both architectures", "V8"),
)
AMPUTEE_SUBJECTS = {11, 12}          # DB8: 1-10 able-bodied, 11-12 transradial
GATE = 0.02                          # energy.yaml fairness.max_r2_gap
MULTIRATE_ARM = "phase_accumulator"  # the multi-rate arm the C1 controls are against
HEADLINE = "io"

PROTO_RE = re.compile(r"protocol_s(\d+)\.seed(\d+)\.(io|both)\.json$")
LEGACY_RE = re.compile(r"protocol_s(\d+)\.json$")
ENERGY_RE = re.compile(r"energy_s(\d+)\.seed(\d+)\.json$")
C1_RE = re.compile(r"s(\d+)_([a-z_]+)_(\d+)\.json$")
C1_IO_RE = re.compile(r"s(\d+)_([a-z_]+)_(\d+)\.io\.json$")


# ----------------------------------------------------------------- helpers
def _jload(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Non-finite values are DROPPED AND COUNTED, never averaged: statistics.median
# sorts, NaN breaks the ordering, and the "median" of a list containing NaN is
# an arbitrary element -- a poisoned subject would corrupt the other subjects'
# aggregate with no NaN visible in the output (subject 5, 2026-09). A non-zero
# count is reported, lands in summary.json, and fails the run like a protocol
# mismatch does.
NON_FINITE_DROPPED = {"count": 0}


def _clean(values):
    out = []
    for v in values:
        if v is None:
            continue
        if isinstance(v, float) and not math.isfinite(v):
            NON_FINITE_DROPPED["count"] += 1
            continue
        out.append(v)
    return out


def _mean(values):
    values = _clean(values)
    return st.mean(values) if values else None


def _median(values):
    values = _clean(values)
    return float(st.median(values)) if values else None


def _mean_sd(values):
    values = _clean(values)
    if not values:
        return None, None, 0
    if len(values) == 1:
        return values[0], None, 1
    return st.mean(values), st.stdev(values), len(values)


def _fmt(mean, sd=None, n=0, width=7, prec=4):
    if mean is None:
        return f"{'--':>{width}}       "
    if sd is None:
        return f"{mean:>{width}.{prec}f}  (n=1) "
    return f"{mean:>{width}.{prec}f} +/-{sd:.3f}"


def _fmt_e(pj):
    return "     --" if pj is None else f"{pj / 1000:7.0f}"


def _groups(subjects):
    subjects = sorted(subjects)
    return {"able-bodied": [s for s in subjects if s not in AMPUTEE_SUBJECTS],
            "amputee": [s for s in subjects if s in AMPUTEE_SUBJECTS]}


def _group_stats(per_subject: dict):
    """{subject: value} -> {group: {"mean", "sd", "n", "subjects"}}"""
    out = {}
    for g, members in _groups(per_subject).items():
        if not members:
            continue
        mean, sd, n = _mean_sd([per_subject[s] for s in members])
        out[g] = {"mean": mean, "sd": sd, "n": n, "subjects": members}
    return out


def _seed_mean(per_seed: dict, key):
    """per_seed: {seed: payload}; key: callable payload -> value or None."""
    return _mean([key(p) for p in per_seed.values()])


def _score(entry, model, metric):
    """A scripts/09 protocol entry -> the model's score, or None."""
    if not entry:
        return None
    node = entry.get("snn") if model == "snn" else \
        (entry.get("cnn") or {}).get(model.replace("cnn_x", ""))
    return node.get(metric) if node else None


# ----------------------------------------------------------------- loaders
def load_protocol(results: Path):
    """protocol_s<S>.seed<SD>.<variant>.json -> data[variant][subject][seed]."""
    data = {"io": {}, "both": {}}
    for f in sorted(results.glob("protocol_s*.json")):
        m = PROTO_RE.search(f.name)
        if m:
            s, sd, v = int(m.group(1)), int(m.group(2)), m.group(3)
        elif LEGACY_RE.search(f.name):
            s, sd, v = int(LEGACY_RE.search(f.name).group(1)), 0, "both"
        else:
            continue
        data[v].setdefault(s, {})[sd] = _jload(f)
    return data


def protocol_mismatches(per_subject: dict):
    seen = {}
    for seeds in per_subject.values():
        for d in seeds.values():
            for label, entry in d.get("protocols", {}).items():
                sp = entry.get("split_protocol") or {}
                key = (label, tuple(sp.get("test_acquisitions") or ()),
                       tuple(sp.get("val_repetitions") or ()),
                       tuple(sp.get("calibration_repetitions") or ()),
                       sp.get("calibrate_targets"))
                seen.setdefault(label, set()).add(key)
    return [f"{label}: {len(keys)} distinct protocols"
            for label, keys in seen.items() if len(keys) > 1]


def load_within_session(results: Path):
    """Best val R2 (same sessions as training, early-stopping selected) from the
    stage-2 training files -> within[subject][seed] = {"snn": v, "cnn": {w: v}}."""
    within = {}
    for f in sorted(results.glob("s*/*_s*/*_training.json")):
        ms = re.fullmatch(r"s(\d+)", f.parts[-3])
        md = re.fullmatch(r"(snn|cnn)_s(\d+)", f.parts[-2])
        if not (ms and md):
            continue
        s, kind, sd = int(ms.group(1)), md.group(1), int(md.group(2))
        payload = _jload(f)
        slot = within.setdefault(s, {}).setdefault(sd, {})
        if kind == "snn":
            slot["snn"] = payload.get("best_val_r2")
        else:
            slot["cnn"] = {w: v.get("best_val_r2") for w, v in payload.items()
                           if not w.startswith("__") and isinstance(v, dict)}
    return within


def load_energy(results: Path):
    """energy_s<S>.seed<SD>.json (scripts/06) -> energy[subject][seed]."""
    energy = {}
    for f in sorted(results.glob("energy_s*.seed*.json")):
        m = ENERGY_RE.search(f.name)
        if not m:
            continue
        p = _jload(f)
        snn = p.get("snn") or {}
        energy.setdefault(int(m.group(1)), {})[int(m.group(2))] = {
            "snn_pj": snn.get("energy_pj_per_prediction_45nm"),
            "snn_synops": snn.get("total_synops_per_prediction"),
            "cnn_pj": {str(e["cnn_width"]): e.get("cnn_energy_pj_45nm")
                       for e in p.get("comparisons", [])},
            "counted_whole_test_set": snn.get("counted_whole_test_set"),
        }
    return energy


def load_modality(results: Path):
    """s<S>/<arm>/protocol.<variant>.json -> mod[subject][arm][variant]."""
    mod = {}
    for f in sorted(results.glob("s*/*/protocol.*.json")):
        ms = re.fullmatch(r"s(\d+)", f.parts[-3])
        mv = re.fullmatch(r"protocol\.(io|both)\.json", f.name)
        arm = f.parts[-2]
        if not (ms and mv) or re.fullmatch(r"(snn|cnn)_s\d+", arm):
            continue
        mod.setdefault(int(ms.group(1)), {}).setdefault(arm, {})[mv.group(1)] = _jload(f)
    return mod


def load_c1(results: Path, e_ac_pj: float, e_upd_pj: float):
    """c1/s<S>_<arm>_<SD>.json (07) + .io.json (09) -> c1[subject][arm][seed]."""
    c1 = {}
    d = results / "c1"
    if not d.is_dir():
        return c1
    for f in sorted(d.glob("s*_*.json")):
        m_io = C1_IO_RE.fullmatch(f.name)
        m = None if m_io else C1_RE.fullmatch(f.name)
        if m_io:
            s, arm, sd = int(m_io.group(1)), m_io.group(2), int(m_io.group(3))
            p = _jload(f).get("protocols", {})
            slot = c1.setdefault(s, {}).setdefault(arm, {}).setdefault(sd, {})
            slot["io"] = (p.get("calibrated") or {}).get("snn")
            slot["strict"] = (p.get("strict") or {}).get("snn")
        elif m:
            s, arm, sd = int(m.group(1)), m.group(2), int(m.group(3))
            p = (_jload(f) or {}).get(arm) or {}
            if not p or "error" in p:
                continue
            per_dof = p.get("test_r2_per_dof") or []
            slot = c1.setdefault(s, {}).setdefault(arm, {}).setdefault(sd, {})
            slot["both"] = {"mean_active": p.get("test_mean_r2"),
                            "median_per_dof": _median(per_dof)}
            slot["energy_pj"] = (float(p["total_synops_per_prediction"]) * e_ac_pj
                                 + float(p["neuron_updates_per_prediction"]) * e_upd_pj)
            slot["synops"] = p.get("total_synops_per_prediction")
            slot["base_rate_hz"] = p.get("base_rate_hz")
    return c1


def load_pretrain(results: Path):
    """pretrain_hold<S>/protocol.<variant>.json -> pre[subject][variant]."""
    pre = {}
    for d in sorted(results.glob("pretrain_hold*")):
        m = re.fullmatch(r"pretrain_hold(\d+)", d.name)
        if not (m and d.is_dir()):
            continue
        for v in ("io", "both"):
            f = d / f"protocol.{v}.json"
            if f.exists():
                p = _jload(f).get("protocols", {})
                pre.setdefault(int(m.group(1)), {})[v] = {
                    "calibrated": (p.get("calibrated") or {}).get("snn"),
                    "strict": (p.get("strict") or {}).get("snn")}
    return pre


# ----------------------------------------------------------------- factors
def factor_protocol(proto, within, metric):
    """V1: the three protocol levels per model, per group."""
    out = {"variants": {}, "within_session_note":
           "val R2 on the training sessions, mean over active DOFs, selected by "
           "early stopping -- slightly optimistic; the contrast is what matters"}
    for variant in ("io", "both"):
        per_subject = proto[variant]
        if not per_subject:
            continue
        mism = protocol_mismatches(per_subject)
        models = set()
        for seeds in per_subject.values():
            for d in seeds.values():
                for entry in d.get("protocols", {}).values():
                    models.update("cnn_x" + w for w in (entry.get("cnn") or {}))
                    if entry.get("snn"):
                        models.add("snn")
        rows = {}
        for model in sorted(models):
            row = {}
            for label in ("strict", "calibrated"):
                vals = {s: _seed_mean(seeds, lambda p: _score(
                    p.get("protocols", {}).get(label), model, metric))
                        for s, seeds in per_subject.items()}
                row[label] = _group_stats(vals)
            # within-session val from the training files, seed-averaged
            wvals = {}
            for s in per_subject:
                per_seed = within.get(s, {})
                if model == "snn":
                    wvals[s] = _mean([p.get("snn") for p in per_seed.values()])
                else:
                    w = model.replace("cnn_x", "")
                    wvals[s] = _mean([(p.get("cnn") or {}).get(w) for p in per_seed.values()])
            row["within_session_val"] = _group_stats(wvals)
            rows[model] = row
        out["variants"][variant] = {"mismatches": mism, "rows": rows,
                                    "subjects": sorted(per_subject),
                                    "seeds_per_subject": {s: len(v) for s, v in per_subject.items()}}
    return out


def factor_architecture(proto, energy, metric):
    """V2 (matched-pair energy ratio, gate 0.02, bracket rule) and V3 (ceiling),
    per subject on seed-averaged inputs-only medians, then across subjects."""
    per_subject = proto[HEADLINE]
    if not per_subject or not energy:
        return None
    subjects = {}
    for s, seeds in per_subject.items():
        cal = lambda p, m: _score(p.get("protocols", {}).get("calibrated"), m, metric)
        snn_acc = _seed_mean(seeds, lambda p: cal(p, "snn"))
        widths = sorted({w for p in seeds.values()
                         for w in ((p.get("protocols", {}).get("calibrated") or {}).get("cnn") or {})},
                        key=float)
        e_seeds = energy.get(s, {})
        snn_pj = _mean([e["snn_pj"] for e in e_seeds.values()])
        rows = []
        for w in widths:
            acc = _seed_mean(seeds, lambda p, w=w: cal(p, "cnn_x" + w))
            pj = _mean([(e["cnn_pj"] or {}).get(w) for e in e_seeds.values()])
            if acc is None or snn_acc is None:
                continue
            rows.append({"width": w, "score": acc, "gap": acc - snn_acc, "energy_pj": pj,
                         "ratio": (pj / snn_pj) if (pj is not None and snn_pj) else None})
        inside = [r for r in rows if abs(r["gap"]) <= GATE and r["ratio"] is not None]
        below = [r for r in rows if r["gap"] < -GATE]
        above = [r for r in rows if r["gap"] > GATE]
        if inside:
            best = min(inside, key=lambda r: abs(r["gap"]))
            verdict = {"matched": True, "width": best["width"], "ratio": best["ratio"],
                       "gap": best["gap"]}
        else:
            verdict = {"matched": False,
                       "bracket": {"below": max(below, key=lambda r: r["score"]) if below else None,
                                   "above": min(above, key=lambda r: r["score"]) if above else None}}
        best_cnn = max((r["score"] for r in rows), default=None)
        subjects[s] = {"snn_score": snn_acc, "snn_energy_pj": snn_pj,
                       "n_seeds_scored": len(seeds), "n_seeds_energy": len(e_seeds),
                       "rows": rows, "verdict": verdict,
                       "ceiling_gap": (best_cnn - snn_acc) if (best_cnn is not None and snn_acc is not None) else None,
                       "snn_within_gate_of_best_cnn": (best_cnn is not None and snn_acc is not None
                                                      and best_cnn - snn_acc <= GATE)}
    groups = {}
    for g, members in _groups(subjects).items():
        if not members:
            continue
        ratios = [subjects[s]["verdict"]["ratio"] for s in members if subjects[s]["verdict"]["matched"]]
        ceil = {s: subjects[s]["ceiling_gap"] for s in members}
        groups[g] = {"subjects": members,
                     "n_matched": len(ratios), "n_bracketed": len(members) - len(ratios),
                     "ratio_median": _median(ratios),
                     "ratio_min": min(ratios) if ratios else None,
                     "ratio_max": max(ratios) if ratios else None,
                     "ceiling_gap": _group_stats(ceil).get(g),
                     "n_snn_reaches_cnn": sum(subjects[s]["snn_within_gate_of_best_cnn"] for s in members),
                     "snn_energy_pj": _group_stats({s: subjects[s]["snn_energy_pj"] for s in members}).get(g)}
    return {"gate": GATE, "protocol": "calibrated_inputs_only", "metric": metric,
            "subjects": subjects, "groups": groups}


def factor_architecture_emg(proto_emg, energy_emg, proto_full, full_block, metric):
    """V7: the same matched-pair machinery as V2/V3, run on EMG-only inputs.

    Two comparisons, both pre-registered (VALIDATION.md V7):
      * H1 -- does the SNN's energy ratio GROW when the input is sparse
        (EMG alone) rather than dense (EMG+IMU)? Compared against the
        full-sensor ratio median computed on the same subjects.
      * H3 -- what does dropping the IMU do to the SNN's own accuracy, per
        subject, against that subject's full-sensor SNN.
    """
    block = factor_architecture(proto_emg, energy_emg, metric)
    if block is None:
        return None
    emg_snn, full_snn, delta = {}, {}, {}
    for s, seeds in proto_emg[HEADLINE].items():
        cal = lambda p: _score(p.get("protocols", {}).get("calibrated"), "snn", metric)
        e = _seed_mean(seeds, cal)
        f = _seed_mean(proto_full.get(HEADLINE, {}).get(s, {}), cal)
        if e is None:
            continue
        emg_snn[s] = e
        if f is not None:
            full_snn[s] = f
            delta[s] = e - f
    block["snn_emg_vs_full"] = {"emg_only": _group_stats(emg_snn),
                                "full_sensor": _group_stats(full_snn),
                                "delta": _group_stats(delta),
                                "per_subject_delta": delta}
    # H1: ratio medians, EMG-only against full-sensor, able-bodied
    full_groups = (full_block or {}).get("groups", {})
    block["h1_ratio_comparison"] = {
        g: {"emg_only_ratio_median": (block["groups"].get(g) or {}).get("ratio_median"),
            "full_sensor_ratio_median": (full_groups.get(g) or {}).get("ratio_median")}
        for g in ("able-bodied", "amputee")}
    block["hypotheses"] = (
        "H1 supported only if the EMG-only ratio median EXCEEDS the full-sensor "
        "median; otherwise 'sparsity suits spike coding' is reported unsupported "
        "(VALIDATION.md V7, declared before this stage ran)")
    return block


def factor_capacity(results, arch_block, metric):
    """V8: the accuracy-energy FRONTIER for both architectures over the same six
    multipliers of their own nominal design, plus each one's x1.0.

    This is what removes the need for the matched-pair machinery: with a curve
    on both sides you compare frontiers directly instead of hunting for a CNN
    that happens to land inside a 0.02 gate around a single SNN point.

    x1.0 for the SNN and x0.06-x0.5 for the CNN already exist (stage 2) and are
    read from the architecture block rather than re-run.
    """
    root = Path(results) / "capacity"
    if not root.is_dir():
        return None
    snn, cnn = {}, {}
    swept = 0

    def arm_stats(d, pick_acc, pick_pj):
        p_, e_ = load_protocol(d), load_energy(d)
        acc, en = {}, {}
        for sub, seeds in p_[HEADLINE].items():
            a = _seed_mean(seeds, pick_acc)
            if a is not None:
                acc[sub] = a
            pj = _mean([pick_pj(v) for v in e_.get(sub, {}).values()])
            if pj is not None:
                en[sub] = pj
        if not acc:
            return None
        return {"accuracy": _group_stats(acc), "energy_pj": _group_stats(en),
                "n_subjects": len(acc), "per_subject_accuracy": acc}

    if root.is_dir():
        for d in sorted(root.glob("snn_w*")):
            m = re.fullmatch(r"snn_w([0-9.]+)", d.name)
            if not (m and d.is_dir()):
                continue
            st_ = arm_stats(d,
                            lambda q: _score(q.get("protocols", {}).get("calibrated"), "snn", metric),
                            lambda v: v.get("snn_pj"))
            if st_:
                snn[m.group(1)] = st_
                swept += 1
        d = root / "cnn_w1.0"
        if d.is_dir():
            # 09 writes the width key as "%g", so 1.0 -> "1"; only one width was
            # trained in this arm, so take whichever single entry is present.
            def _only_cnn(entry, field):
                node = (entry or {}).get("cnn") or {}
                vals = [v.get(field) for v in node.values() if v]
                return vals[0] if len(vals) == 1 else None
            st_ = arm_stats(
                d,
                lambda q: _only_cnn(q.get("protocols", {}).get("calibrated"), metric),
                lambda v: (list((v.get("cnn_pj") or {}).values()) or [None])[0])
            if st_:
                cnn["1.0"] = st_
                swept += 1

    if arch_block:
        subs = arch_block["subjects"]
        snn["1.0"] = {"accuracy": _group_stats({k: v["snn_score"] for k, v in subs.items()}),
                      "energy_pj": _group_stats({k: v["snn_energy_pj"] for k, v in subs.items()}),
                      "n_subjects": len(subs), "source": "stage 2 (campaign)"}
        for w in sorted({r["width"] for v in subs.values() for r in v["rows"]}, key=float):
            acc = {k: r["score"] for k, v in subs.items()
                   for r in v["rows"] if r["width"] == w and r["score"] is not None}
            en = {k: r["energy_pj"] for k, v in subs.items()
                  for r in v["rows"] if r["width"] == w and r["energy_pj"] is not None}
            if acc:
                cnn[w] = {"accuracy": _group_stats(acc), "energy_pj": _group_stats(en),
                          "n_subjects": len(acc), "source": "stage 2 (campaign)"}

    if not swept or not snn or not cnn:
        # a lone x1.0 SNN point plus stage 2's CNN widths is just V2 restated;
        # the frontier claim requires arms this stage actually produced
        return None
    return {"metric": metric, "protocol": "calibrated_inputs_only",
            "snn_frontier": snn, "cnn_frontier": cnn,
            "note": "both architectures swept over the same fractional multipliers of "
                    "their own nominal design; energy ESTIMATED, never hardware-measured"}


def factor_sensors(proto, mod, metric):
    """V4: each sensor arm's CNN vs the full-sensor stage-2 CNN (seed-averaged),
    per width, per subject; grouped, amputees apart."""
    if not mod:
        return None
    out = {"variants": {}}
    for variant in ("io", "both"):
        full = proto.get(variant, {})
        arms = sorted({a for arms in mod.values() for a in arms})
        table = {}
        for arm in arms:
            widths = sorted({w for s in mod for w in
                             (((mod[s].get(arm, {}).get(variant) or {}).get("protocols", {})
                               .get("calibrated") or {}).get("cnn") or {})}, key=float)
            for w in widths:
                delta, arm_abs, full_abs = {}, {}, {}
                for s in mod:
                    p = mod[s].get(arm, {}).get(variant)
                    if not p:
                        continue
                    a = _score(p.get("protocols", {}).get("calibrated"), "cnn_x" + w, metric)
                    f = _seed_mean(full.get(s, {}), lambda q: _score(
                        q.get("protocols", {}).get("calibrated"), "cnn_x" + w, metric))
                    arm_abs[s] = a
                    if a is not None and f is not None:
                        full_abs[s] = f
                        delta[s] = a - f
                table.setdefault(arm, {})[w] = {"arm": _group_stats(arm_abs),
                                                "full": _group_stats(full_abs),
                                                "delta": _group_stats(delta),
                                                "per_subject_delta": delta}
        out["variants"][variant] = table
    return out


def factor_encoding(c1, metric):
    """V5: the three C1 arms cross-session -- accuracy (inputs-only headline,
    calibrated-both alongside) and estimated energy, each vs the multi-rate arm."""
    if not c1:
        return None
    arms = sorted({a for arms in c1.values() for a in arms})
    per = {}      # arm -> subject -> {"io", "both", "energy_pj"}
    for s, by_arm in c1.items():
        for arm, seeds in by_arm.items():
            per.setdefault(arm, {})[s] = {
                "io": _mean([(p.get("io") or {}).get(metric) for p in seeds.values()]),
                "both": _mean([(p.get("both") or {}).get(metric) for p in seeds.values()]),
                "energy_pj": _mean([p.get("energy_pj") for p in seeds.values()]),
                "n_seeds": len(seeds)}
    table = {}
    for arm in arms:
        row = {k: _group_stats({s: v[k] for s, v in per[arm].items()})
               for k in ("io", "both", "energy_pj")}
        if arm != MULTIRATE_ARM and MULTIRATE_ARM in per:
            for k in ("io", "both", "energy_pj"):
                d = {s: per[arm][s][k] - per[MULTIRATE_ARM][s][k]
                     for s in per[arm] if s in per[MULTIRATE_ARM]
                     and per[arm][s][k] is not None and per[MULTIRATE_ARM][s][k] is not None}
                row["delta_vs_multirate_" + k] = _group_stats(d)
        row["n_seeds"] = {s: v["n_seeds"] for s, v in per[arm].items()}
        table[arm] = row
    return {"reference_arm": MULTIRATE_ARM, "arms": table,
            "energy_note": "SynOps x E_AC + neuron updates x E_update, 45 nm constants "
                           "(configs/energy.yaml); estimated, never measured"}


def factor_training_data(proto, pre, metric):
    """V6: leave-one-subject-out SNN scored zero-shot on the held-out person vs
    that person's own per-subject SNN (stage 2, seed-averaged)."""
    if not pre:
        return None
    out = {"variants": {}}
    for variant in ("io", "both"):
        loso, own, delta = {}, {}, {}
        for s, v in pre.items():
            p = v.get(variant)
            if not p:
                continue
            l = (p.get("calibrated") or {}).get(metric)
            o = _seed_mean(proto.get(variant, {}).get(s, {}), lambda q: _score(
                q.get("protocols", {}).get("calibrated"), "snn", metric))
            loso[s] = l
            if l is not None and o is not None:
                own[s] = o
                delta[s] = l - o
        if loso:
            out["variants"][variant] = {"loso": _group_stats(loso), "own": _group_stats(own),
                                        "delta": _group_stats(delta),
                                        "per_subject": {s: {"loso": loso.get(s), "own": own.get(s),
                                                            "delta": delta.get(s)} for s in loso}}
    return out if out["variants"] else None


# ---------------------------------------------------------------- printing
def _hdr(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _gline(label, stats, energy=False):
    cells = []
    for g in ("able-bodied", "amputee"):
        st_ = (stats or {}).get(g)
        if not st_:
            cells.append(f"{'--':>22}")
        elif energy:
            cells.append(f"{_fmt_e(st_['mean']):>7} nJ  n={st_['n']:<2}      ")
        else:
            cells.append(f"{_fmt(st_['mean'], st_['sd'], st_['n'])} n={st_['n']:<2}")
    print(f"{label:<28} {cells[0]}   {cells[1]}")


def print_protocol(f, metric):
    _hdr("FACTOR 1  evaluation protocol & calibration  (V1)      metric: " + metric)
    for variant, block in f["variants"].items():
        tag = "calibrated INPUTS-ONLY (glove-less) -- THE HEADLINE" if variant == HEADLINE \
            else "calibrated both -- continuity"
        print(f"\n--- {tag}   subjects {block['subjects']}   seeds/subject "
              f"{sorted(set(block['seeds_per_subject'].values()))}")
        if block["mismatches"]:
            print("!! PROTOCOL MISMATCH -- rows withheld: " + "; ".join(block["mismatches"]))
            continue
        print(f"{'':28} {'able-bodied':>22}   {'amputee':>22}")
        for model, row in block["rows"].items():
            _gline(f"{model}  within-session*", row["within_session_val"])
            _gline(f"{'':10}strict", row["strict"])
            _gline(f"{'':10}calibrated", row["calibrated"])
    print("\n  * " + f["within_session_note"])


def print_architecture(f, title=None):
    _hdr(title or (f"FACTOR 2  architecture: spiking vs conventional  (V2 V3)   "
                   f"gate |d| <= {f['gate']}, {f['protocol']}"))
    for s, e in sorted(f["subjects"].items()):
        v = e["verdict"]
        tag = "amputee" if s in AMPUTEE_SUBJECTS else "able-bodied"
        print(f"\n  subject {s:<2} ({tag})  SNN {e['snn_score']:.4f}  {_fmt_e(e['snn_energy_pj'])} nJ"
              f"   seeds scored {e['n_seeds_scored']}, energy {e['n_seeds_energy']}"
              f"   ceiling gap {e['ceiling_gap']:+.4f}" if e["ceiling_gap"] is not None else
              f"\n  subject {s:<2} ({tag})  SNN {e['snn_score']}")
        for r in e["rows"]:
            mark = "IN" if abs(r["gap"]) <= f["gate"] else ""
            ratio = f"{r['ratio']:5.2f}x" if r["ratio"] is not None else "   -- "
            print(f"      CNN x{r['width']:<6} {r['score']:.4f} {r['gap']:+.4f} "
                  f"{_fmt_e(r['energy_pj'])} nJ {ratio}  {mark}")
        if v["matched"]:
            print(f"      -> MATCHED at x{v['width']} (gap {v['gap']:+.4f}): "
                  f"CNN/SNN energy {v['ratio']:.2f}x")
        else:
            b = v["bracket"]
            lo = f"x{b['below']['width']} ({b['below']['score']:.3f}, {b['below']['ratio']:.2f}x)" \
                if b["below"] and b["below"]["ratio"] is not None else "none"
            hi = f"x{b['above']['width']} ({b['above']['score']:.3f}, {b['above']['ratio']:.2f}x)" \
                if b["above"] and b["above"]["ratio"] is not None else "none"
            print(f"      -> NO CNN inside the gate: BRACKET below {lo} / above {hi}; no ratio quoted")
    print()
    for g, gs in f["groups"].items():
        rm = f"{gs['ratio_median']:.2f}x" if gs["ratio_median"] is not None else "--"
        rng = (f"[{gs['ratio_min']:.2f}, {gs['ratio_max']:.2f}]"
               if gs["ratio_min"] is not None else "")
        cg = gs["ceiling_gap"]
        print(f"  {g:<12} n={len(gs['subjects'])}: matched {gs['n_matched']}, bracketed "
              f"{gs['n_bracketed']}; ratio median {rm} {rng}; ceiling gap "
              f"{_fmt(cg['mean'], cg['sd'], cg['n']) if cg else '--'}; SNN reaches best CNN "
              f"in {gs['n_snn_reaches_cnn']}/{len(gs['subjects'])} subjects")


def print_capacity(f):
    _hdr(f"FACTOR 7  capacity frontier, both architectures  (V8)   {f['protocol']}")
    for name, front in (("SNN", f["snn_frontier"]), ("CNN", f["cnn_frontier"])):
        print()
        print(f"  --- {name} frontier (able-bodied)")
        print(f"      {'width':>8} {'energy nJ':>10} {'median R2':>22}  n  source")
        for w in sorted(front, key=float):
            row = front[w]
            a = (row["accuracy"] or {}).get("able-bodied")
            e = (row["energy_pj"] or {}).get("able-bodied")
            acc = _fmt(a["mean"], a["sd"], a["n"]) if a else "--"
            print(f"      x{w:<7} {_fmt_e(e['mean'] if e else None):>10} {acc:>22}  "
                  f"{row['n_subjects']:<2} {row.get('source', 'stage capacity')}")
    print()
    print("  " + f["note"])


def print_sensors(f):
    _hdr("FACTOR 3  sensor set  (V4)    CNN, arm minus full-sensor CNN, same width")
    for variant, table in f["variants"].items():
        tag = "INPUTS-ONLY -- headline" if variant == HEADLINE else "both -- continuity"
        print(f"\n--- {tag}")
        print(f"{'':28} {'able-bodied':>22}   {'amputee':>22}")
        for arm, by_w in table.items():
            for w, cell in by_w.items():
                _gline(f"{arm} x{w}  delta", cell["delta"])
                _gline(f"{'':12}arm abs", cell["arm"])


def print_encoding(f):
    _hdr(f"FACTOR 4  temporal encoding / clock  (V5)    vs {f['reference_arm']} (multi-rate)")
    print(f"{'':28} {'able-bodied':>22}   {'amputee':>22}")
    for arm, row in f["arms"].items():
        _gline(f"{arm}  io", row["io"])
        _gline(f"{'':10}both", row["both"])
        _gline(f"{'':10}energy", row["energy_pj"], energy=True)
        if "delta_vs_multirate_io" in row:
            _gline(f"{'':10}d io vs multirate", row["delta_vs_multirate_io"])
            _gline(f"{'':10}d energy", row["delta_vs_multirate_energy_pj"], energy=True)
    print("\n  " + f["energy_note"])


def print_architecture_emg(f):
    # ONE header. print_architecture must not stamp its own "FACTOR 2 ...
    # spiking vs conventional" over this block: V7's numbers are EMG-only and
    # were being read as the full-sensor V2 result in the first real run.
    print_architecture(f, title=(
        f"FACTOR 6  architecture x sensor set: EMG-only  (V7)   gate |d| <= "
        f"{f['gate']}, {f['protocol']}   pre-registered hypotheses H1/H2/H3"))
    print("\n  --- H3: EMG-only SNN minus that subject's FULL-sensor SNN")
    print(f"{'':28} {'able-bodied':>22}   {'amputee':>22}")
    b = f["snn_emg_vs_full"]
    _gline("EMG-only SNN", b["emg_only"])
    _gline("full-sensor SNN", b["full_sensor"])
    _gline("delta (EMG-only - full)", b["delta"])
    print("\n  --- H1: does a sparse input grow the SNN's energy advantage?")
    for g, cmp_ in f["h1_ratio_comparison"].items():
        emg, full = cmp_["emg_only_ratio_median"], cmp_["full_sensor_ratio_median"]
        if emg is None and full is None:
            continue
        fmt = lambda x: "--" if x is None else f"{x:.2f}x"
        verdict = ("H1 SUPPORTED" if (emg is not None and full is not None and emg > full)
                   else "H1 NOT supported" if (emg is not None and full is not None)
                   else "incomplete")
        print(f"    {g:<14} EMG-only {fmt(emg):>8}   full-sensor {fmt(full):>8}   -> {verdict}")
    print("\n  " + f["hypotheses"])


def print_training_data(f):
    _hdr("FACTOR 5  training data: cross-subject  (V6)   LOSO zero-shot SNN minus own SNN")
    for variant, block in f["variants"].items():
        tag = "INPUTS-ONLY -- headline" if variant == HEADLINE else "both -- continuity"
        print(f"\n--- {tag}")
        print(f"{'':28} {'able-bodied':>22}   {'amputee':>22}")
        _gline("LOSO (other subjects)", block["loso"])
        _gline("own per-subject SNN", block["own"])
        _gline("delta", block["delta"])


# -------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "uni")
    ap.add_argument("--metric", choices=["median_per_dof", "mean_active"],
                    default="median_per_dof",
                    help="pre-registered: median_per_dof (VALIDATION.md section 2)")
    ap.add_argument("--energy-config", type=Path, default=ROOT / "configs" / "energy.yaml")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    results = Path(args.results)
    metric = args.metric

    e_cfg = yaml.safe_load(args.energy_config.read_text(encoding="utf-8"))
    cmos = e_cfg.get("cmos_45nm") or {}
    e_ac, e_upd = float(cmos.get("e_ac_pj", 0.9)), float(cmos.get("e_neuron_update_pj", 0.9))

    proto = load_protocol(results)
    within = load_within_session(results)
    energy = load_energy(results)
    mod = load_modality(results)
    c1 = load_c1(results, e_ac, e_upd)
    pre = load_pretrain(results)
    # V7 lives in its own subtree mirroring the baseline+energy layout, so the
    # same loaders and the same matched-pair code apply unchanged. The globs
    # above are non-recursive, so nothing here leaks into V1-V6.
    emg_root = results / "emg_only"
    proto_emg = load_protocol(emg_root) if emg_root.is_dir() else {"io": {}, "both": {}}
    energy_emg = load_energy(emg_root) if emg_root.is_dir() else {}
    if not any(proto.values()) and not mod and not c1 and not pre and not any(proto_emg.values()):
        log.error("nothing under %s -- has run_uni.sh run?", results)
        return 1

    # The mismatch guard historically covered only the main tree, so the V7 and
    # V8 subtrees could in principle have been scored under a different split
    # and averaged against stage 2 undetected. Check every subtree that feeds a
    # cross-arm comparison.
    subtree_mismatches = []
    for label, tree in [("emg_only", proto_emg)] + [
            (d.name, load_protocol(d))
            for d in sorted((results / "capacity").glob("*")) if d.is_dir()]:
        for variant, per_subject in tree.items():
            if per_subject:
                subtree_mismatches += [f"{label}/{variant}: {m}"
                                       for m in protocol_mismatches(per_subject)]

    architecture = factor_architecture(proto, energy, metric)
    factors = {
        "protocol": factor_protocol(proto, within, metric) if any(proto.values()) else None,
        "architecture": architecture,
        "sensors": factor_sensors(proto, mod, metric),
        "encoding": factor_encoding(c1, metric),
        "training_data": factor_training_data(proto, pre, metric),
        "architecture_emg": factor_architecture_emg(proto_emg, energy_emg, proto,
                                                    architecture, metric),
        "capacity": factor_capacity(results, architecture, metric),
    }

    print("=" * 78)
    print("RQ: " + RQ)
    print("=" * 78)
    printers = {"protocol": print_protocol, "architecture": print_architecture,
                "sensors": print_sensors, "encoding": print_encoding,
                "training_data": print_training_data,
                "architecture_emg": print_architecture_emg,
                "capacity": print_capacity}
    for key, name, claims in FACTORS:
        f = factors.get(key)
        if f is None:
            _hdr(f"FACTOR {[k for k, _, _ in FACTORS].index(key) + 1}  {name}  ({claims})")
            print("  not run")
            continue
        if key == "protocol":
            printers[key](f, metric)
        else:
            printers[key](f)

    mismatches = [m for f in ([factors["protocol"]] if factors["protocol"] else [])
                  for v in f["variants"].values() for m in v["mismatches"]]
    mismatches += subtree_mismatches
    print("\n" + "-" * 78)
    print("  Seeds averaged within subject first; SD is across SUBJECTS, descriptive.")
    print("  Amputees never pooled with able-bodied. Every energy figure is ESTIMATED")
    print("  from published per-operation constants, never hardware-measured.")
    if mismatches:
        print("  !! protocol mismatches present -- affected rows withheld, exit status 1")
    if NON_FINITE_DROPPED["count"]:
        print(f"  !! {NON_FINITE_DROPPED['count']} non-finite value(s) dropped from the")
        print("     aggregation -- a result file upstream is corrupt (NaN/-inf). Find and")
        print("     regenerate it before trusting this table; exit status 1.")
    print("=" * 78)

    payload = {"research_question": RQ, "metric": metric, "headline_variant": HEADLINE,
               "rules": {"gate": GATE, "seeds_averaged_within_subject_first": True,
                         "amputees_pooled": False, "energy": "estimated, not hardware-measured"},
               "factors": {k: v for k, v in factors.items() if v is not None},
               "not_run": [k for k, v in factors.items() if v is None],
               "mismatches": mismatches,
               "non_finite_dropped": NON_FINITE_DROPPED["count"]}
    out = args.out or (results / "summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", out)
    return 1 if (mismatches or NON_FINITE_DROPPED["count"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
