#!/usr/bin/env python
"""Aggregate the validation campaign across subjects, seeds and protocols.

    python scripts/10_aggregate_subjects.py --results results/uni

Reads the per-(subject, seed, variant) files stage 2b writes:

    protocol_s<subject>.seed<seed>.<variant>.json     variant in {io, both}

and reduces them in the pre-registered order (VALIDATION.md section 2): median
per-DOF R2 is the metric; seeds are averaged within a subject first, then
subjects are summarised as mean +/- SD across people; the "io"
(calibrated-inputs-only) variant is the HEADLINE and "both" is continuity.
Legacy single-file names (protocol_s<subject>.json) are still accepted so a
partial old-style run can be read.

Three refusals, deliberate:
  * numbers from different split protocols are never averaged -- mismatches are
    listed and the affected rows withheld;
  * amputees (DB8 subjects 11, 12) are never pooled with able-bodied subjects;
  * n is printed on every row, because a mean over whichever three subjects
    happened to finish is not a cohort result.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("aggregate")

AMPUTEE_SUBJECTS = {11, 12}          # DB8: 1-10 able-bodied, 11-12 transradial
PATTERNS = (re.compile(r"protocol_s(\d+)\.seed(\d+)\.(io|both)\.json$"),
            re.compile(r"protocol_s(\d+)\.json$"))


def _mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    if len(values) == 1:
        return values[0], None, 1
    return st.mean(values), st.stdev(values), len(values)


def _fmt(mean, sd, n):
    if mean is None:
        return "      --      "
    if sd is None:
        return f"{mean:>7.4f}  (n=1)"
    return f"{mean:>7.4f} +/-{sd:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "uni")
    ap.add_argument("--metric", choices=["median_per_dof", "mean_active"],
                    default="median_per_dof",
                    help="pre-registered: median_per_dof (VALIDATION.md section 2)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    # data[variant][subject][seed] = payload
    data: dict = {"io": {}, "both": {}}
    for f in sorted(args.results.glob("protocol_s*.json")):
        m = PATTERNS[0].search(f.name)
        if m:
            subject, seed, variant = int(m.group(1)), int(m.group(2)), m.group(3)
        elif PATTERNS[1].search(f.name):
            subject, seed, variant = int(PATTERNS[1].search(f.name).group(1)), 0, "both"
        else:
            continue
        data[variant].setdefault(subject, {})[seed] = json.loads(f.read_text(encoding="utf-8"))
    if not any(data.values()):
        log.error("no protocol_s* files under %s -- has stage 2b run?", args.results)
        return 1

    payload = {"metric": args.metric, "variants": {}}
    for variant in ("io", "both"):
        per_subject = data[variant]
        if not per_subject:
            continue
        # protocol comparability across everything in this variant
        seen = {}
        for s, seeds in per_subject.items():
            for sd, d in seeds.items():
                for label, entry in d.get("protocols", {}).items():
                    sp = entry.get("split_protocol") or {}
                    key = (label, tuple(sp.get("test_acquisitions") or ()),
                           tuple(sp.get("val_repetitions") or ()),
                           tuple(sp.get("calibration_repetitions") or ()),
                           sp.get("calibrate_targets"))
                    seen.setdefault(label, set()).add(key)
        mismatches = [f"{label}: {len(keys)} distinct protocols"
                      for label, keys in seen.items() if len(keys) > 1]

        subjects = sorted(per_subject)
        groups = {"able-bodied": [s for s in subjects if s not in AMPUTEE_SUBJECTS],
                  "amputee": [s for s in subjects if s in AMPUTEE_SUBJECTS]}

        models = set()
        for s, seeds in per_subject.items():
            for d in seeds.values():
                for entry in d.get("protocols", {}).values():
                    models.update("cnn_x" + w for w in (entry.get("cnn") or {}))
                    if entry.get("snn"):
                        models.add("snn")

        def value(d, label, model):
            entry = d.get("protocols", {}).get(label) or {}
            node = entry.get("snn") if model == "snn" else \
                (entry.get("cnn") or {}).get(model.replace("cnn_x", ""))
            return node.get(args.metric) if node else None

        def subject_mean(subject, label, model):
            vals = [value(d, label, model) for d in per_subject[subject].values()]
            vals = [v for v in vals if v is not None]
            return st.mean(vals) if vals else None

        title = ("calibrated INPUTS-ONLY (glove-less) -- THE HEADLINE"
                 if variant == "io" else "calibrated both -- continuity")
        print("\n" + "=" * 78)
        print(f"{title}   metric: {args.metric}")
        print("=" * 78)
        if mismatches:
            print("!! PROTOCOL MISMATCH -- rows withheld: " + "; ".join(mismatches))
        vpayload = {"mismatches": mismatches, "groups": {}}
        for gname, members in groups.items():
            if not members:
                continue
            n_seeds = {s: len(per_subject[s]) for s in members}
            print(f"\n--- {gname}  (n={len(members)} subjects: {members}; "
                  f"seeds/subject: {sorted(set(n_seeds.values()))})")
            print(f"{'model':>12} {'strict':>15} {'calibrated':>15}")
            rows = {}
            for model in sorted(models):
                cells = []
                for label in ("strict", "calibrated"):
                    mean, sd, n = _mean_sd([subject_mean(s, label, model) for s in members])
                    cells.append("   withheld   " if mismatches else _fmt(mean, sd, n))
                    rows.setdefault(model, {})[label] = {"mean": mean, "sd": sd, "n": n}
                print(f"{model:>12} {cells[0]:>15} {cells[1]:>15}")
            vpayload["groups"][gname] = {"subjects": members, "rows": rows}
        payload["variants"][variant] = vpayload

    print("\n" + "-" * 78)
    print("  Seeds averaged within subject first; SD is across SUBJECTS, descriptive.")
    print("  Amputees never pooled with able-bodied. Energy figures elsewhere are")
    print("  ESTIMATED from published constants, never hardware-measured.")
    print("=" * 78)

    out = args.out or (args.results / "summary.json")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("wrote %s", out)
    return 1 if any(v["mismatches"] for v in payload["variants"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
