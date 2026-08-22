#!/usr/bin/env python
"""Aggregate the university run across subjects.

    python scripts/10_aggregate_subjects.py --results results/uni

Turns per-subject files into the table the paper needs: mean +/- SD across
people, for both test-time protocols, for both architectures.

Two things this refuses to do quietly.

It will not average across subjects that were run under DIFFERENT split
protocols -- numbers from a calibrated run and an uncalibrated one are not the
same measurement, and a mean over both is meaningless. Mismatches are listed and
the affected rows are withheld.

It reports n explicitly on every row. With 12 subjects an SD is descriptive, not
inferential, and a mean over 3 subjects that happen to have finished is not a
result about the cohort. Subjects 11 and 12 are transradial amputees and are
broken out separately, because pooling them with ten able-bodied subjects hides
the one comparison most likely to matter for a prosthesis.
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


def _mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    if len(values) == 1:
        return values[0], None, 1
    return st.mean(values), st.stdev(values), len(values)


def _fmt(mean, sd, n):
    if mean is None:
        return "     --      "
    if sd is None:
        return f"{mean:>7.4f}  (n=1)"
    return f"{mean:>7.4f} +/- {sd:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "uni")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    files = sorted(args.results.glob("protocol_s*.json"))
    if not files:
        log.error("no protocol_s*.json under %s -- has stage 2b run?", args.results)
        return 1

    per_subject, protocols_seen = {}, {}
    for f in files:
        m = re.search(r"protocol_s(\d+)\.json$", f.name)
        if not m:
            continue
        subject = int(m.group(1))
        payload = json.loads(f.read_text(encoding="utf-8"))
        per_subject[subject] = payload
        for label, entry in payload.get("protocols", {}).items():
            sp = entry.get("split_protocol") or {}
            key = (label, tuple(sp.get("test_acquisitions") or ()),
                   tuple(sp.get("val_repetitions") or ()),
                   tuple(sp.get("calibration_repetitions") or ()))
            protocols_seen.setdefault(key, []).append(subject)

    # Protocol comparability, before any averaging.
    mismatches = []
    for label in ("strict", "calibrated"):
        variants = {k: v for k, v in protocols_seen.items() if k[0] == label}
        if len(variants) > 1:
            mismatches.append(
                f"{label}: {len(variants)} different protocols across subjects -> "
                + "; ".join(f"{k[1:]} on subjects {sorted(v)}" for k, v in variants.items()))

    subjects = sorted(per_subject)
    groups = {"all": subjects,
              "able-bodied": [s for s in subjects if s not in AMPUTEE_SUBJECTS],
              "amputee": [s for s in subjects if s in AMPUTEE_SUBJECTS]}

    def collect(group, label, model, width=None):
        out = []
        for s in groups[group]:
            entry = (per_subject[s].get("protocols", {}).get(label) or {})
            node = entry.get("snn") if model == "snn" else (entry.get("cnn") or {}).get(width)
            out.append(node.get("mean_active") if node else None)
        return out

    widths = sorted({w for p in per_subject.values()
                     for lbl in p.get("protocols", {}).values()
                     for w in (lbl.get("cnn") or {})}, key=float)

    print("\n" + "=" * 78)
    print(f"CROSS-SUBJECT SUMMARY -- {len(subjects)} subject(s): {subjects}")
    print("=" * 78)
    if mismatches:
        print("\n!! PROTOCOL MISMATCH -- these are NOT comparable and are withheld:")
        for m in mismatches:
            print("   " + m)
        print()

    payload = {"subjects": subjects, "protocol_mismatches": mismatches, "groups": {}}
    for group, members in groups.items():
        if not members:
            continue
        print(f"\n--- {group}  (n={len(members)}: {members}) " + "-" * (36 - len(group)))
        print(f"{'model':>12} {'STRICT mean R2':>22} {'CALIBRATED mean R2':>24}")
        rows = {}
        for model, width in [("snn", None)] + [("cnn", w) for w in widths]:
            name = "SNN" if model == "snn" else f"CNN x{width}"
            cells = []
            for label in ("strict", "calibrated"):
                mean, sd, n = _mean_sd(collect(group, label, model, width))
                cells.append(_fmt(mean, sd, n))
                rows.setdefault(name, {})[label] = {"mean": mean, "sd": sd, "n": n}
            if mismatches:
                cells = ["  withheld  ", "   withheld   "]
            print(f"{name:>12} {cells[0]:>22} {cells[1]:>24}")
        payload["groups"][group] = {"subjects": members, "rows": rows}

    print("\n" + "-" * 78)
    print("  SD is descriptive across subjects, not a significance test.")
    print("  Amputees (11, 12) are broken out because pooling them with ten")
    print("  able-bodied subjects hides the comparison a prosthesis depends on.")
    print("  Energy figures are ESTIMATED from published per-operation constants,")
    print("  never measured on neuromorphic silicon.")
    print("=" * 78)

    out = args.out or (args.results / "summary.json")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("wrote %s", out)
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
