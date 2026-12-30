"""Recomputes the paper's paired tests and its group-level energy matching.

    python paper/make_statistics.py              # print everything
    python paper/make_statistics.py --csv out.csv

Reads the same two files as make_figures.py. Trains and scores nothing, and
needs only the Python standard library.

Not covered, because they need per-run files that are not in the repo: the
participant-level energy matching below nominal width, and the firing rates.

Tests are across the ten able-bodied participants, with and without S1 (the
pilot participant). Each row is a mean paired difference in median R2, its 95%
t interval, an exact two-sided Wilcoxon signed-rank p, and a Benjamini-Hochberg
q within its family. Rows in families marked "uncorrected" have no q.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
W6 = ["0.06", "0.1", "0.125", "0.15", "0.25", "0.5"]
W7 = W6 + ["1.0"]
AB = list(range(1, 11))
T95 = {10: 2.262157, 9: 2.306004}          # t(0.975) for n - 1 degrees of freedom
GATE = 0.02                                # largest accuracy gap that counts as matched
# Full pricing, as in make_figures.py: neuron updates at 9.2 pJ instead of
# 0.9 pJ, plus 18 output integrators at 4.6 pJ for each of 222 steps.
UPDATES = {"0.06": 7662, "0.1": 12770, "0.125": 15770, "0.15": 18760,
           "0.25": 31540, "0.5": 63070, "1.0": 126144}
READOUT_NJ = 18 * 222 * 4.6e-3


def wilcoxon(d):
    """Exact two-sided signed-rank p. Zero differences are dropped."""
    d = [round(x, 10) for x in d if abs(x) > 1e-12]
    n = len(d)
    rank = {i: r + 1 for r, i in enumerate(sorted(range(n), key=lambda i: abs(d[i])))}
    w = min(sum(r for i, r in rank.items() if d[i] > 0), sum(r for i, r in rank.items() if d[i] < 0))
    counts = {0: 1}
    for k in range(1, n + 1):
        new = dict(counts)
        for total, c in counts.items():
            new[total + k] = new.get(total + k, 0) + c
        counts = new
    return min(1.0, 2 * sum(c for total, c in counts.items() if total <= w) / 2 ** n)


def benjamini_hochberg(p):
    order, q, low = sorted(range(len(p)), key=lambda i: p[i]), [0.0] * len(p), 1.0
    for j in range(len(p) - 1, -1, -1):
        low = min(low, p[order[j]] * len(p) / (j + 1))
        q[order[j]] = low
    return q


def families():
    """(name, corrected, [(label, minuend, subtrahend)]); models are (name, protocol)."""
    ca, st = "ca", "st"
    seven = [(f"CNN x{w}", f"c{w}") for w in W6] + [("SNN x1.0", "s1.0")]
    return [
        ("Calibrated minus strict, all sensors", True, [(l, (m, ca), (m, st)) for l, m in seven]),
        ("Calibrated minus strict, sEMG only", True, [(l, ("E" + m, ca), ("E" + m, st)) for l, m in seven]),
        ("sEMG only minus all sensors, calibrated", True, [(l, ("E" + m, ca), (m, ca)) for l, m in seven]),
        ("sEMG only minus all sensors, strict", True, [(l, ("E" + m, st), (m, st)) for l, m in seven]),
        ("SNN x1.0 minus each CNN, all sensors, strict", True,
         [(f"vs CNN x{w}", ("s1.0", st), ("c1" if w == "1.0" else f"c{w}", st)) for w in W7]),
        ("SNN width minus SNN x1.0, all sensors, calibrated", True,
         [(f"SNN x{w}", (f"s{w}", ca), ("s1.0", ca)) for w in W6]),
        ("Single comparisons, calibrated", False, [
            ("SNN x0.25 - SNN x0.125", ("s0.25", ca), ("s0.125", ca)),
            ("SNN x0.25 - SNN x0.15", ("s0.25", ca), ("s0.15", ca)),
            ("CNN x1.0 - SNN x0.25", ("c1", ca), ("s0.25", ca)),
            ("sEMG CNN x0.5 - SNN x0.25", ("Ec0.5", ca), ("s0.25", ca)),
            ("sEMG CNN x0.25 - SNN x0.25", ("Ec0.25", ca), ("s0.25", ca)),
            ("CNN x1.0 - SNN x1.0", ("c1", ca), ("s1.0", ca)),
            ("sEMG CNN x0.5 - sEMG SNN x1.0", ("Ec0.5", ca), ("Es1.0", ca)),
            ("sEMG CNN x0.5 strict - CNN x1.0", ("Ec0.5", st), ("c1", ca)),
            ("SNN on others' data - own data", ("transfer", "loso"), ("transfer", "own"))]),
    ]


def run_tests(scores):
    get = lambda model, s: scores[f"{model[0]}|{model[1]}|{s}"]
    rows = []
    for name, corrected, tests in families():
        for cohort, people in (("all ten", AB), ("without S1", AB[1:])):
            block = []
            for label, a, b in tests:
                d = [get(a, s) - get(b, s) for s in people]
                half = T95[len(d)] * stdev(d) / len(d) ** 0.5
                block.append(dict(family=name, comparison=label, cohort=cohort, mean=mean(d), low=mean(d) - half,
                                  high=mean(d) + half, p=wilcoxon(d), q=None, positive=sum(x > 0 for x in d)))
            if corrected:
                for row, q in zip(block, benjamini_hochberg([r["p"] for r in block])):
                    row["q"] = q
            rows += block
    return rows


def match_energy(F, scores):
    """Match each full-sensor SNN width to a CNN width on group mean accuracy."""
    C, emg = F["capacity"], F["architecture_emg"]["subjects"]["1"]["rows"]
    group = lambda side, w: (C[side][w]["accuracy"]["able-bodied"]["mean"], C[side][w]["energy_pj"]["able-bodied"]["mean"] / 1000)
    pools = {"full-sensor CNN": {w: group("cnn_frontier", w) for w in W7},
             "sEMG-only CNN": {w: (mean(scores[f"Ec{w}|ca|{s}"] for s in AB),
                                   next(r["energy_pj"] for r in emg if r["width"] == w) / 1000) for w in W6}}
    rows = []
    for pool, cnn in pools.items():
        for w in W7:
            acc, simple = group("snn_frontier", w)
            full = simple + UPDATES[w] * 8.3e-3 + READOUT_NJ
            near = [(abs(a - acc), e, k) for k, (a, e) in cnn.items() if abs(a - acc) <= GATE]
            for rule, pick in (("closest", min(near, default=None)), ("cheapest", min(near, key=lambda z: z[1], default=None))):
                rows.append(dict(pool=pool, snn=w, rule=rule, cnn=pick and pick[2],
                                 full=pick and pick[1] / full, simple=pick and pick[1] / simple))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=HERE.parent / "results" / "uni" / "summary.json")
    ap.add_argument("--data", type=Path, default=HERE / "figure_data.json")
    ap.add_argument("--csv", type=Path, help="also write the tests to this CSV file")
    a = ap.parse_args()
    F = json.loads(a.summary.read_text(encoding="utf-8"))["factors"]
    scores = json.loads(a.data.read_text(encoding="utf-8"))["scores"]
    for s, r in F["training_data"]["variants"]["io"]["per_subject"].items():
        scores.update({f"transfer|{k}|{s}": r[k] for k in ("own", "loso")})

    rows, last = run_tests(scores), None
    for r in rows:
        if (r["family"], r["cohort"]) != last:
            last = (r["family"], r["cohort"])
            print(f"\n{r['family']} ({r['cohort']})" + ("" if r["q"] is not None else ", uncorrected"))
        q = "     --" if r["q"] is None else f"{r['q']:7.3f}"
        print(f"  {r['comparison']:<33}{r['mean']:+.3f}  [{r['low']:+.3f}, {r['high']:+.3f}]  p={r['p']:.3f}  q={q}")

    print("\nEstimated CNN energy divided by SNN energy, matched on group mean accuracy within 0.02")
    for m in match_energy(F, scores):
        found = f"CNN x{m['cnn']:<6} full {m['full']:6.1f}x   simplified {m['simple']:6.1f}x" if m["cnn"] else "no CNN within 0.02"
        print(f"  SNN x{m['snn']:<6} {m['pool']:<16} {m['rule']:<9} {found}")

    if a.csv:
        with a.csv.open("w", newline="", encoding="utf-8") as fh:
            out = csv.DictWriter(fh, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)


if __name__ == "__main__":
    main()
