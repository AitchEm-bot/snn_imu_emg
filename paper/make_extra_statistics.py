"""Exploratory comparisons quoted in the paper that extra_runs/report.py does not make.

    python paper/make_extra_statistics.py
    python paper/make_extra_statistics.py --csv out.csv

The planned tests of the second round are in results/uni/extra/report/tests.csv.
Everything here was added when the paper was written, so none of it was planned.
Same methods as make_statistics.py. Trains and scores nothing.
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from statistics import mean, stdev

from extra_scores import ABLE, CNN_WIDTHS, RIDGE, SNN_WIDTHS, cheapest_match, first_seed, named, score
from make_statistics import T95, benjamini_hochberg, wilcoxon


def best_width(net, data, kind="calibrated", epochs=60):
    """Score of each able-bodied participant at the width that is best for the other nine (as in report.py)."""
    table = {w: score(net, data, w, kind, epochs) for w in (CNN_WIDTHS if net == "cnn" else SNN_WIDTHS[:-1])}
    return {p: table[max(table, key=lambda w: mean(table[w][q] for q in ABLE if q != p))][p] for p in ABLE}


def compare(a, b, people=ABLE):
    d = [a[p] - b[p] for p in people]
    half = T95[len(d)] * stdev(d) / len(d) ** 0.5
    return dict(mean=mean(d), low=mean(d) - half, high=mean(d) + half, p=wilcoxon(d), positive=sum(x > 0 for x in d), n=len(d))


def comparisons():
    """(family, corrected, [(label, a, b)])"""
    ridge = {k: {p: RIDGE["emg"][k][str(p)] for p in ABLE} for k in ("calibrated", "strict")}
    gyro = named("r5_60_gyro", "0.5")
    long = {"cnn": CNN_WIDTHS, "snn": SNN_WIDTHS[:-1]}   # the nominal SNN was not trained for 150 epochs

    def gain(net, data):
        return [(f"{net.upper()} x{w}", score(net, data, w, epochs=150), score(net, data, w, "strict", 150)) for w in long[net]]

    def sensors(kind):
        return [(f"{net.upper()} x{w}", score(net, "emg", w, kind, 150), score(net, "all", w, kind, 150)) for net in long for w in long[net]]

    return [
        ("Calibrated minus strict, SNN, all sensors", True,
         [(f"SNN x{w}", score("snn", "all", w), score("snn", "all", w, "strict")) for w in SNN_WIDTHS]),
        ("Calibrated minus strict, 150 epochs, CNN, all sensors", True, gain("cnn", "all")),
        ("Calibrated minus strict, 150 epochs, SNN, all sensors", True, gain("snn", "all")),
        ("Calibrated minus strict, 150 epochs, sEMG only", True, gain("cnn", "emg") + gain("snn", "emg")),
        ("sEMG only minus all sensors, 150 epochs, calibrated", True, sensors("calibrated")),
        ("sEMG only minus all sensors, 150 epochs, strict", True, sensors("strict")),
        ("Nominal SNN (not in the report's families)", False, [
            ("calibrated minus strict, sEMG only", score("snn", "emg", "1.0"), score("snn", "emg", "1.0", "strict")),
            ("sEMG only minus all sensors, calibrated", score("snn", "emg", "1.0"), score("snn", "all", "1.0")),
            ("sEMG only minus all sensors, strict", score("snn", "emg", "1.0", "strict"), score("snn", "all", "1.0", "strict")),
            ("CNN x1.0 minus SNN x1.0, all sensors", score("cnn", "all", "1.0"), score("snn", "all", "1.0")),
            ("CNN x1.0 minus SNN x1.0, sEMG only", score("cnn", "emg", "1.0"), score("snn", "emg", "1.0"))]),
        ("Size of the SNN, calibrated", False, [
            ("x0.25 minus x1.0, all sensors", score("snn", "all", "0.25"), score("snn", "all", "1.0")),
            ("x0.25 minus x1.0, sEMG only", score("snn", "emg", "0.25"), score("snn", "emg", "1.0"))]),
        ("Different sensors, calibrated", False, [
            ("best sEMG-only CNN minus best all-sensor SNN, 60 epochs", best_width("cnn", "emg"), best_width("snn", "all")),
            ("best sEMG-only CNN minus best all-sensor SNN, 150 epochs", best_width("cnn", "emg", epochs=150), best_width("snn", "all", epochs=150)),
            ("sEMG + gyroscope CNN x0.5 minus best all-sensor SNN", gyro, best_width("snn", "all")),
            ("sEMG-only CNN x0.5 without calibration minus calibrated all-sensor CNN x1.0", score("cnn", "emg", "0.5", "strict"), score("cnn", "all", "1.0"))]),
        ("Networks minus ridge regression, sEMG only", False,
         [(f"{n.upper()} x{w}, {k}", score(n, "emg", w, k), ridge[k]) for k in ("calibrated", "strict") for n, w in
          (("snn", "0.06"), ("snn", "0.25"), ("cnn", "0.03"), ("cnn", "0.06"), ("cnn", "0.25"))]),
        ("32,000 training windows, sEMG only, calibrated", False,
         [("CNN x0.5 minus SNN x0.25", named("cnn_32k_emg", "0.5"), named("snn_32k_emg_w0.25", "0.25"))]),
    ]


def run():
    rows = []
    for family, corrected, tests in comparisons():
        for cohort, people in (("all", ABLE), ("without S1", ABLE[1:])):
            block = [dict(family=family, comparison=label, cohort=cohort, **compare(a, b, people), q=None) for label, a, b in tests]
            if corrected:
                for r, q in zip(block, benjamini_hochberg([r["p"] for r in block])):
                    r["q"] = q
            rows += block
    return rows


def subsets():
    """Range of a mean difference over all 210 groups of four able-bodied participants."""
    cases = {"CNN minus SNN, best widths, sEMG only": (best_width("cnn", "emg"), best_width("snn", "emg")),
             "CNN minus SNN, best widths, all sensors": (best_width("cnn", "all"), best_width("snn", "all")),
             "sEMG only minus all sensors, CNN x0.06": (score("cnn", "emg", "0.06"), score("cnn", "all", "0.06")),
             "sEMG only minus all sensors, CNN x0.5": (score("cnn", "emg", "0.5"), score("cnn", "all", "0.5")),
             "sEMG + gyroscope minus sEMG only, CNN x0.5": (named("r5_60_gyro", "0.5"), score("cnn", "emg", "0.5")),
             "Other people's data minus own, CNN x0.5": (first_seed("cnn_transfer_emg", "0.5"), first_seed("r1_emg", "0.5"))}
    out = []
    for label, (a, b) in cases.items():
        d = {p: a[p] - b[p] for p in ABLE}
        means = [mean(d[p] for p in group) for group in combinations(ABLE, 4)]
        out.append((label, mean(d.values()), min(means), max(means), sum(m < 0 for m in means), len(means)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    a = ap.parse_args()
    rows = run()
    for family in dict.fromkeys(r["family"] for r in rows):
        print(f"\n{family}")
        for r in (r for r in rows if r["family"] == family):
            print(f"  {r['comparison']:<78}{r['cohort']:<11}{r['mean']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]  p={r['p']:.4f}"
                  + (f"  q={r['q']:.4f}" if r["q"] is not None else "") + f"  {r['positive']} of {r['n']}")
    print("\nAll-sensor SNN against the cheapest sEMG-only CNN at most 0.02 less accurate (CNN energy / SNN energy)")
    for epochs, widths in ((60, SNN_WIDTHS), (150, SNN_WIDTHS[:-1])):
        for w in widths:
            c, acc, full, simple = cheapest_match(("all", w), "emg", epochs)
            print(f"  {epochs:>3} epochs, SNN x{w:<6}CNN x{c} ({acc:.3f})  full {full:.2f}  simplified {simple:.2f}")
    print("\nFour-person subsets: mean over ten, smallest, largest, number below zero")
    for label, m, low, high, below, n in subsets():
        print(f"  {label:<46}{m:+.3f}  {low:+.3f}  {high:+.3f}  {below} of {n}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
