#!/usr/bin/env python
"""Re-match C2 on a DECLARED accuracy metric, once, and report what falls out.

    python scripts/13_c2_rematch.py

Why this exists. RESULTS.md A.11 found that the accuracy-matched CNN -- and
therefore the headline energy ratio -- moves with the metric used to match:
mean under calibrated-both gives x0.06 and 1.22x; mean under calibrated-inputs-
only gives x0.12 and ~2.6x; the median gives no CNN inside the gate at all. The
mean is dominated by one or two degenerate joints whose LABEL offset moves
between sessions, so matching on it is matching on noise. The gate metric has
to be fixed before looking, then applied once.

DECLARED, before this script was run:
  * metric    = MEDIAN per-DOF R2. Robust to the degenerate joints; already the
                summary A.11 identified as honest; no threshold to tune.
  * protocol  = calibrated, INPUTS ONLY. It is the protocol a glove-less device
                can actually run. Calibrated-both is reported alongside for
                continuity, never as the headline.
  * gate      = |delta median| <= 0.02, the same tolerance energy.yaml uses.
  * no match inside the gate -> NO ratio is quoted. The two neighbouring widths
                and their ratios are reported as a bracket and labelled as such.

Nothing is retrained. SNN energy does not depend on target normalisation, so
the SynOps counted for RESULTS.md A.3 stand; CNN energy is architecture-only
(MACs) and is read from the same energy files.

Every energy figure is an ESTIMATE from published per-operation constants, not
a hardware measurement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E_MAC_PJ = 4.6                       # Horowitz 2014, 45 nm -- same as energy.yaml
GATE = 0.02


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", type=Path, default=ROOT / "results" / "probe")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "probe" / "c2_rematch.json")
    args = ap.parse_args()
    P = args.probe

    def load(name):
        return json.loads((P / name).read_text(encoding="utf-8"))["protocols"]

    both = load("protocol_comparison.json")
    both_small = load("protocol_comparison_small.json")
    inp = load("protocol_comparison_inputsonly.json")
    inp_small = load("protocol_comparison_small_inputsonly.json")

    # CNN energy: MACs are architecture-only.
    macs = {}
    for f in (P / "matched_pair" / "energy_latency.json", ROOT / "results" / "energy_latency.json"):
        if f.exists():
            for w, v in json.loads(f.read_text(encoding="utf-8")).get("cnn", {}).items():
                macs.setdefault(w, v["macs_per_prediction"])
    snn_energy_nj = json.loads((P / "matched_pair" / "energy_latency.json")
                               .read_text(encoding="utf-8"))["snn"]["energy_pj_per_prediction_45nm"] / 1000

    variants = {
        "calibrated_inputs_only": ({**inp["calibrated"]["cnn"], **inp_small["calibrated"]["cnn"]},
                                   inp["calibrated"]["snn"]),
        "calibrated_both": ({**both["calibrated"]["cnn"], **both_small["calibrated"]["cnn"]},
                            both["calibrated"]["snn"]),
    }

    out = {"declared": {"metric": "median_per_dof", "protocol": "calibrated_inputs_only",
                        "gate": GATE, "snn_energy_nj": snn_energy_nj,
                        "rule": "no match inside the gate -> no ratio; bracket only"},
           "variants": {}}

    print("=" * 78)
    print("C2 RE-MATCH on the DECLARED metric: median per-DOF R2, gate +/-0.02")
    print("=" * 78)
    for vname, (cnn, snn) in variants.items():
        headline = (vname == "calibrated_inputs_only")
        rows = []
        for w in sorted(cnn, key=float):
            if w not in macs:
                continue
            e = macs[w] * E_MAC_PJ / 1000
            for metric in ("median_per_dof", "mean_active"):
                pass
            rows.append({"width": w, "median": cnn[w]["median_per_dof"],
                         "mean": cnn[w]["mean_active"], "energy_nj": e,
                         "ratio": e / snn_energy_nj,
                         "gap_median": cnn[w]["median_per_dof"] - snn["median_per_dof"],
                         "gap_mean": cnn[w]["mean_active"] - snn["mean_active"]})
        inside = [r for r in rows if abs(r["gap_median"]) <= GATE]
        below = [r for r in rows if r["gap_median"] < -GATE]
        above = [r for r in rows if r["gap_median"] > GATE]
        nearest_below = max(below, key=lambda r: r["median"]) if below else None
        nearest_above = min(above, key=lambda r: r["median"]) if above else None

        tag = "HEADLINE" if headline else "for continuity"
        print(f"\n--- {vname}  ({tag}) --- SNN median {snn['median_per_dof']:.4f}, "
              f"mean {snn['mean_active']:.4f}, {snn_energy_nj:.0f} nJ")
        print(f"{'CNN':>9} {'median':>8} {'gap':>8} {'mean':>8} {'energy nJ':>10} {'ratio':>7}  gate")
        print("-" * 66)
        for r in rows:
            mark = "IN" if abs(r["gap_median"]) <= GATE else ""
            print(f"{'x'+r['width']:>9} {r['median']:>8.4f} {r['gap_median']:>+8.4f} "
                  f"{r['mean']:>8.4f} {r['energy_nj']:>10.0f} {r['ratio']:>6.2f}x  {mark}")
        if inside:
            best = min(inside, key=lambda r: abs(r["gap_median"]))
            verdict = {"matched": True, "width": best["width"], "ratio": best["ratio"],
                       "gap_median": best["gap_median"]}
            print(f"\n  MATCHED on the median: CNN x{best['width']} (gap {best['gap_median']:+.4f}) "
                  f"-> {best['ratio']:.2f}x")
        else:
            verdict = {"matched": False,
                       "bracket": {"below": nearest_below, "above": nearest_above}}
            lo = f"x{nearest_below['width']} ({nearest_below['median']:.3f}, {nearest_below['ratio']:.2f}x)" if nearest_below else "none"
            hi = f"x{nearest_above['width']} ({nearest_above['median']:.3f}, {nearest_above['ratio']:.2f}x)" if nearest_above else "none"
            print(f"\n  NO CNN inside the gate on the median. Bracket: below {lo} / above {hi}.")
            print("  No ratio is quoted. The SNN's accuracy falls between two widths, and")
            print("  the energy ratio is somewhere between theirs.")
        out["variants"][vname] = {"snn": snn, "rows": rows, "verdict": verdict}

    print("\n" + "-" * 78)
    print("  Estimated energies (45 nm datapath constants); never hardware-measured.")
    print("  One seed per model, one subject. The metric and protocol above were")
    print("  declared in this script's docstring before it was run.")
    print("=" * 78)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
