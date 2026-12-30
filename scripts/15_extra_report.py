#!/usr/bin/env python
"""One table for the extra runs, next to the campaign's own scores.

Reads results/uni/extra, prints the table and writes scores.csv (one row per
model, protocol and participant, seeds averaged first). Partial results are fine:
n is printed. Energy is ESTIMATED from operation counts, never measured.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.metrics.macs import count_macs                     # noqa: E402
from sie.models.cnn_baseline import Conv1dBaseline          # noqa: E402

spec = importlib.util.spec_from_file_location("aggregate", ROOT / "scripts" / "10_aggregate_subjects.py")
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)

X = ROOT / "results" / "uni" / "extra"


def campaign_scores():
    """The campaign's calibrated inputs-only scores, read from its own result files on Drive."""
    uni, out = ROOT / "results" / "uni", {}
    trees = [("c", "s1.0", uni), ("Ec", "Es1.0", uni / "emg_only"), ("c", None, uni / "capacity" / "cnn_w1.0")]
    trees += [(None, "s" + d.name[5:], d) for d in sorted((uni / "capacity").glob("snn_w*"))]
    for cnn, snn, tree in trees:
        for s, seeds in agg.load_protocol(tree)["io"].items():
            entries = [d["protocols"].get("calibrated") for d in seeds.values()]
            models = {f"cnn_x{w}": f"{cnn}{w}" for e in entries if e for w in e["cnn"]} if cnn else {}
            if snn:
                models["snn"] = snn
            for model, key in models.items():
                v = agg._seed_mean(seeds, lambda d: agg._score(
                    d["protocols"].get("calibrated"), model, "median_per_dof"))
                if v is not None:
                    out[f"{key}|ca|{s}"] = v
    return out


CAMPAIGN = campaign_scores()
READOUT_NJ = 18 * 222 * 4.6e-3          # full pricing, as in paper/make_statistics.py


def reference(tree, width):
    """The campaign model each run is compared with: (key in figure_data.json, label)."""
    if tree == "r1_all":
        return f"c{width}", "12 epochs"
    if tree == "r1_emg":
        return f"Ec{width}", "12 epochs"
    if tree.startswith("r5_"):
        return "Ec0.25", "sEMG only"
    kind = "s" if "snn" in tree else "c"
    if tree.startswith("r2_"):
        return f"{kind}{width}", "all sensors"
    return f"{kind}{width}", "empty slots kept"


def ab(values):
    return [v for s, v in sorted(values.items()) if s not in agg.AMPUTEE_SUBJECTS]


def spread(values):
    v = ab(values)
    return f"{mean(v):+.3f} +/- {stdev(v):.3f} ({len(v):2d})" if len(v) > 1 else f"{'--':>21}"


def one(values, s, digits=3):
    return f"{values[s]:7.{digits}f}" if s in values else "     --"


def cnn_nj(tree, width):
    trained = json.loads(next(tree.glob("s*/cnn_s*/cnn_training.json")).read_text(encoding="utf-8"))[width]
    model = Conv1dBaseline({"model": {"input_channels": trained["input_channels"]}}, width_multiplier=float(width))
    return count_macs(model.eval(), (trained["input_channels"], trained["input_samples"])).total * 4.6e-3


def snn_nj(tree):
    """Full pricing, then simplified: seeds averaged first, then able-bodied participants."""
    per = {}
    for f in tree.glob("energy_s*.seed*.json"):
        s = int(re.match(r"energy_s(\d+)", f.name)[1])
        e = json.loads(f.read_text(encoding="utf-8"))["snn"]
        per.setdefault(s, []).append((e["energy_pj_per_prediction_45nm"] / 1000,
                                      e["neuron_updates_per_prediction"]))
    rows = [[mean(c) for c in zip(*v)] for s, v in per.items() if s not in agg.AMPUTEE_SUBJECTS] or \
           [[mean(c) for c in zip(*v)] for v in per.values()]
    if not rows:
        return None, None
    simple, updates = (mean(c) for c in zip(*rows))
    return simple + updates * 8.3e-3 + READOUT_NJ, simple


def main() -> int:
    arms, mismatches = [], []
    for tree in sorted(p for p in X.glob("r[1235]_*") if p.is_dir()):
        proto = agg.load_protocol(tree)["io"]
        mismatches += [f"{tree.name}: {m}" for m in agg.protocol_mismatches(proto)]
        models = {("snn" if e["snn"] else None) for p in proto.values() for d in p.values()
                  for e in d["protocols"].values()} - {None}
        models |= {f"cnn_x{w}" for p in proto.values() for d in p.values()
                   for e in d["protocols"].values() for w in e["cnn"]}
        for model in sorted(models):
            width = model[5:] if model != "snn" else (re.search(r"_w([\d.]+)", tree.name) or [0, "1.0"])[1]
            score = {k: {s: v for s, seeds in proto.items() if (v := agg._seed_mean(
                seeds, lambda d: agg._score(d["protocols"].get(k), model, "median_per_dof"))) is not None}
                for k in ("strict", "calibrated")}
            energy = snn_nj(tree) if model == "snn" else (cnn_nj(tree, width),) * 2
            arms.append((tree.name, f"{model[:3].upper()} x{width}", score, energy, reference(tree.name, width)))
    for arm in ("all", "emg"):
        score, nj = {"strict": {}, "calibrated": {}}, None
        for f in (X / "r4").glob(f"s*.{arm}.json"):
            result = json.loads(f.read_text(encoding="utf-8"))[arm]["protocols"]
            for k in score:
                score[k][int(re.match(r"s(\d+)", f.name)[1])] = result[k]["test_median_r2"]
            nj = result["calibrated"]["energy_nj_per_prediction_estimate"]
        if nj:
            arms.append((f"r4_{arm}", "ridge", score, (nj, nj), (None, "")))

    print("Median R2 over the joints; able-bodied mean +/- SD (n). Change = calibrated,\nsame participants: able-bodied, or the two amputees for R3.")
    print("Energy in nJ per prediction, full / simplified pricing: ESTIMATED, not hardware-measured.\n")
    print(f"{'run':<16}{'model':<12}{'strict':<24}{'calibrated':<24}{'S11':>7}{'S12':>8}"
          f"{'full':>9}{'simpl.':>9}   change")
    rows = []
    for name, model, score, energy, (key, against) in arms:
        diffs = [v - CAMPAIGN[f"{key}|ca|{s}"] for s, v in score["calibrated"].items()
                 if (s not in agg.AMPUTEE_SUBJECTS or name.startswith("r3_")) and f"{key}|ca|{s}" in CAMPAIGN]
        nj = "".join(f"{e:9,.0f}" if e else f"{'--':>9}" for e in energy)
        change = f"{mean(diffs):+.3f} vs {against}" if diffs else ""
        print(f"{name:<16}{model:<12}{spread(score['strict']):<24}{spread(score['calibrated']):<24}"
              f"{one(score['calibrated'], 11)}{one(score['calibrated'], 12):>8}{nj}   {change}")
        rows += [(name, model, k, s, "median_r2", v) for k in score for s, v in sorted(score[k].items())]

    # R0: the same models in glove units
    table = {}
    for f in sorted((X / "r0").glob("s*.json")):
        s, sensors = re.match(r"s(\d+)\.(\w+)", f.name).groups()
        for path, result in json.loads(f.read_text(encoding="utf-8")).items():
            model = f"{sensors}: " + re.sub(r"s\d+/([cs]nn)_s\d+/models/(cnn|snn)|\.pt$", r"\1", path)
            for k, r in result.items():
                for target in ("joints", "doa"):
                    if r[target]:
                        table.setdefault((model, target), {}).setdefault(k, {}).setdefault(int(s), []).append(r[target]["mae"])
    if table:
        print(f"\nR0: mean absolute error in glove units\n{'model':<34}{'target':<9}{'strict':<24}"
              f"{'calibrated':<24}{'S11':>7}{'S12':>8}")
    for (model, target), result in table.items():
        score = {k: {s: mean(v) for s, v in seeds.items()} for k, seeds in result.items()}
        print(f"{model:<34}{target:<9}{spread(score['strict']):<24}{spread(score['calibrated']):<24}"
              f"{one(score['calibrated'], 11, 2)}{one(score['calibrated'], 12, 2):>8}")
        rows += [("r0", model, k, s, f"mae_{target}", v) for k in score for s, v in sorted(score[k].items())]

    with (X / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(("run", "model", "protocol", "subject", "measure", "value"))
        out.writerows(rows)
    print(f"\nwrote {X / 'scores.csv'}")
    for m in mismatches:
        print("PROTOCOL MISMATCH:", m, "-- do not use these rows")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
