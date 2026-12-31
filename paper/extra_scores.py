"""Loads the scores behind the paper's main results.

The main results use the second round of runs (results/uni/extra/report/runs.csv).
The spiking networks with all sensors and up to 60 epochs are the exception: they
were trained in the first round, so their scores come from paper/figure_data.json
and their energies from results/uni/summary.json. Trains and scores nothing.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from make_statistics import READOUT_NJ, UPDATES

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "results" / "uni" / "extra" / "report"
ABLE, AMPUTEES = tuple(range(1, 11)), (11, 12)
EVERYONE = ABLE + AMPUTEES
SNN_WIDTHS = ("0.06", "0.1", "0.125", "0.15", "0.25", "0.5", "1.0")
CNN_WIDTHS = ("0.03",) + SNN_WIDTHS
LARGE = ("0.25", "0.5", "1.0")

FIRST = json.loads((HERE / "figure_data.json").read_text(encoding="utf-8"))["scores"]
SUMMARY = json.loads((HERE.parent / "results" / "uni" / "summary.json").read_text(encoding="utf-8"))["factors"]
RIDGE = json.loads((HERE / "ridge_scores.json").read_text(encoding="utf-8"))
with (REPORT / "runs.csv").open(encoding="utf-8") as fh:
    RUNS = list(csv.DictReader(fh))

_scores, _energy = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
for _r in RUNS:
    _who = int(_r["person"])
    for _k in ("calibrated", "strict", "calibrated_mae"):
        if _r[_k]:
            _scores[_r["arm"], _r["width"], _k][_who].append(float(_r[_k]))
    if _r["full"]:
        _energy[_r["arm"], _r["width"]][_who].append((float(_r["full"]), float(_r["simple"])))


def arm(net, data, width, epochs=60):
    """Folder name of a model in the second round, or None if it was trained in the first."""
    if net == "cnn":
        if epochs == 12:
            return "r2_cnn_w1.0" if (data, width) == ("emg", "1.0") else None
        if epochs == 150:
            return "cnn150_all_more" if data == "all" and width not in LARGE else f"cnn150_{data}"
        return f"r1_{data}" + ("" if width in (LARGE if data == "all" else LARGE[:2]) else "_more")
    if epochs == 150:
        return f"snn150_{data}_w{width}"
    if data == "all":
        return None
    return "check_snn_emg_w1.0" if width == "1.0" else f"r2_snn_w{width}"


def named(name, width, kind="calibrated"):
    """{person: score averaged over seeds} for a folder of the second round."""
    return {p: mean(v) for p, v in _scores.get((name, width, kind), {}).items()}


def score(net, data, width, kind="calibrated", epochs=60):
    name = arm(net, data, width, epochs)
    if name:
        return named(name, width, kind)
    short = {"calibrated": "ca", "strict": "st"}[kind]
    first = f"s{width}" if net == "snn" else "c1" if (data, width) == ("all", "1.0") else ("Ec" if data == "emg" else "c") + width
    return {p: FIRST[f"{first}|{short}|{p}"] for p in EVERYONE if f"{first}|{short}|{p}" in FIRST}


def energy(net, data, width, epochs=60, simplified=False):
    """Estimated nJ per prediction, mean over the able-bodied participants."""
    name = arm(net, data, width, epochs)
    if name:
        return mean(mean(e[simplified] for e in _energy[name, width][p]) for p in ABLE)
    simple = SUMMARY["capacity"]["snn_frontier"][width]["energy_pj"]["able-bodied"]["mean"] / 1000
    return simple if simplified else simple + UPDATES[width] * 8.3e-3 + READOUT_NJ


def first_seed(name, width, kind="calibrated"):
    return {int(r["person"]): float(r[kind]) for r in RUNS
            if (r["arm"], r["width"], r["seed"]) == (name, width, "20260801") and r[kind]}


def cheapest_match(snn, cnn, epochs=60, gate=0.02):
    """Cheapest CNN at most `gate` less accurate than a spiking network, on group means.

    snn = (data, width), cnn = data. Returns (CNN width, its accuracy, full ratio, simplified ratio) or None.
    """
    group = lambda s: mean(s[p] for p in ABLE)
    target = group(score("snn", *snn, epochs=epochs))
    good = [w for w in CNN_WIDTHS if group(score("cnn", cnn, w, epochs=epochs)) >= target - gate]
    if not good:
        return None
    best = min(good, key=lambda w: energy("cnn", cnn, w, epochs))
    cost = energy("cnn", cnn, best, epochs)
    return best, group(score("cnn", cnn, best, epochs=epochs)), cost / energy("snn", *snn, epochs), \
        cost / energy("snn", *snn, epochs, simplified=True)
