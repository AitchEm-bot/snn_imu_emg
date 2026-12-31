"""Turn the extra runs into the tables, tests and figures the paper needs.

    python extra_runs/report.py              # everything finished so far
    python extra_runs/report.py --extra results/uni/extra

Trains nothing. The questions and tests below were written before the runs (see
README.md) and are all reported, whichever way they come out. Partial results are
fine: every row says how many participants it covers.

Writes to results/uni/extra/report:
    report.md        the answers, in the order of the plan
    arms.csv         one row per model and protocol: accuracy, energy, error
    tests.csv        every paired test
    matching.csv     energy at matched accuracy, for the group and each participant
    runs.csv         one row per trained network (seed level), for any later question
    frontier.png/pdf accuracy against estimated energy

Accuracy is the median R2 over the 18 glove channels, averaged over seeds, then
over the ten able-bodied participants. Energy is ESTIMATED from operation counts.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as student

from plan import AMPUTEES, ARMS, PEOPLE, ROOT, SMALL, SNN_WIDTHS, n_models

sys.path[:0] = [str(ROOT / "src"), str(ROOT / "paper")]

from make_statistics import GATE, READOUT_NJ, UPDATES, benjamini_hochberg, wilcoxon  # noqa: E402
from sie.metrics.macs import count_macs                     # noqa: E402
from sie.models.cnn_baseline import Conv1dBaseline          # noqa: E402

ABLE = [p for p in PEOPLE if p not in AMPUTEES]
CNN_WIDTHS = SMALL + (0.25, 0.5, 1.0)
PROTOCOLS = ("calibrated", "strict")


@lru_cache(None)
def cnn_energy(width: str, channels: int, samples: int) -> float:
    """nJ per prediction at 4.6 pJ per multiply-accumulate. A CNN has one price, not two."""
    model = Conv1dBaseline({"model": {"input_channels": channels}}, width_multiplier=float(width))
    return count_macs(model.eval(), (channels, samples)).total * 4.6e-3


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def file_width(width) -> str:
    """The width as scripts/04 and scripts/09 write it in file names and keys: 1.0 is "1", 0.25 is "0.25"."""
    return f"{width:g}"


def load_runs(extra):
    """One dict per trained network, from the files the runs left behind."""
    errors = {}
    for f in (extra / "r0").glob("s*.*.json"):
        errors.update(read(f))
    runs = []
    for arm in ARMS:
        tree = extra / arm.tree
        for person in arm.people:
            for seed in arm.seeds:
                proto = read(tree / f"protocol_s{person}.seed{seed}.io.json")
                if proto is None:
                    continue
                folder = tree / f"s{person}" / f"{arm.net}_s{seed}"
                trained = read(folder / f"{arm.net}_training.json") or {}
                for width in arm.widths:
                    row = {"arm": arm.tree, "net": arm.net, "data": arm.data, "width": str(width), "epochs": arm.epochs,
                           "windows": arm.windows, "person": person, "seed": seed}
                    if arm.net == "cnn":
                        key = file_width(width)
                        info = trained.get(key, {})
                        entry = {k: proto["protocols"][k]["cnn"].get(key) for k in PROTOCOLS}
                        row["full"] = row["simple"] = cnn_energy(str(width), info["input_channels"], info["input_samples"]) \
                            if info else None
                        curve = [r2 for _, r2 in info.get("curve_loss_valr2", [])]
                        model = folder / f"models/cnn_x{key}.pt"
                    else:
                        entry = {k: proto["protocols"][k]["snn"] for k in PROTOCOLS}
                        e = (read(tree / f"energy_s{person}.seed{seed}.json") or {}).get("snn")
                        if e:
                            row["simple"] = e["energy_pj_per_prediction_45nm"] / 1000
                            row["full"] = row["simple"] + e["neuron_updates_per_prediction"] * 8.3e-3 + READOUT_NJ
                            row["spikes"] = e["spikes_per_prediction"]
                        curve = [r2 for _, r2 in trained.get("curve_loss_valr2", [])]
                        model = folder / "models/snn.pt"
                    if curve:
                        row["best_epoch"], row["epochs_run"] = curve.index(max(curve)) + 1, len(curve)
                        row["best_val_r2"] = max(curve)
                    glove = errors.get(model.relative_to(extra.parent).as_posix()) or \
                        {k: {"joints": v} for k, v in (proto.get("glove_units") or {}).items()}
                    for k in PROTOCOLS:
                        if entry[k] is None:
                            continue
                        row[k] = entry[k]["median_per_dof"]
                        row[f"{k}_mean_active"] = entry[k]["mean_active"]
                        if glove.get(k) and glove[k].get("joints"):
                            row[f"{k}_mae"] = glove[k]["joints"]["mae"]
                    runs.append(row)
    return runs


class Scores:
    """Seed-averaged values: get(name, protocol) -> {person: value}."""

    def __init__(self, runs, original):
        self.table, self.arms, self.original = {}, {}, original
        cells = {}
        for r in runs:
            key = (r["arm"], r["width"])
            self.arms.setdefault(key, []).append(r)
            for k in PROTOCOLS:
                for measure in ("", "_mae"):
                    if r.get(k + measure) is not None:
                        cells.setdefault((key, k + measure), {}).setdefault(r["person"], []).append(r[k + measure])
        self.table = {k: {p: mean(v) for p, v in people.items()} for k, people in cells.items()}

    def get(self, name, k="calibrated"):
        if name is None:
            return {}
        if isinstance(name, str):                             # one of the study's own models
            short = {"calibrated": "ca", "strict": "st"}[k]
            return {p: self.original[f"{name}|{short}|{p}"] for p in PEOPLE if f"{name}|{short}|{p}" in self.original}
        return self.table.get(((name[0], str(name[1])), k), {})

    def energy(self, name, price, people=ABLE):
        per = {}
        for r in self.arms.get((name[0], str(name[1])), []) if name else []:
            if r.get(price) is not None and r["person"] in people:
                per.setdefault(r["person"], []).append(r[price])
        return mean(mean(v) for v in per.values()) if per else None


def arm_of(net, data, width, epochs=60):
    """The arm that holds this network at the standard seeds and recipe."""
    for a in ARMS:
        if (a.net, a.data, a.epochs) == (net, data, epochs) and width in a.widths and a.stage in ("core", "budget", "sensors", "longer") \
                and not a.tree.startswith("check_") or (net, data, width, epochs) == ("snn", "emg", 1.0, 60) and a.tree == "check_snn_emg_w1.0":
            return (a.tree, width)
    return None


def original(net, data, width):
    """The study's own model: 12 epochs for a CNN, 60 for a spiking network."""
    if net == "snn":
        return {"emg": "Es1.0" if width == 1.0 else None, "all": f"s{width}"}[data]
    return {"emg": f"Ec{width}" if width != 1.0 else None, "all": "c1" if width == 1.0 else f"c{width}"}[data]


def compare(family, label, a, b, corrected=True):
    """Paired difference a - b over the able-bodied participants both have, with and without S1."""
    rows = []
    for cohort, people in (("all", ABLE), ("without S1", ABLE[1:])):
        d = [a[p] - b[p] for p in people if p in a and p in b]
        if len(d) < 3:
            continue
        half = student.ppf(0.975, len(d) - 1) * stdev(d) / len(d) ** 0.5
        rows.append({"family": family, "comparison": label, "cohort": cohort, "n": len(d), "mean": mean(d),
                     "low": mean(d) - half, "high": mean(d) + half, "p": wilcoxon(d), "q": None,
                     "positive": sum(x > 0 for x in d), "corrected": corrected,
                     **{f"S{p}": a[p] - b[p] for p in AMPUTEES if p in a and p in b}})
    return rows


def best_width(S, candidates, k, epochs):
    """Each participant's score at the width that is best for the OTHER participants.

    Choosing the width on the people it is then scored on would favour whichever
    network has more widths to choose from.
    """
    table = {w: S.get(name, k) for w, name in candidates.items() if name}
    table = {w: v for w, v in table.items() if v}
    out, chosen = {}, {}
    for p in PEOPLE:
        others = [q for q in ABLE if q != p]
        ok = {w: mean(v[q] for q in others) for w, v in table.items() if p in v and all(q in v for q in others)}
        if ok:
            chosen[p] = max(ok, key=ok.get)
            out[p] = table[chosen[p]][p]
    return out, chosen


def tests(S):
    rows = []
    for k in PROTOCOLS:
        for epochs in (60, 150):
            nets = {}
            for net, data, widths in (("snn", "emg", SNN_WIDTHS), ("cnn", "emg", CNN_WIDTHS), ("cnn", "all", CNN_WIDTHS)):
                nets[net, data] = best_width(S, {w: arm_of(net, data, w, epochs) for w in widths}, k, epochs)[0]
            fam = f"A. Best spiking network against best CNN, {k}, {epochs} epochs"
            rows += compare(fam, "sEMG: CNN - SNN", nets["cnn", "emg"], nets["snn", "emg"], False)
            # The study's own all-sensor spiking networks are the 60-epoch ones.
            widths = {w: original("snn", "all", w) if epochs == 60 else arm_of("snn", "all", w, 150) for w in SNN_WIDTHS}
            allsnn = best_width(S, widths, k, epochs)[0]
            rows += compare(fam, "all sensors: CNN - SNN", nets["cnn", "all"], allsnn, False)
            rows += compare(fam, "SNN: sEMG - all sensors", nets["snn", "emg"], allsnn, False)
            rows += compare(fam, "CNN: sEMG - all sensors", nets["cnn", "emg"], nets["cnn", "all"], False)
        for data in ("emg", "all"):
            for epochs in (60, 150):
                fam = f"B. CNN - SNN at the same width, {data}, {k}, {epochs} epochs"
                for w in SNN_WIDTHS:
                    snn = arm_of("snn", data, w, epochs) or (original("snn", data, w) if epochs == 60 else None)
                    cnn = arm_of("cnn", data, w, epochs)
                    if snn and cnn:
                        rows += compare(fam, f"x{w}", S.get(cnn, k), S.get(snn, k))
            fam = f"C. CNN: 60 epochs - 12 epochs, {data}, {k}"
            for w in CNN_WIDTHS:
                old = original("cnn", data, w) or ("r2_cnn_w1.0", 1.0)
                rows += compare(fam, f"x{w}", S.get(arm_of("cnn", data, w), k), S.get(old, k))
            for net in ("cnn", "snn"):
                fam = f"D. {net.upper()}: 150 epochs - 60 epochs, {data}, {k}"
                for w in CNN_WIDTHS if net == "cnn" else SNN_WIDTHS:
                    long, short = arm_of(net, data, w, 150), arm_of(net, data, w) or original(net, data, w)
                    if long and short:
                        rows += compare(fam, f"x{w}", S.get(long, k), S.get(short, k))
        fam = f"E. sEMG alone - all sensors, {k}, 60 epochs"
        for net, widths in (("cnn", CNN_WIDTHS), ("snn", SNN_WIDTHS)):
            for w in widths:
                both = arm_of(net, "all", w) or original(net, "all", w)
                rows += compare(fam, f"{net.upper()} x{w}", S.get(arm_of(net, "emg", w), k), S.get(both, k))
        fam = f"F. sEMG with a motion sensor - sEMG alone, CNN, {k}, 60 epochs"
        for extra, label in (("emg_acc", "accelerometer"), ("emg_gyro", "gyroscope"), ("emg_mag", "magnetometer"), ("all", "all three")):
            for w in (0.25, 0.5):
                rows += compare(fam, f"{label} x{w}", S.get(arm_of("cnn", extra, w), k), S.get(arm_of("cnn", "emg", w), k))
        for n, w in (("recipe: 32,000 - 8,000 windows", 0.5),):
            rows += compare(f"G. More training data, sEMG, {k}", "CNN x0.5 " + n[8:], S.get(("cnn_32k_emg", w), k), S.get(arm_of("cnn", "emg", w), k))
            rows += compare(f"G. More training data, sEMG, {k}", "SNN x0.25 " + n[8:], S.get(("snn_32k_emg_w0.25", 0.25), k),
                            S.get(arm_of("snn", "emg", 0.25), k))
    for net, data, widths in (("cnn", "emg", CNN_WIDTHS), ("snn", "emg", SNN_WIDTHS), ("cnn", "all", CNN_WIDTHS)):
        for w in widths:
            name = arm_of(net, data, w)
            rows += compare(f"H. Calibrated - strict, {data}, 60 epochs", f"{net.upper()} x{w}", S.get(name), S.get(name, "strict"))
    # One seed only, so these compare first seeds with first seeds.
    for (tree, w), base in (((f"cnn_lr{lr}_{d}", 0.5), ("cnn", d, 0.5)) for lr in (0.0003, 0.003) for d in ("emg", "all")):
        rows += compare("I. Learning rate (first seed only), calibrated", tree, first_seed(S, (tree, w)), first_seed(S, arm_of(*base)))
    for lr in (0.001, 0.01):
        rows += compare("I. Learning rate (first seed only), calibrated", f"snn_lr{lr}_emg_w0.25",
                        first_seed(S, (f"snn_lr{lr}_emg_w0.25", 0.25)), first_seed(S, arm_of("snn", "emg", 0.25)))
    own_cnn, own_snn = (first_seed(S, arm_of(*x)) for x in (("cnn", "emg", 0.5), ("snn", "emg", 0.25)))
    other_cnn, other_snn = first_seed(S, ("cnn_transfer_emg", 0.5)), first_seed(S, ("snn_transfer_emg_w0.25", 0.25))
    fam = "J. Trained on the other eleven people (first seed only), calibrated"
    rows += compare(fam, "CNN: others - own", other_cnn, own_cnn)
    rows += compare(fam, "SNN: others - own", other_snn, own_snn)
    rows += compare(fam, "others: CNN - SNN", other_cnn, other_snn)
    for family in {(r["family"], r["cohort"]) for r in rows if r["corrected"]}:
        block = [r for r in rows if (r["family"], r["cohort"]) == family]
        for r, q in zip(block, benjamini_hochberg([r["p"] for r in block])):
            r["q"] = q
    return rows


def first_seed(S, name):
    if not name:
        return {}
    rows = S.arms.get((name[0], str(name[1])), [])
    return {r["person"]: r["calibrated"] for r in rows if r["seed"] == 20260801 and r.get("calibrated") is not None}


def matching(S):
    """Cheapest CNN that is as accurate as each spiking network, allowing GATE."""
    rows = []
    for data in ("emg", "all"):
        for k in PROTOCOLS:
            for epochs in (60, 150):
                cnn = {w: arm_of("cnn", data, w, epochs) for w in CNN_WIDTHS}
                cnn = {w: n for w, n in cnn.items() if n and S.get(n, k)}
                for w in SNN_WIDTHS + (1.0,):
                    name = arm_of("snn", data, w, epochs)
                    accuracy = S.get(name or original("snn", data, w) if epochs == 60 else name, k) if name or epochs == 60 else {}
                    if not accuracy or not cnn:
                        continue
                    for who, people in [("able-bodied mean", ABLE)] + [(f"S{p}", [p]) for p in PEOPLE]:
                        if any(p not in accuracy or p not in v for p in people for v in (S.get(n, k) for n in cnn.values())):
                            continue
                        target = mean(accuracy[p] for p in people)
                        good = {c: S.energy(n, "full", people) for c, n in cnn.items()
                                if mean(S.get(n, k)[p] for p in people) >= target - GATE}
                        full, simple = snn_energy(S, name, data, w, people)
                        if full is None:
                            continue
                        cheapest = min(good, key=good.get) if good else None
                        rows.append({"data": data, "protocol": k, "epochs": epochs, "snn_width": w, "who": who,
                                     "snn_r2": target, "cnn_width": cheapest,
                                     "cnn_r2": mean(S.get(cnn[cheapest], k)[p] for p in people) if cheapest else None,
                                     "snn_nj_full": full, "snn_nj_simple": simple, "cnn_nj": good.get(cheapest),
                                     "ratio_full": good[cheapest] / full if cheapest else None,
                                     "ratio_simple": good[cheapest] / simple if cheapest else None})
    return rows


SUMMARY = json.loads((ROOT / "results/uni/summary.json").read_text(encoding="utf-8"))["factors"]


@lru_cache(None)
def original_energy(uni: Path, width: float) -> dict:
    """{person: simplified nJ} of the study's all-sensor networks, if its per-run files are here (they are on Drive)."""
    per = {}
    for path in (uni if width == 1.0 else uni / f"capacity/snn_w{width}").glob("energy_s*.seed*.json"):
        e = read(path).get("snn")
        if e:
            per.setdefault(int(re.match(r"energy_s(\d+)", path.name)[1]), []).append(e["energy_pj_per_prediction_45nm"] / 1000)
    return {p: mean(v) for p, v in per.items()}


def snn_energy(S, name, data, width, people):
    """(full, simplified) nJ per prediction."""
    if name:
        return S.energy(name, "full", people), S.energy(name, "simple", people)
    if data == "all":
        extra_updates = UPDATES[str(width)] * 8.3e-3 + READOUT_NJ
        per = original_energy(S.uni, width)
        if all(p in per for p in people):
            simple = mean(per[p] for p in people)
            return simple + extra_updates, simple
        block = SUMMARY["capacity"]["snn_frontier"].get(str(width))
        if block and people == ABLE:
            simple = block["energy_pj"]["able-bodied"]["mean"] / 1000
            return simple + extra_updates, simple
    return None, None


def gates(S, extra, runs):
    """Is the faster code giving the results the original code gives?"""
    out = []
    for label, new, old, limit in (
            ("SNN x1.0, sEMG: stacked GPU training against the study's runs", ("check_snn_emg_w1.0", 1.0), "Es1.0", 0.02),
            ("SNN x0.25, all sensors: stacked GPU training against the study's runs", ("check_snn_all_w0.25", 0.25), "s0.25", 0.02)):
        for k in PROTOCOLS:
            a, b = S.get(new, k), S.get(old, k)
            d = [a[p] - b[p] for p in ABLE if p in a and p in b]
            if d and old == "s0.25" and k == "strict":
                # Training the same all-sensor network twice moves this score by about 0.08, so it cannot be a check.
                out.append((f"{label}, {k} R2 (for information: too variable to check)", f"{mean(d):+.4f} (n = {len(d)})", None))
            elif d:
                out.append((f"{label}, {k} R2", f"{mean(d):+.4f} (n = {len(d)})", abs(mean(d)) <= limit and len(d) == 10))
    for w in (0.25, 0.5):
        cpu = {r["person"]: r["calibrated"] for r in runs if r["arm"] == "r1_emg" and r["width"] == str(w) and r["seed"] == 20260801}
        gpu = S.get(("check_cnn_emg", w))
        d = [gpu[p] - cpu[p] for p in ABLE if p in gpu and p in cpu]
        if d:
            out.append((f"CNN x{w}, sEMG, 60 epochs: this notebook against the first session's CPU runs, calibrated R2",
                        f"{mean(d):+.4f} (n = {len(d)})", abs(mean(d)) <= 0.02 and len(d) == 10))
    old_nj = SUMMARY["capacity"]["snn_frontier"]["0.25"]["energy_pj"]["able-bodied"]["mean"] / 1000
    new_nj = S.energy(("check_snn_all_w0.25", 0.25), "simple")
    if new_nj:
        out.append(("SNN x0.25, all sensors: estimated energy against the study's runs", f"{100 * (new_nj / old_nj - 1):+.1f}%",
                    abs(new_nj / old_nj - 1) <= 0.05))
    check = read(extra / "r0/rescore_check.json") or {}
    r2 = [abs(row["now"][k] - v) for row in check.values() for k, v in row.get("stored", {}).items() if v is not None]
    nj = [abs(row["energy_now"] / row["energy_stored"] - 1) for row in check.values() if row.get("energy_stored")]
    if r2:
        out.append((f"Study's own spiking networks scored again ({len(check)}): largest R2 change", f"{max(r2):.5f}", max(r2) <= 0.005))
    if nj:
        out.append((f"The same networks ({len(nj)}): largest energy change", f"{100 * max(nj):.2f}%", max(nj) <= 0.01))
    return out


def convergence(runs):
    """How many runs were still improving when the budget ran out (best epoch in the last tenth)."""
    rows = []
    for key in dict.fromkeys((r["arm"], r["width"]) for r in runs):
        block = [r for r in runs if (r["arm"], r["width"]) == key and r.get("best_epoch")]
        if block:
            limit = block[0]["epochs"]
            rows.append({"arm": key[0], "width": key[1], "budget": limit, "runs": len(block),
                         "still_improving": sum(r["best_epoch"] > 0.9 * limit for r in block),
                         "median_best_epoch": sorted(r["best_epoch"] for r in block)[len(block) // 2]})
    return rows


def figure(S, out):
    """Accuracy against estimated energy: sEMG alone, and all sensors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    snn_c, cnn_c, ink, muted = "#257de0", "#f47230", "#191919", "#666666"       # as in paper/make_figures.py
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "axes.edgecolor": "#c2c2c2", "xtick.color": muted,
                         "ytick.color": muted, "axes.labelcolor": ink, "text.color": ink, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, layout="constrained")
    for ax, data, title in zip(axs, ("emg", "all"), ("sEMG only", "All sensors")):
        curves = []
        for epochs, style in ((60, dict(ls="-", mfc=None)), (150, dict(ls="--", mfc="white"))):
            cnn, snn = [], []
            for w in CNN_WIDTHS:
                name = arm_of("cnn", data, w, epochs)
                v = [S.get(name)[p] for p in ABLE if p in S.get(name)] if name else []
                if len(v) == len(ABLE):
                    cnn.append((S.energy(name, "full"), mean(v)))
            for w in SNN_WIDTHS + (1.0,):
                name = arm_of("snn", data, w, epochs)
                scores = S.get(name or original("snn", data, w)) if name or epochs == 60 else {}
                v, e = [scores[p] for p in ABLE if p in scores], snn_energy(S, name, data, w, ABLE)[0]
                if len(v) == len(ABLE) and e:
                    snn.append((e, mean(v)))
            curves += [(cnn, cnn_c, "s", f"CNN, {epochs} epochs", style), (snn, snn_c, "o", f"SNN, {epochs} epochs", style)]
        if data == "all":
            old = [(S.energy(arm_of("cnn", data, w), "full"), mean(S.get(original("cnn", data, w))[p] for p in ABLE)) for w in CNN_WIDTHS
                   if S.energy(arm_of("cnn", data, w), "full") and len(S.get(original("cnn", data, w))) == len(PEOPLE)]
        else:
            old = [(S.energy(arm_of("cnn", data, w), "full"), mean(S.get(original("cnn", data, w))[p] for p in ABLE)) for w in CNN_WIDTHS
                   if original("cnn", data, w) and S.energy(arm_of("cnn", data, w), "full") and S.get(original("cnn", data, w))]
        curves.append((old, "#9a9a9a", "s", "CNN, 12 epochs (original)", dict(ls=":", mfc="white")))
        for points, colour, marker, label, style in curves:
            if points:
                x, y = zip(*sorted(points))
                ax.plot(x, y, marker=marker, color=colour, ls=style["ls"], lw=1.6, ms=5.5, mec=colour, label=label,
                        mfc=style["mfc"] or colour, mew=1.2)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.set_xlabel("Estimated energy (nJ per prediction)")
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Median R² (able-bodied mean)")
    handles = {label: h for ax in axs for h, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), frameon=False, fontsize=8, loc="outside lower center", ncol=3)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"frontier.{ext}", dpi=200)
    plt.close(fig)


def write_csv(path, rows):
    if rows:
        names = list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, names)
            w.writeheader()
            w.writerows(rows)


def f(x, digits=3):
    return "n/a" if x is None else f"{x:+.{digits}f}" if digits == 3 else f"{x:.{digits}f}"


def markdown(S, runs, T, M, G, C):
    planned = sum(n_models(a) for a in ARMS)
    L = ["# Results of the extra runs", "",
         f"{len(runs)} of {planned} networks scored. Written by `extra_runs/report.py`; the plan is in `extra_runs/README.md`.", "",
         "Accuracy is the median R² over 18 glove channels (seeds averaged, then the ten able-bodied participants). "
         "Energy is estimated from operation counts, not measured. A positive difference favours the first model named.", "",
         "## Can the new numbers be put next to the old ones?", ""]
    L += [f"- {'Note' if ok is None else 'OK' if ok else '**CHECK**'}: {label}: {value}" for label, value, ok in G] or ["- No check has finished yet."]
    if any(ok is False for *_, ok in G):
        L += ["", "At least one check is outside its limit or not finished. Read `extra_runs/README.md` (\"If a check fails\") before using these results."]
    head = [r for r in T if r["family"].startswith("A.") and r["cohort"] == "all"]
    L += ["", "## Main comparison: each network at its best width", "",
          "The width is chosen on the other participants, so it is not tuned on the person being scored.", "",
          "| Budget and protocol | Comparison | Difference [95% CI] | p | n |", "|---|---|---|---|---|"]
    L += [f"| {r['family'].split(', ', 1)[1]} | {r['comparison']} | {f(r['mean'])} [{f(r['low'])}, {f(r['high'])}] | {r['p']:.3f} | {r['n']} |" for r in head]
    L += ["", "## Energy at matched accuracy", "",
          f"The cheapest CNN whose accuracy is no more than {GATE} below the spiking network. Above 1, the CNN needs more energy.", "",
          "| Sensors | Protocol | Epochs | SNN | R² | Cheapest CNN | Full pricing | Simplified | Participants where the SNN is cheaper (full) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in (r for r in M if r["who"] == "able-bodied mean"):
        same = [m for m in M if all(m[c] == r[c] for c in ("data", "protocol", "epochs", "snn_width")) and m["who"] != r["who"]
                and int(m["who"][1:]) in ABLE]
        cheaper = sum(m["ratio_full"] is None or m["ratio_full"] > 1 for m in same)
        L.append(f"| {r['data']} | {r['protocol']} | {r['epochs']} | x{r['snn_width']} | {r['snn_r2']:.3f} | "
                 + (f"x{r['cnn_width']} ({r['cnn_r2']:.3f}) | {r['ratio_full']:.1f}x | {r['ratio_simple']:.1f}x" if r["cnn_width"]
                    else "none is accurate enough | n/a | n/a") + (f" | {cheaper} of {len(same)} |" if same else " | n/a |"))
    L += ["", "Counts include participants for whom no CNN reached the spiking network's accuracy. Per-participant rows are in `matching.csv`.",
          "", "![Accuracy against estimated energy](frontier.png)", "", "## All models", "",
          "| Arm | Net | Width | Calibrated R² | Strict R² | S11 | S12 | Full nJ | Simplified nJ | Error, glove units |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (tree, w), rows in S.arms.items():
        name, cells = (tree, w), []
        for k in PROTOCOLS:
            v = [x for p, x in S.get(name, k).items() if p in ABLE]
            cells.append(f"{mean(v):.3f} ± {stdev(v):.3f} ({len(v)})" if len(v) > 1 else "n/a")
        ca, mae = S.get(name), [x for p, x in S.get(name, "calibrated_mae").items() if p in ABLE]
        nj = [S.energy(name, x) or S.energy(name, x, AMPUTEES) for x in ("full", "simple")]
        L.append(f"| {tree} | {rows[0]['net'].upper()} | x{w} | {cells[0]} | {cells[1]} | {f(ca.get(11), 2)} | {f(ca.get(12), 2)} | "
                 + " | ".join(f"{e:,.0f}" if e else "n/a" for e in nj) + f" | {f(mean(mae), 2) if mae else 'n/a'} |")
    for family in dict.fromkeys(r["family"] for r in T if not r["family"].startswith("A.")):
        L += ["", f"### {family}", "", "| Comparison | Difference [95% CI] | p | q | Above zero | Without S1 |", "|---|---|---|---|---|---|"]
        for r in (r for r in T if r["family"] == family and r["cohort"] == "all"):
            alt = next((x for x in T if (x["family"], x["comparison"], x["cohort"]) == (family, r["comparison"], "without S1")), None)
            L.append(f"| {r['comparison']} | {f(r['mean'])} [{f(r['low'])}, {f(r['high'])}] | {r['p']:.3f} | {f(r['q'], 4)} | "
                     f"{r['positive']} of {r['n']} | {f(alt['mean']) if alt else 'n/a'} |")
    L += ["", "## Did training finish?", "",
          "A run is \"still improving\" if its best epoch is in the last tenth of the budget.", "",
          "| Arm | Width | Budget | Runs | Still improving | Median best epoch |", "|---|---|---|---|---|---|"]
    L += [f"| {c['arm']} | x{c['width']} | {c['budget']} | {c['runs']} | {c['still_improving']} | {c['median_best_epoch']} |" for c in C]
    ridge = S.ridge
    if ridge:
        L += ["", "## Ridge regression", "", "| Sensors | Calibrated R² | Strict R² | nJ | n |", "|---|---|---|---|---|"]
        for data, r in ridge.items():
            L.append(f"| {data} | {mean(r['calibrated'].values()):.3f} | {mean(r['strict'].values()):.3f} | {r['nj']:,.0f} | {len(r['calibrated'])} |")
    return "\n".join(L) + "\n"


def load_ridge(extra):
    out = {}
    for path in sorted((extra / "r4").glob("s*.*.json")):
        person, data = re.match(r"s(\d+)\.(\w+)", path.name).groups()
        if int(person) in ABLE:
            got = read(path)[data]["protocols"]
            r = out.setdefault(data, {"calibrated": {}, "strict": {}, "nj": got["calibrated"]["energy_nj_per_prediction_estimate"]})
            for k in PROTOCOLS:
                r[k][int(person)] = got[k]["test_median_r2"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", type=Path, default=ROOT / "results/uni/extra")
    a = ap.parse_args()
    extra = a.extra.resolve()
    runs = load_runs(extra)
    if not runs:
        print(f"no finished runs in {extra}", file=sys.stderr)
        return 1
    S = Scores(runs, json.loads((ROOT / "paper/figure_data.json").read_text(encoding="utf-8"))["scores"])
    S.ridge, S.uni = load_ridge(extra), extra.parent
    out = extra / "report"
    out.mkdir(exist_ok=True)
    T, M, G, C = tests(S), matching(S), gates(S, extra, runs), convergence(runs)
    write_csv(out / "runs.csv", runs)
    write_csv(out / "tests.csv", T)
    write_csv(out / "matching.csv", M)
    write_csv(out / "convergence.csv", C)
    figure(S, out)
    text = markdown(S, runs, T, M, G, C)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text.split("## All models")[0])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
