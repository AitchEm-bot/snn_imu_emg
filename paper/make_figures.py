"""Draws the paper's figures, as vector PDFs or as PNGs.

    python paper/make_figures.py --out <folder>
    python paper/make_figures.py --out docs/images --format png    # README copies

Reads results/uni/summary.json (group results and energies) and
paper/figure_data.json (participant-level scores and CNN validation curves,
read from the Colab evaluation and training logs). Trains and scores nothing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
FORMAT = "pdf"                                         # set by --format
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SNN, CNN, SEMG = "#257de0", "#f47230", "#00b894"      # network and sensor set
ABLE, AMP = "#6a4ce2", "#f2a600"                      # participant group
AB, AM = range(1, 11), (11, 12)
W6 = ["0.06", "0.1", "0.125", "0.15", "0.25", "0.5"]
# Full pricing: neuron updates at 9.2 pJ instead of 0.9 pJ, plus 18 output
# integrators at 4.6 pJ for each of 222 steps. Updates per prediction are fixed
# by width, because gating depends only on the sampling rates.
UPDATES = {"0.06": 7662, "0.1": 12770, "0.125": 15770, "0.15": 18760,
           "0.25": 31540, "0.5": 63070, "1.0": 126144}
UPDATES_SEMG = 113664
READOUT_NJ = 18 * 222 * 4.6e-3

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False,
    "pdf.fonttype": 42, "axes.axisbelow": True, "lines.solid_capstyle": "round"})


def full_nj(simple_nj, updates):
    return simple_nj + updates * 8.3e-3 + READOUT_NJ


def save(fig, out, name):
    if FORMAT == "png":
        fig.savefig(out / f"{name}.png", dpi=200, metadata={"Software": None})
    else:
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def protocol(D, out):
    """Accuracy before and after input calibration, by group and sensor set."""
    get = lambda m, p, s: D[f"{m}|{p}|{s}"]
    fig, axs = plt.subplots(2, 2, figsize=(5.4, 4.3), sharey="row", sharex="col",
                            gridspec_kw=dict(width_ratios=[8, 7], hspace=0.16, wspace=0.07))
    for c, (pre, widths, nominal, title) in enumerate((
            ("c", W6 + ["1"], "s1.0", "All sensors"), ("Ec", W6, "Es1.0", "sEMG alone"))):
        models = [(pre + w, ("1.0" if w == "1" else w).replace("0.", "."), CNN) for w in widths] + [(nominal, "SNN", SNN)]
        for r, group in enumerate((AB, AM)):
            ax = axs[r, c]
            ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=0)
            ax.grid(axis="y", color=GRID, lw=0.6)
            for i, (m, _, col) in enumerate(models):
                x = i + (0.4 if col == SNN else 0)
                if r == 0:
                    v = [[get(m, p, s) for s in group] for p in ("st", "ca")]
                    mu = [mean(a) for a in v]
                    ax.plot([x - .15, x + .15], mu, color=col, lw=1.1, zorder=2)
                    for dx, a, b, face in ((-.15, v[0], mu[0], "white"), (.15, v[1], mu[1], col)):
                        ax.errorbar([x + dx], [b], yerr=stdev(a), fmt="o", ms=5, mfc=face, mec=col, mew=1.1,
                                    ecolor=col, elinewidth=0.8, zorder=3)
                else:
                    for s, mk, off in ((11, "o", -.17), (12, "^", .17)):
                        a, b = get(m, "st", s), get(m, "ca", s)
                        ax.plot([x + off] * 2, [a, b], color=col, lw=1.1, zorder=2)
                        ax.plot([x + off], [a], mk, ms=5, mfc="white", mec=col, mew=1.1, zorder=3)
                        ax.plot([x + off], [b], mk, ms=5, mfc=col, mec=col, mew=1.1, zorder=3)
            if r == 0:
                ax.set_title(title, loc="left", color=INK)
                ax.tick_params(axis="x", length=0)
            else:
                ax.set_xticks([i + (0.4 if col == SNN else 0) for i, (_, _, col) in enumerate(models)],
                              [l for _, l, _ in models])
                ax.set_xlabel("CNN width (× nominal), and nominal SNN")
            ax.set_xlim(-0.6, len(models) + 0.05)
    axs[0, 0].set_ylabel("Median R² across joints\nAble-bodied (mean ± SD)")
    axs[1, 0].set_ylabel("Median R² across joints\nAmputee (each participant)")
    k = "#555555"
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=k, ms=5), Line2D([], [], marker="o", ls="", mfc=k, mec=k, ms=5),
         Line2D([], [], color=CNN, lw=2), Line2D([], [], color=SNN, lw=2),
         Line2D([], [], marker="o", ls="", mfc=k, mec=k, ms=4), Line2D([], [], marker="^", ls="", mfc=k, mec=k, ms=5)]
    fig.legend(h, ["Without calibration", "With calibration", "CNN", "SNN", "S11 (lower panels)", "S12 (lower panels)"],
               ncol=3, loc="lower center", bbox_to_anchor=(0.53, 0.0), columnspacing=1.6, handletextpad=0.5)
    fig.subplots_adjust(left=0.125, right=0.99, top=0.95, bottom=0.235)
    save(fig, out, "fig2_calibration")


def sensors(F, D, out):
    """Change in accuracy against the full-sensor CNN of the same width."""
    io = F["sensors"]["variants"]["io"]
    ws = ("0.06", "0.25", "0.5")
    rows = []
    for label, arm in (("sEMG only", None), ("All IMUs,\nno sEMG", "imu_only"), ("Eight IMUs,\nno sEMG", "imu_k8")):
        for w in ws:
            d = {s: D[f"Ec{w}|ca|{s}"] - D[f"c{w}|ca|{s}"] for s in (*AB, *AM)} if arm is None else \
                {int(s): v for s, v in io[arm][w]["per_subject_delta"].items()}
            rows.append((label, w, d))
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ticks, y = [], 0.0
    for i, (label, w, d) in enumerate(rows):
        if i and i % 3 == 0:
            y += 0.8
        a = [d[s] for s in AB]
        ax.plot(a, [y - .17] * 10, "o", ms=2.6, color=ABLE, alpha=0.35, mew=0)
        ax.errorbar([mean(a)], [y - .17], xerr=stdev(a), fmt="o", ms=5.5, color=ABLE, elinewidth=1, mec="white", mew=0.7)
        ax.plot([d[11], d[12]], [y + .2] * 2, color=AMP, lw=1.2)
        ax.plot([d[11]], [y + .2], "s", ms=4.8, color=AMP, mec=INK, mew=0.5)
        ax.plot([d[12]], [y + .2], "^", ms=5.4, color=AMP, mec=INK, mew=0.5)
        ticks.append((y, "×" + w))
        if i % 3 == 1:
            ax.text(-0.115, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
        y += 1
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlabel("Change in median R² against all sensors, same CNN width")
    h = [Line2D([], [], marker="o", color=ABLE, ms=5.5, lw=1), Line2D([], [], marker="o", ls="", color=ABLE, alpha=.35, ms=3),
         Line2D([], [], marker="s", ls="", color=AMP, mec=INK, mew=.5, ms=5), Line2D([], [], marker="^", ls="", color=AMP, mec=INK, mew=.5, ms=5.5)]
    fig.legend(h, ["Able-bodied, mean ± SD", "Each able-bodied participant", "S11 (amputee)", "S12 (amputee)"], ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, 0.0), columnspacing=1.1, handletextpad=0.4, fontsize=7.2)
    fig.subplots_adjust(left=0.24, right=0.985, top=0.985, bottom=0.205)
    save(fig, out, "fig3_sensors")


def frontier(F, D, out):
    """Accuracy against estimated energy."""
    C = F["capacity"]
    grab = lambda fr, w: (C[fr][w]["energy_pj"]["able-bodied"]["mean"] / 1000, C[fr][w]["accuracy"]["able-bodied"]["mean"],
                          C[fr][w]["accuracy"]["able-bodied"]["sd"])
    W7 = W6 + ["1.0"]
    snn = {w: grab("snn_frontier", w) for w in W7}
    cnn = {w: grab("cnn_frontier", w) for w in W7}
    E = F["architecture_emg"]["subjects"]
    semg = {}
    for w in W6:
        v = [D[f"Ec{w}|ca|{s}"] for s in AB]
        semg[w] = (next(r["energy_pj"] for r in E["1"]["rows"] if r["width"] == w) / 1000, mean(v), stdev(v))
    ev = [D[f"Es1.0|ca|{s}"] for s in AB]
    es = mean(E[str(s)]["snn_energy_pj"] for s in AB) / 1000
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.plot([snn[w][0] for w in W7], [snn[w][1] for w in W7], ":", color=SNN, lw=1.3)
    ax.plot([snn[w][0] for w in W7], [snn[w][1] for w in W7], "o", mfc="white", mec=SNN, ms=4.5, mew=1)
    def series(x, y, e, col, mk):
        ax.errorbar(x, y, yerr=e, fmt=mk + "-", color=col, lw=1.8, ms=6, mec="white", mew=0.8, elinewidth=0)
        ax.errorbar(x, y, yerr=e, fmt="none", ecolor=col, elinewidth=0.8, alpha=0.45, zorder=1)
    series([full_nj(snn[w][0], UPDATES[w]) for w in W7], [snn[w][1] for w in W7], [snn[w][2] for w in W7], SNN, "o")
    series([cnn[w][0] for w in W7], [cnn[w][1] for w in W7], [cnn[w][2] for w in W7], CNN, "s")
    series([semg[w][0] for w in W6], [semg[w][1] for w in W6], [semg[w][2] for w in W6], SEMG, "^")
    ax.plot([full_nj(es, UPDATES_SEMG)], [mean(ev)], "*", color=SNN, ms=11, mec=INK, mew=0.6, zorder=4)
    note = dict(fontsize=7.2, color=INK, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=6)
    ax.annotate("SNN ×0.25", (full_nj(snn["0.25"][0], UPDATES["0.25"]), snn["0.25"][1]), (5, 8), textcoords="offset points", **note)
    ax.annotate("CNN ×1.0", (cnn["1.0"][0], cnn["1.0"][1]), (-6, 8), textcoords="offset points", ha="right", **note)
    ax.annotate("CNN ×0.5", (semg["0.5"][0], semg["0.5"][1]), (6, 6), textcoords="offset points", **note)
    ax.set_xscale("log")
    ax.set_xticks([100, 1000, 10000, 100000], ["100", "1,000", "10,000", "100,000"])
    ax.set_xlim(45, 100000)
    ax.set_ylim(0.1, 0.8)
    ax.set_xlabel("Estimated energy per prediction (nJ, log scale; not measured on hardware)")
    ax.set_ylabel("Median R² across joints")
    h = [Line2D([], [], color=SNN, marker="o", ms=6, mec="white", lw=1.8), Line2D([], [], color=SNN, marker="o", ms=4.5, mfc="white", ls=":", lw=1.3),
         Line2D([], [], color=CNN, marker="s", ms=6, mec="white", lw=1.8), Line2D([], [], color=SEMG, marker="^", ms=6, mec="white", lw=1.8),
         Line2D([], [], color=SNN, marker="*", ls="", ms=10, mec=INK, mew=.6)]
    ax.legend(h, ["SNN, all sensors, full pricing", "SNN, all sensors, simplified pricing", "CNN, all sensors", "CNN, sEMG only",
                  "SNN ×1.0, sEMG only, full pricing"], loc="lower left", bbox_to_anchor=(0.0, 0.0), labelspacing=0.35)
    fig.subplots_adjust(left=0.095, right=0.955, top=0.985, bottom=0.125)
    save(fig, out, "fig4_frontier")


def transfer(F, out):
    P = F["training_data"]["variants"]["io"]["per_subject"]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for i, s in enumerate((*AB, *AM)):
        x, col, p = i + (0.5 if s > 10 else 0), ABLE if s <= 10 else AMP, P[str(s)]
        ax.plot([x, x], [p["own"], p["loso"]], color=col, lw=1.4)
        ax.plot([x], [p["own"]], "o", ms=6.5, color=col, mec=INK, mew=0.5, zorder=3)
        ax.plot([x], [p["loso"]], "v", ms=6.5, mfc="white", mec=INK if s > 10 else col, mew=1.2, zorder=3)
    ax.set_xticks([i + (0.5 if i > 9 else 0) for i in range(12)], [f"S{i}" for i in range(1, 13)])
    ax.axvline(9.75, color="#c2c2c2", lw=0.8)
    ax.text(0, -0.95, "Able-bodied", fontsize=7.5, color=MUTED, ha="left")
    ax.text(10.0, 0.62, "Amputee", fontsize=7.5, color=MUTED, ha="left")
    ax.set_ylabel("Median R² across joints")
    ax.tick_params(axis="x", length=0)
    h = [Line2D([], [], marker="o", ls="", color="#555555", ms=6.5), Line2D([], [], marker="v", ls="", mfc="white", mec="#555555", mew=1.2, ms=6.5)]
    ax.legend(h, ["Trained on own data", "Trained on the other eleven participants"], loc="lower center", bbox_to_anchor=(0.42, 0.0), labelspacing=0.4)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.975, bottom=0.095)
    save(fig, out, "fig5_transfer")


def training(curves, out):
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.5), sharey=True)
    for ax, key, title, col in ((axs[0], "capcnn|cnn-x1", "CNN ×1.0, all sensors", CNN),
                                (axs[1], "emgcnn|cnn-x0.5", "CNN ×0.5, sEMG only", SEMG)):
        R, x = curves[key], range(1, 13)
        for r in R:
            ax.plot(x, r, color=col, lw=0.5, alpha=0.3)
        ax.plot(x, [median(r[e] for r in R) for e in range(12)], color=INK, lw=1.8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(title, loc="left")
        ax.set_xticks([1, 4, 8, 12])
        ax.set_xlabel("Epoch")
    axs[0].set_ylabel("Validation R²")
    axs[0].legend([Line2D([], [], color=INK, lw=1.8), Line2D([], [], color="#888888", lw=0.7)], ["Median", "Each of 36 runs"], loc="lower right")
    fig.subplots_adjust(left=0.095, right=0.985, top=0.91, bottom=0.17, wspace=0.08)
    save(fig, out, "figA1_training")


def main():
    global FORMAT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=HERE.parent / "results" / "uni" / "summary.json")
    ap.add_argument("--data", type=Path, default=HERE / "figure_data.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", choices=("pdf", "png"), default="pdf")
    a = ap.parse_args()
    FORMAT = a.format
    F = json.loads(a.summary.read_text(encoding="utf-8"))["factors"]
    X = json.loads(a.data.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    protocol(X["scores"], a.out)
    sensors(F, X["scores"], a.out)
    frontier(F, X["scores"], a.out)
    transfer(F, a.out)
    training(X["curves"], a.out)


if __name__ == "__main__":
    main()
