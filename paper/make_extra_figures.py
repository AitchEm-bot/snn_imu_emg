"""Draws the paper's result figures, as vector PDFs or as PNGs.

    python paper/make_extra_figures.py --out <folder>
    python paper/make_extra_figures.py --out <folder> --format png    # README copies

Uses the scores loaded by extra_scores.py. The figures of the first round are
drawn by make_figures.py. Trains and scores nothing.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

import make_figures as base
from extra_scores import ABLE, AMPUTEES, CNN_WIDTHS, EVERYONE, RIDGE, SNN_WIDTHS, energy, first_seed, named, score
from make_figures import CNN, GRID, INK, MUTED, SEMG, SNN, Line2D, plt

GREY = "#555555"
SETS = (("sEMG\nonly", "r1_emg"), ("sEMG +\naccel.", "r5_60_acc"), ("sEMG +\ngyro.", "r5_60_gyro"),
        ("sEMG +\nmagnet.", "r5_60_mag"), ("All\nsensors", "r1_all"), ("Inertial\nonly", "imu_60"))


def short(width):
    return width.replace("0.", ".")


def sensors(out):
    """CNN x0.5 with each sensor set, without and with calibration."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 3.3), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.2))
    for ax in (a, b):
        ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xticks(range(len(SETS)), [l for l, _ in SETS], fontsize=6.6)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, len(SETS) - 0.45)
    for i, (_, name) in enumerate(SETS):
        s, c = named(name, "0.5", "strict"), named(name, "0.5")
        pair = [[v[p] for p in ABLE] for v in (s, c)]
        a.plot([i - .15, i + .15], [mean(v) for v in pair], color=CNN, lw=1.1, zorder=2)
        for dx, v, face in ((-.15, pair[0], "white"), (.15, pair[1], CNN)):
            a.errorbar([i + dx], [mean(v)], yerr=stdev(v), fmt="o", ms=5, mfc=face, mec=CNN, mew=1.1, ecolor=CNN, elinewidth=0.8, zorder=3)
        for p, mark, off in ((11, "o", -.17), (12, "^", .17)):
            b.plot([i + off] * 2, [s[p], c[p]], color=CNN, lw=1.1, zorder=2)
            b.plot([i + off], [s[p]], mark, ms=5, mfc="white", mec=CNN, mew=1.1, zorder=3)
            b.plot([i + off], [c[p]], mark, ms=5, mfc=CNN, mec=CNN, mew=1.1, zorder=3)
    a.set_title("Able-bodied (mean ± SD)", loc="left")
    b.set_title("Amputee (each participant)", loc="left")
    a.set_ylabel("Median R² across joints")
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, ms=5), Line2D([], [], marker="o", ls="", mfc=GREY, mec=GREY, ms=5),
         Line2D([], [], marker="o", ls="", mfc=GREY, mec=GREY, ms=4), Line2D([], [], marker="^", ls="", mfc=GREY, mec=GREY, ms=5)]
    fig.legend(h, ["Without calibration", "With calibration", "S11 (right panel)", "S12 (right panel)"], ncol=4, loc="lower center",
               bbox_to_anchor=(0.53, 0.0), columnspacing=1.3, handletextpad=0.3, fontsize=7.2)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.93, bottom=0.21)
    base.save(fig, out, "fig2_sensors")


def frontier(out):
    """Accuracy against estimated energy for both networks and both sensor sets."""
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ax.grid(axis="y", color=GRID, lw=0.6)
    group = lambda s: mean(s[p] for p in ABLE)
    lines = (("cnn", "emg", CNN, "s", "-", None), ("cnn", "all", CNN, "s", "--", "white"),
             ("snn", "emg", SNN, "o", "-", None), ("snn", "all", SNN, "o", "--", "white"))
    for net, data, colour, mark, style, face in lines:
        widths = CNN_WIDTHS if net == "cnn" else SNN_WIDTHS
        x, y = [energy(net, data, w) for w in widths], [group(score(net, data, w)) for w in widths]
        ax.plot(x, y, marker=mark, ls=style, color=colour, lw=1.6, ms=5.5, mfc=face or colour, mec=colour, mew=1.1, zorder=3)
    ridge = mean(RIDGE["emg"]["calibrated"][str(p)] for p in ABLE)
    ax.plot([RIDGE["emg"]["nj"]], [ridge], "D", ms=5.5, color=MUTED, zorder=3)
    note = dict(fontsize=7.4, textcoords="offset points", zorder=6)
    ax.annotate("CNN, sEMG only", (energy("cnn", "emg", "0.25"), group(score("cnn", "emg", "0.25"))), (0, 7), ha="center", color=INK, **note)
    ax.annotate("CNN, all sensors", (energy("cnn", "all", "0.1"), group(score("cnn", "all", "0.1"))), (9, -9), color=INK, **note)
    ax.annotate("SNN, all sensors", (energy("snn", "all", "0.125"), group(score("snn", "all", "0.125"))), (-7, 6), ha="right", color=INK, **note)
    ax.annotate("SNN, sEMG only", (energy("snn", "emg", "0.06"), group(score("snn", "emg", "0.06"))), (-7, -3), ha="right", color=INK, **note)
    ax.annotate("Ridge regression,\nsEMG only", (RIDGE["emg"]["nj"], ridge), (8, -4), ha="left", color=INK, **note)
    ax.set_xscale("log")
    ax.set_xticks([10, 100, 1000, 10000, 100000], ["10", "100", "1,000", "10,000", "100,000"])
    ax.set_xlim(9, 100000)
    ax.set_ylim(0.31, 0.70)
    ax.set_xlabel("Estimated energy per prediction (nJ, log scale; not measured on hardware)")
    ax.set_ylabel("Median R² across joints")
    h = [Line2D([], [], color=c, marker=m, ls=s, mfc=f or c, mec=c, ms=5.5, lw=1.6) for _, _, c, m, s, f in lines]
    ax.legend(h, ["CNN, sEMG only", "CNN, all sensors", "SNN, sEMG only", "SNN, all sensors"], loc="lower right", labelspacing=0.35, handlelength=2.6)
    fig.subplots_adjust(left=0.1, right=0.965, top=0.985, bottom=0.12)
    base.save(fig, out, "fig3_frontier")


def calibration(out):
    """Every width of both networks, without and with calibration."""
    fig, axs = plt.subplots(2, 2, figsize=(5.8, 4.6), sharey="row", sharex="col", gridspec_kw=dict(hspace=0.14, wspace=0.06))
    for c, (data, title) in enumerate((("all", "All sensors"), ("emg", "sEMG only"))):
        models = [("cnn", w, CNN) for w in CNN_WIDTHS] + [("snn", w, SNN) for w in SNN_WIDTHS]
        for r in (0, 1):
            ax = axs[r, c]
            ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=0)
            ax.grid(axis="y", color=GRID, lw=0.6)
            for i, (net, w, col) in enumerate(models):
                x = i + (0.6 if net == "snn" else 0)
                s, k = score(net, data, w, "strict"), score(net, data, w)
                if r == 0:
                    pair = [[v[p] for p in ABLE] for v in (s, k)]
                    ax.plot([x - .16, x + .16], [mean(v) for v in pair], color=col, lw=1, zorder=2)
                    for dx, v, face in ((-.16, pair[0], "white"), (.16, pair[1], col)):
                        ax.errorbar([x + dx], [mean(v)], yerr=stdev(v), fmt="o", ms=3.8, mfc=face, mec=col, mew=1, ecolor=col, elinewidth=0.7, zorder=3)
                else:
                    for p, mark, off in ((11, "o", -.2), (12, "^", .2)):
                        low = -0.96                                   # scores below the axis are drawn at its foot
                        a, b = max(s[p], low), max(k[p], low)
                        ax.plot([x + off] * 2, [a, b], color=col, lw=0.9, zorder=2)
                        ax.plot([x + off], [a], mark if s[p] >= low else "v", ms=3.8, mfc="white" if s[p] >= low else INK, mec=col if s[p] >= low else INK, mew=1, zorder=3)
                        ax.plot([x + off], [b], mark, ms=3.8, mfc=col, mec=col, mew=1, zorder=3)
            if r == 0:
                ax.set_title(title, loc="left")
                ax.tick_params(axis="x", length=0)
            else:
                ax.set_ylim(-1.0, 0.75)
                ax.set_xticks([i + (0.6 if n == "snn" else 0) for i, (n, _, _) in enumerate(models)], [short(w) for _, w, _ in models], fontsize=6, rotation=60)
                ax.set_xlabel("Network width (× nominal)")
    axs[0, 0].set_ylabel("Median R² across joints\nAble-bodied (mean ± SD)")
    axs[1, 0].set_ylabel("Median R² across joints\nAmputee (each participant)")
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, ms=5), Line2D([], [], marker="o", ls="", mfc=GREY, mec=GREY, ms=5),
         Line2D([], [], color=CNN, lw=2), Line2D([], [], color=SNN, lw=2), Line2D([], [], marker="o", ls="", mfc=GREY, mec=GREY, ms=4),
         Line2D([], [], marker="^", ls="", mfc=GREY, mec=GREY, ms=5), Line2D([], [], marker="v", ls="", mfc=INK, mec=INK, ms=5)]
    fig.legend(h, ["Without calibration", "With calibration", "CNN", "SNN", "S11 (lower panels)", "S12 (lower panels)", "Below the axis"],
               ncol=4, loc="lower center", bbox_to_anchor=(0.53, 0.0), columnspacing=1.3, handletextpad=0.4, fontsize=7)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.955, bottom=0.215)
    base.save(fig, out, "figS1_calibration")


def budget(out):
    """Accuracy at each width after 12, 60 and 150 epochs."""
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.9), sharey=True, gridspec_kw=dict(wspace=0.06))
    group = lambda s: mean(s[p] for p in ABLE)
    for ax, data, title in zip(axs, ("emg", "all"), ("sEMG only", "All sensors")):
        ax.grid(axis="y", color=GRID, lw=0.6)
        for net, epochs, col, mark, style, face in (("cnn", 12, "#9a9a9a", "s", ":", "white"), ("cnn", 60, CNN, "s", "-", CNN), ("cnn", 150, CNN, "s", "--", "white"),
                                                    ("snn", 60, SNN, "o", "-", SNN), ("snn", 150, SNN, "o", "--", "white")):
            widths = [w for w in (CNN_WIDTHS if net == "cnn" else SNN_WIDTHS) if not (epochs == 12 and w == "0.03") and not (net == "snn" and epochs == 150 and w == "1.0")]
            ax.plot([CNN_WIDTHS.index(w) for w in widths], [group(score(net, data, w, epochs=epochs)) for w in widths], marker=mark, ls=style, color=col, lw=1.4, ms=4.5, mfc=face, mec=col, mew=1)
        ax.set_title(title, loc="left")
        ax.set_xticks(range(len(CNN_WIDTHS)), [short(w) for w in CNN_WIDTHS])
        ax.set_xlabel("Network width (× nominal)")
    axs[0].set_ylabel("Median R² across joints")
    h = [Line2D([], [], color=c, marker=m, ls=s, mfc=f, mec=c, ms=4.5, lw=1.4) for c, m, s, f in
         ((CNN, "s", "-", CNN), (SNN, "o", "-", SNN), (CNN, "s", "--", "white"), (SNN, "o", "--", "white"), ("#9a9a9a", "s", ":", "white"))]
    fig.legend(h, ["CNN, 60 epochs", "SNN, 60 epochs", "CNN, 150 epochs", "SNN, 150 epochs", "CNN, 12 epochs"], ncol=3, loc="lower center",
               bbox_to_anchor=(0.53, 0.0), columnspacing=1.4, fontsize=7.2, handlelength=2.6)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.925, bottom=0.29)
    base.save(fig, out, "figS2_budget")


def transfer(out):
    """Models trained on other people against each person's own model, sEMG only."""
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.8), sharey=True, gridspec_kw=dict(wspace=0.05))
    for ax, own, other, col, title in ((axs[0], ("r1_emg", "0.5"), ("cnn_transfer_emg", "0.5"), CNN, "CNN ×0.5, sEMG only"),
                                       (axs[1], ("r2_snn_w0.25", "0.25"), ("snn_transfer_emg_w0.25", "0.25"), SNN, "SNN ×0.25, sEMG only")):
        a, b = first_seed(*own), first_seed(*other)
        ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for i, p in enumerate(EVERYONE):
            x = i + (0.6 if p in AMPUTEES else 0)
            ax.plot([x, x], [a[p], b[p]], color=col, lw=1.2)
            ax.plot([x], [a[p]], "o", ms=5, color=col, zorder=3)
            ax.plot([x], [b[p]], "v", ms=5, mfc="white", mec=col, mew=1.1, zorder=3)
        ax.axvline(9.8, color="#c2c2c2", lw=0.8)
        ax.set_xticks([i + (0.6 if i > 9 else 0) for i in range(12)], [f"S{p}" for p in EVERYONE], fontsize=6.3)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left")
    axs[0].set_ylabel("Median R² across joints")
    h = [Line2D([], [], marker="o", ls="", color=GREY, ms=5), Line2D([], [], marker="v", ls="", mfc="white", mec=GREY, mew=1.1, ms=5)]
    fig.legend(h, ["Trained on own data", "Trained on the other eleven participants"], ncol=2, loc="lower center", bbox_to_anchor=(0.53, 0.0), fontsize=7.2)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.915, bottom=0.18)
    base.save(fig, out, "figS3_transfer")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", choices=("pdf", "png"), default="pdf")
    a = ap.parse_args()
    base.FORMAT = a.format
    a.out.mkdir(parents=True, exist_ok=True)
    for draw in (sensors, frontier, calibration, budget, transfer):
        draw(a.out)


if __name__ == "__main__":
    main()
