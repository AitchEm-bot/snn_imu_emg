#!/usr/bin/env python
"""The one figure: accuracy, energy and latency for the SNN and the CNN together.

    python scripts/06b_energy_latency_figure.py

Reads results/energy_latency.json (written by scripts/06) and renders
results/figures/snn_vs_cnn_accuracy_energy_latency.png. It invents nothing: every
value plotted is read from that file, so the figure cannot drift from the numbers.

Three panels, because the three quantities are on three different axes and putting
any two of them on one pair of axes would be a lie:

  A  accuracy-energy plane, with the +/-0.02 R^2 fairness gate drawn as a band.
     Points inside the band are the only ones whose energy ratio is reportable;
     the rest are drawn in the de-emphasis gray and marked WITHHELD.
  B  ALGORITHMIC latency -- hardware-independent, the number that would transfer
     to real silicon. The two bars are the same length. That is the result.
  C  SOFTWARE WALL-CLOCK -- what this CPU did, on a loaded machine. Never the same
     axis as B, never added to it, and never called hardware latency.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402
from matplotlib.patches import PathPatch                     # noqa: E402
from matplotlib.path import Path as MplPath                  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# --- palette -----------------------------------------------------------------
# Validated with the dataviz validator (light surface #fcfcfb, all-pairs):
# categorical slots 1 and 2 pass every gate -- lightness band, chroma floor,
# CVD separation (worst dE 24.7 protan), normal-vision floor (33.6), contrast.
# GRAY IS NOT A THIRD CATEGORICAL SLOT: it is the de-emphasis role of the
# emphasis form, and it always carries a WITHHELD text label as well, so nothing
# here depends on colour alone.
SURFACE = "#fcfcfb"
SNN_C = "#2a78d6"        # slot 1, blue    -- the SNN
CNN_C = "#eb6834"        # slot 2, orange  -- CNN, accuracy-matched (reportable)
MUTED = "#898781"        # de-emphasis     -- CNN, gate withheld
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def _fonts() -> None:
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    stack = [n for n in ("Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans")
             if n in have] or ["DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = stack


def _chrome(ax, *, xgrid=False, ygrid=False) -> None:
    """Recessive hairline chrome. Solid, never dashed."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelcolor=INK2, length=0, labelsize=8.5)
    if xgrid:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=1.0, linestyle="-")
    if ygrid:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=1.0, linestyle="-")


def _rounded_bar(ax, y, width, height, color, radius_px=4.0):
    """Horizontal bar, square at the baseline, rounded at the data end.

    The radius is specified in pixels and converted per-axis, so the corner is
    the same visual size regardless of the data ranges.
    """
    inv = ax.transData.inverted()
    x0, y0 = inv.transform((0.0, 0.0))
    x1, y1 = inv.transform((radius_px, radius_px))
    rx, ry = min(abs(x1 - x0), width / 2.0), min(abs(y1 - y0), height / 2.0)

    lo, hi = y - height / 2.0, y + height / 2.0
    verts = [(0.0, lo), (width - rx, lo), (width, lo), (width, lo + ry),
             (width, hi - ry), (width, hi), (width - rx, hi), (0.0, hi), (0.0, lo)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
             MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none",
                           zorder=3))


TABLE_COLUMNS = [
    "model", "n_parameters", "test_mean_r2_active_dofs", "r2_gap_to_snn",
    "inside_fairness_gate", "ops_per_prediction", "ops_type",
    "energy_nj_per_prediction_45nm", "n_predictions_energy_counted",
    "energy_ratio_cnn_over_snn", "ratio_status",
    "algorithmic_latency_ms", "wall_clock_ms_per_sample_median",
    "wall_clock_p90_ms", "n_samples_timed", "note",
]


def _write_table(path: Path, data: dict) -> None:
    """The same numbers as the figure, in one machine-readable table.

    The fairness gate is a COLUMN, not a footnote: every row says whether its
    energy ratio is reportable and, when it is not, why. A withheld ratio is
    still printed -- withholding it entirely invites a reader to divide the two
    energy columns themselves and lose the caveat -- but it is labelled WITHHELD
    and must never be quoted as a result.
    """
    import csv

    snn, lat, gate = data["snn"], data["latency"]["comparison"], data["fairness_gate"]
    snn_r2 = float(snn["mean_r2_active_dofs"])
    n_pred = int(snn["n_predictions_counted"])
    max_gap = float(gate["max_r2_gap"])
    snn_params = None
    train = path.parents[1] / "snn_training.json"
    if train.exists():
        snn_params = json.loads(train.read_text(encoding="utf-8")).get("n_parameters")

    rows = [{
        "model": "multi-rate SNN",
        "n_parameters": snn_params,
        "test_mean_r2_active_dofs": round(snn_r2, 4),
        "r2_gap_to_snn": 0.0,
        "inside_fairness_gate": "reference",
        "ops_per_prediction": round(snn["total_synops_per_prediction"], 1),
        "ops_type": (f"SynOps (hidden {snn['hidden_synops_per_prediction']:,.0f} + "
                     f"encoder {snn['encoder_synops_per_prediction']:,.0f}) "
                     f"+ {snn['neuron_updates_per_prediction']:,.0f} neuron updates"),
        "energy_nj_per_prediction_45nm":
            round(snn["energy_pj_per_prediction_45nm"] / 1000.0, 1),
        "n_predictions_energy_counted": n_pred,
        "energy_ratio_cnn_over_snn": "",
        "ratio_status": "reference",
        "algorithmic_latency_ms": lat["snn"]["algorithmic_ms"],
        "wall_clock_ms_per_sample_median":
            round(lat["snn"]["wall_clock_ms_per_sample_median"], 3),
        "wall_clock_p90_ms": round(lat["snn"]["wall_clock_p90_ms"], 3),
        "n_samples_timed": lat["snn"]["n_samples_timed"],
        "note": (f"energy ESTIMATED (45 nm datapath, Horowitz 2014), not hardware-"
                 f"measured; counted over n_predictions={n_pred} = the entire test "
                 f"split. Loihi anchor "
                 f"{snn['energy_pj_per_prediction_loihi1'] / 1000:,.0f} nJ is never a "
                 f"ratio numerator."),
    }]

    for c in sorted(data["comparisons"], key=lambda c: float(c["cnn_width"])):
        key = c["cnn_width"]
        cnn = data["cnn"][key]
        w = lat["cnn"]["per_width"].get(key, {})
        ratio = (c["energy_ratio_cnn_over_snn"] if c["fair"]
                 else c["ratio_if_accuracy_were_matched"])
        rows.append({
            "model": f"CNN x{key}",
            "n_parameters": cnn.get("n_parameters"),
            "test_mean_r2_active_dofs": round(c["cnn_r2"], 4),
            "r2_gap_to_snn": round(c["r2_gap"], 4),
            "inside_fairness_gate": "yes" if c["fair"] else "no",
            "ops_per_prediction": round(cnn["macs_per_prediction"], 1),
            "ops_type": "MACs",
            "energy_nj_per_prediction_45nm": round(c["cnn_energy_pj_45nm"] / 1000.0, 1),
            "n_predictions_energy_counted": "n/a (MACs are data-independent)",
            "energy_ratio_cnn_over_snn": round(ratio, 3) if ratio else "",
            "ratio_status": "REPORTABLE" if c["fair"] else "WITHHELD",
            "algorithmic_latency_ms": lat["cnn"]["algorithmic_ms"],
            "wall_clock_ms_per_sample_median":
                round(w["wall_clock_ms_per_sample_median"], 3) if w else "",
            "wall_clock_p90_ms": round(w["wall_clock_p90_ms"], 3) if w else "",
            "n_samples_timed": w.get("n_samples_timed", "") if w else "",
            "note": ("accuracy-matched: |dR2| <= %.2f, ratio reportable" % max_gap
                     if c["fair"] else c["why_withheld"]),
        })

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--table", type=Path, default=None)
    args = ap.parse_args()

    data = json.loads((args.results / "energy_latency.json").read_text(encoding="utf-8"))
    snn, comps = data["snn"], data["comparisons"]
    lat = data["latency"]["comparison"]
    gate = data["fairness_gate"]

    snn_r2 = float(snn["mean_r2_active_dofs"])
    snn_nj = float(snn["energy_pj_per_prediction_45nm"]) / 1000.0
    n_pred = int(snn["n_predictions_counted"])
    max_gap = float(gate["max_r2_gap"])

    fair = sorted((c for c in comps if c["fair"]), key=lambda c: float(c["cnn_width"]))
    unfair = sorted((c for c in comps if not c["fair"]), key=lambda c: float(c["cnn_width"]))
    headline = min(fair, key=lambda c: c["r2_gap"]) if fair else None

    _fonts()
    fig = plt.figure(figsize=(12.6, 5.9), dpi=220, facecolor=SURFACE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 1.0, 1.0],
                          left=0.055, right=0.978, top=0.815, bottom=0.290, wspace=0.40)

    # ------------------------------------------------------- A: accuracy-energy
    ax = fig.add_subplot(gs[0, 0])
    _chrome(ax, ygrid=True)
    ax.set_xscale("log")

    ax.axhspan(snn_r2 - max_gap, snn_r2 + max_gap, color=GRID, alpha=0.75, zorder=0,
               linewidth=0)
    ax.axhline(snn_r2, color=AXIS, linewidth=1.0, zorder=1)

    ring = dict(markeredgecolor=SURFACE, markeredgewidth=2.0)
    for c in unfair:
        ax.plot(c["cnn_energy_pj_45nm"] / 1000.0, c["cnn_r2"], "o", ms=9,
                color=MUTED, zorder=4, **ring)
    for c in fair:
        ax.plot(c["cnn_energy_pj_45nm"] / 1000.0, c["cnn_r2"], "o", ms=10,
                color=CNN_C, zorder=5, **ring)
    ax.plot(snn_nj, snn_r2, "o", ms=13, color=SNN_C, zorder=6, **ring)

    if headline:
        hx = headline["cnn_energy_pj_45nm"] / 1000.0
        ymid = 0.7975
        ax.annotate("", xy=(hx, ymid), xytext=(snn_nj, ymid),
                    arrowprops=dict(arrowstyle="<->", color=INK2, linewidth=1.2,
                                    shrinkA=0, shrinkB=0), zorder=6)
        ax.text(snn_nj, ymid - 0.0035,
                f"{headline['energy_ratio_cnn_over_snn']:.2f}x lower estimated energy\n"
                f"at matched accuracy (R$^2$ gap {headline['r2_gap']:.4f})",
                ha="left", va="top", fontsize=8.6, color=INK, linespacing=1.4)

    # Direct labels are SPARING: the two points the story is about carry their
    # energy value, everything else carries only its width tag. Every number is
    # in results/tables/snn_vs_cnn_summary.csv and in energy_latency.json.
    ax.annotate(f"SNN  {snn_nj:,.0f} nJ", xy=(snn_nj, snn_r2), xytext=(9, 8),
                textcoords="offset points", fontsize=9.2, color=INK, weight="bold")
    # Secondary points sit above their own marker so no label can be mistaken
    # for a neighbour's; only the two story points carry a value.
    labels = {"0.35": ("x0.35", 0, 11, "center"),
              "0.15": ("x0.15", 0, 11, "center"),
              "0.5": ("x0.5", 0, 11, "center"),
              "1": ("x1", 0, 11, "center"),
              "2": ("x2", 0, 11, "center")}
    for c in comps:
        key = c["cnn_width"]
        if key == "0.25":
            text = f"CNN x0.25  {c['cnn_energy_pj_45nm'] / 1000:,.0f} nJ"
            dx, dy, ha, bold = 9, 6, "left", "bold"
        else:
            text, dx, dy, ha = labels.get(key, (f"x{key}", 9, -4, "left"))
            bold = "normal"
        ax.annotate(text, xy=(c["cnn_energy_pj_45nm"] / 1000.0, c["cnn_r2"]),
                    xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=8.6 if bold == "bold" else 8.2,
                    color=INK if c["fair"] else INK2, weight=bold)

    ax.text(0.014, snn_r2 - max_gap + 0.0015, f"fairness gate  +/-{max_gap} R$^2$",
            transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=8.0, color=INK2)

    ax.set_xlim(1.05e3, 5.2e5)
    ax.set_ylim(0.752, 0.884)
    ax.set_xlabel("estimated energy  (nJ per prediction, 45 nm, log scale)",
                  fontsize=9, color=INK2)
    ax.set_ylabel("test mean R$^2$  (18 DOF)", fontsize=9, color=INK2)
    ax.set_title("A   Accuracy vs estimated energy", fontsize=10.5, color=INK,
                 loc="left", pad=10, weight="bold")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=8, color=SNN_C, mec=SURFACE, mew=1.6,
               label="multi-rate SNN"),
        Line2D([], [], marker="o", ls="", ms=8, color=CNN_C, mec=SURFACE, mew=1.6,
               label="CNN, inside gate (ratio reportable)"),
        Line2D([], [], marker="o", ls="", ms=8, color=MUTED, mec=SURFACE, mew=1.6,
               label="CNN, outside gate (ratio withheld)"),
    ], loc="lower right", frameon=False, fontsize=8.3, labelcolor=INK2,
        handletextpad=0.5, borderpad=0.6)

    # ---------------------------------------------------- B: algorithmic latency
    axb = fig.add_subplot(gs[0, 1])
    _chrome(axb, xgrid=True)
    rows = [("multi-rate SNN", lat["snn"]["algorithmic_ms"], SNN_C),
            (f"CNN x{headline['cnn_width']}" if headline else "CNN",
             lat["cnn"]["algorithmic_ms"], CNN_C)]
    axb.set_ylim(-0.72, len(rows) - 0.28)
    axb.set_xlim(0, max(r[1] for r in rows) * 1.42)
    axb.invert_yaxis()
    axb.set_yticks(range(len(rows)))
    axb.set_yticklabels([r[0] for r in rows], fontsize=9, color=INK)
    for i, (_, val, colour) in enumerate(rows):
        _rounded_bar(axb, i, val, 0.11, colour)
        axb.text(val + axb.get_xlim()[1] * 0.030, i, f"{val:.1f} ms", va="center",
                 fontsize=9.5, color=INK, weight="bold")
    axb.set_xlabel("ms of signal before a prediction exists", fontsize=9, color=INK2)
    axb.set_title("B   Algorithmic latency", fontsize=10.5, color=INK, loc="left",
                  pad=10, weight="bold")
    axb.text(0.0, -0.215, "EQUAL, and that is the finding. Both models wait the\n"
                         "same 200 ms window: the SNN's 222 ticks span it, the\n"
                         "CNN buffers it. Claim C3 is NOT supported on this axis.",
             transform=axb.transAxes, fontsize=8.2, color=INK2, va="top",
             linespacing=1.55)

    # ------------------------------------------------------- C: wall clock (log)
    axc = fig.add_subplot(gs[0, 2])
    _chrome(axc, xgrid=True)
    axc.set_xscale("log")
    cnn_w = lat["cnn"]["per_width"][headline["cnn_width"]] if headline else None
    pts = [("multi-rate SNN", lat["snn"]["wall_clock_ms_per_sample_median"],
            lat["snn"]["wall_clock_p90_ms"], SNN_C)]
    if cnn_w:
        pts.append((f"CNN x{headline['cnn_width']}",
                    cnn_w["wall_clock_ms_per_sample_median"],
                    cnn_w["wall_clock_p90_ms"], CNN_C))
    axc.set_ylim(-0.72, len(pts) - 0.28)
    axc.set_xlim(0.16, 1500)
    axc.invert_yaxis()
    axc.set_yticks(range(len(pts)))
    axc.set_yticklabels([p[0] for p in pts], fontsize=9, color=INK)
    for i, (_, med, p90, colour) in enumerate(pts):
        axc.plot([med, p90], [i, i], color=colour, linewidth=2.0,
                 solid_capstyle="round", zorder=3)
        axc.plot(p90, i, "o", ms=8, color=colour, alpha=0.45,
                 markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=4)
        axc.plot(med, i, "o", ms=11, color=colour, markeredgecolor=SURFACE,
                 markeredgewidth=2.0, zorder=5)
        axc.annotate(f"{med:.2f} ms", xy=(p90, i), xytext=(13, 0),
                     textcoords="offset points", ha="left", va="center",
                     fontsize=9.2, color=INK, weight="bold")
    axc.set_xlabel("ms per sample: median dot, p90 tail  (log scale)",
                   fontsize=9, color=INK2)
    axc.set_title("C   Software wall clock, CPU", fontsize=10.5, color=INK, loc="left",
                  pad=10, weight="bold")
    axc.text(0.0, -0.215, "NOT hardware latency, never added to B.\n"
                          "The SNN figure times a Python simulation\n"
                          "of Loihi. Machine loaded; both timed on it.",
             transform=axc.transAxes, fontsize=8.2, color=INK2, va="top",
             linespacing=1.55)

    # ------------------------------------------------------------------ chrome
    fig.text(0.055, 0.955, "Multi-rate SNN vs CNN baseline  -  accuracy, energy, latency",
             fontsize=13.5, color=INK, weight="bold", ha="left", va="top")
    fig.text(0.055, 0.902, "NinaPro DB8, subject 1, acquisitions 1-3.  "
                           "Held out by repetition (reps 9-10).  One subject, n=1.",
             fontsize=9, color=INK2, ha="left", va="top")
    fig.text(0.055, 0.028,
             f"ENERGY IS ESTIMATED, NOT HARDWARE-MEASURED: operation counts x published "
             f"per-op constants (Horowitz 2014), 45 nm datapath-only for BOTH models, "
             f"memory and routing excluded.  n_predictions = {n_pred} (the entire test "
             f"split).\nLATENCY B is algorithmic; LATENCY C is software wall-clock on a "
             f"loaded CPU, not hardware latency.  Accuracy on both sides is read from the "
             f"training runs over the full test set and is not re-measured here.",
             fontsize=7.6, color=INK2, ha="left", va="bottom", linespacing=1.6)

    out = args.out or (args.results / "figures" /
                       "snn_vs_cnn_accuracy_energy_latency.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE, dpi=220)
    plt.close(fig)
    print(f"wrote {out}")

    table = args.table or (args.results / "tables" / "snn_vs_cnn_summary.csv")
    _write_table(table, data)
    print(f"wrote {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
