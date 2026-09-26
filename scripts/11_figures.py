#!/usr/bin/env python
"""The pre-registered figures, drawn from summary.json and nothing else.

    python scripts/11_figures.py --summary results/uni/summary.json

One figure per factor of the research question (VALIDATION.md section 0),
DECLARED BEFORE THE CAMPAIGN RAN so figure design cannot chase the numbers,
and drawn only from scripts/10's summary.json so every plotted value is one
the pre-registered reductions already produced:

    fig1_protocol.png       V1     the three protocol levels per model
    fig2_architecture.png   V2 V3  energy-accuracy plane per subject, gate shaded
    fig3_sensors.png        V4     sensor arm minus full-sensor CNN, same width
    fig4_encoding.png       V5     C1 arms on the accuracy-energy plane
    fig5_training_data.png  V6     LOSO zero-shot vs the subject's own SNN
    fig6_architecture_emg.png V7   the same plane again, on EMG-only inputs
    fig7_capacity_frontier.png V8  both architectures' frontiers, one plane

figures_manifest.json records the sha256 of the summary.json every figure was
drawn from, and each PNG carries the same hash in its footer -- an edited or
stale chart is detectable, not deniable. To audit a chart: regenerate it from
summary.json and compare; a chart that cannot be regenerated is not evidence.

Factors that have not run are listed as skipped, never invented. A variant
whose protocols mismatch is withheld here exactly as scripts/10 withholds it.
Every energy axis is labelled ESTIMATED (published per-operation constants,
configs/energy.yaml -- no hardware was measured). Amputees (S11, S12) are
drawn separately, never pooled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AMPUTEE_SUBJECTS = {11, 12}
GROUPS = ("able-bodied", "amputee")
GCOLOR = {"able-bodied": "tab:blue", "amputee": "tab:red"}
ENERGY_LABEL = "estimated energy / prediction (nJ, 45 nm constants) -- NOT hardware-measured"


def _group_of(subject: int) -> str:
    return "amputee" if subject in AMPUTEE_SUBJECTS else "able-bodied"


def _nj(pj):
    return None if pj is None else pj / 1000.0


def _stamp(fig, sha):
    fig.text(0.01, 0.005,
             f"drawn from summary.json sha256 {sha[:12]}  |  energy estimated, "
             f"not hardware-measured  |  seeds averaged within subject first",
             fontsize=6.5, color="0.45")


def _save(fig, path, sha, dpi):
    import matplotlib.pyplot as plt
    _stamp(fig, sha)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ figures
def fig_protocol(f, metric, path, sha, dpi):
    """V1: within-session / strict / calibrated per model, groups apart."""
    import matplotlib.pyplot as plt
    io = (f.get("variants") or {}).get("io")
    if not io:
        return False, "no inputs-only variant in summary"
    if io.get("mismatches"):
        return False, "withheld: protocol mismatch (see summary.json)"
    rows = io.get("rows") or {}
    if not rows:
        return False, "no rows"
    subjects = io.get("subjects") or []
    levels = [("within_session_val", "within-session*"),
              ("strict", "strict"), ("calibrated", "calibrated")]
    models = sorted(rows, key=lambda m: (m != "snn", m))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharey=True)
    for ax, g in zip(axes, GROUPS):
        drew = False
        for i, m in enumerate(models):
            xs, ys, es = [], [], []
            for x, (key, _) in enumerate(levels):
                stt = (rows[m].get(key) or {}).get(g)
                if stt and stt.get("mean") is not None:
                    xs.append(x)
                    ys.append(stt["mean"])
                    es.append(stt.get("sd") or 0.0)
            if not xs:
                continue
            drew = True
            if m == "snn":
                ax.errorbar(xs, ys, yerr=es, marker="*", ms=12, lw=2,
                            color="tab:green", label="snn", zorder=3, capsize=2)
            else:
                shade = str(0.15 + 0.6 * i / max(len(models) - 1, 1))
                ax.errorbar(xs, ys, yerr=es, marker="o", ms=3.5, lw=1,
                            color=shade, label=m, capsize=2)
        n = sum(1 for s in subjects if _group_of(int(s)) == g)
        ax.set_title(f"{g} (n={n})")
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([lbl for _, lbl in levels])
        ax.axhline(0, color="0.85", lw=0.8)
        ax.grid(axis="y", color="0.92")
        if not drew:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color="0.5")
    axes[0].set_ylabel(f"{metric} (R$^2$)")
    axes[1].legend(fontsize=6, ncols=2, loc="lower right")
    fig.suptitle("V1  evaluation protocol & calibration -- calibrated INPUTS-ONLY headline")
    fig.text(0.01, 0.03, "* best val R2 at training time (early-stopping selected); "
                         "contrast only, never used for matching", fontsize=6.5, color="0.45")
    _save(fig, path, sha, dpi)
    return True, ""


def fig_architecture(f, metric, path, sha, dpi, suptitle=None):
    """V2 V3: per subject, CNN widths and the SNN on the energy-accuracy plane,
    the +/-gate band shaded around the SNN score."""
    import matplotlib.pyplot as plt
    subs = f.get("subjects") or {}
    if not subs:
        return False, "no subjects"
    gate = f.get("gate", 0.02)
    keys = sorted(subs, key=lambda k: int(k))
    ncols = min(4, max(1, len(keys)))
    nrows = math.ceil(len(keys) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.8 * nrows),
                             squeeze=False)
    flat = list(axes.flat)
    for ax in flat[len(keys):]:
        ax.set_visible(False)
    for ax, k in zip(flat, keys):
        e = subs[k]
        s = int(k)
        g = _group_of(s)
        pts = [(r["energy_pj"], r["score"], r["width"]) for r in (e.get("rows") or [])
               if r.get("energy_pj") is not None and r.get("score") is not None]
        pts.sort()
        if pts:
            ax.plot([_nj(p[0]) for p in pts], [p[1] for p in pts], "-o",
                    color="0.55", ms=3.5, lw=1)
            for pj, sc, w in pts:
                ax.annotate(f"x{w}", (_nj(pj), sc), fontsize=5.5, color="0.4",
                            textcoords="offset points", xytext=(2, 3))
        if e.get("snn_score") is not None:
            ax.axhspan(e["snn_score"] - gate, e["snn_score"] + gate,
                       color=GCOLOR[g], alpha=0.13, lw=0)
            if e.get("snn_energy_pj") is not None:
                ax.plot([_nj(e["snn_energy_pj"])], [e["snn_score"]], "*",
                        ms=13, color=GCOLOR[g], zorder=3)
        v = e.get("verdict") or {}
        tag = (f"matched x{v['width']}  {v['ratio']:.2f}x" if v.get("matched")
               else "bracket -- no ratio")
        ax.set_title(f"S{s} ({g})   {tag}", fontsize=7.5)
        ax.set_xscale("log")
        ax.grid(color="0.93")
        ax.tick_params(labelsize=6.5)
    fig.supxlabel(ENERGY_LABEL, fontsize=8)
    fig.supylabel(f"{metric} (R$^2$)", fontsize=8)
    fig.suptitle(suptitle or (f"V2 V3  architecture: spiking (star) vs conventional "
                              f"widths -- gate |d| <= {gate}, band shaded"), fontsize=10)
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.96))
    _save(fig, path, sha, dpi)
    return True, ""


def fig_sensors(f, metric, path, sha, dpi):
    """V4: each arm-and-width's delta against the full-sensor CNN, groups apart."""
    import matplotlib.pyplot as plt
    table = (f.get("variants") or {}).get("io") or {}
    items = []
    for arm in sorted(table):
        for w in sorted(table[arm], key=float):
            cell = table[arm][w]
            if cell.get("delta"):
                items.append((f"{arm} x{w}", cell["delta"]))
    if not items:
        return False, "no arm/width cells with deltas"
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(items) + 1.8))
    height = 0.36
    for gi, g in enumerate(GROUPS):
        ys, vals, errs = [], [], []
        for i, (_, delta) in enumerate(items):
            stt = delta.get(g)
            if stt and stt.get("mean") is not None:
                ys.append(i + (gi - 0.5) * height)
                vals.append(stt["mean"])
                errs.append(stt.get("sd") or 0.0)
        if ys:
            ax.barh(ys, vals, xerr=errs, height=height, color=GCOLOR[g],
                    alpha=0.85, label=g, capsize=2)
    ax.axvline(0, color="0.3", lw=1)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lbl for lbl, _ in items], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"delta {metric} vs full-sensor CNN at the same width")
    ax.legend(fontsize=7)
    ax.grid(axis="x", color="0.92")
    fig.suptitle("V4  sensor set -- calibrated inputs-only, amputees never pooled")
    _save(fig, path, sha, dpi)
    return True, ""


def fig_encoding(f, metric, path, sha, dpi):
    """V5: the C1 arms on the accuracy-energy plane, multi-rate arm starred."""
    import matplotlib.pyplot as plt
    arms = f.get("arms") or {}
    if not arms:
        return False, "no arms"
    ref = f.get("reference_arm")
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    drew = False
    for arm in sorted(arms):
        row = arms[arm]
        for g in GROUPS:
            a = (row.get("io") or {}).get(g)
            e = (row.get("energy_pj") or {}).get(g)
            if not a or not e or a.get("mean") is None or e.get("mean") is None:
                continue
            drew = True
            marker = "*" if arm == ref else ("o" if g == "able-bodied" else "s")
            ax.errorbar([_nj(e["mean"])], [a["mean"]],
                        xerr=[_nj(e.get("sd")) or 0.0], yerr=[a.get("sd") or 0.0],
                        marker=marker, ms=12 if arm == ref else 7,
                        color=GCOLOR[g], capsize=3, lw=1)
            ax.annotate(f"{arm} ({g})", (_nj(e["mean"]), a["mean"]),
                        fontsize=7, textcoords="offset points", xytext=(6, 4))
    if not drew:
        return False, "no plottable arm stats"
    ax.set_xscale("log")
    ax.set_xlabel(ENERGY_LABEL, fontsize=8)
    ax.set_ylabel(f"{metric} (R$^2$), calibrated inputs-only")
    ax.grid(color="0.93")
    fig.suptitle(f"V5  temporal encoding / clock -- reference arm {ref} (star)")
    _save(fig, path, sha, dpi)
    return True, ""


def fig_training_data(f, metric, path, sha, dpi):
    """V6: per subject, own per-subject SNN vs the LOSO zero-shot SNN."""
    import matplotlib.pyplot as plt
    blk = (f.get("variants") or {}).get("io") or {}
    per = blk.get("per_subject") or {}
    keys = [k for k in sorted(per, key=int)
            if per[k].get("loso") is not None]
    if not keys:
        return False, "no per-subject LOSO scores"
    fig, ax = plt.subplots(figsize=(max(5.0, 0.7 * len(keys) + 2), 4.2))
    for i, k in enumerate(keys):
        p = per[k]
        g = _group_of(int(k))
        if p.get("own") is not None:
            ax.plot([i, i], [p["own"], p["loso"]], color=GCOLOR[g], lw=1, alpha=0.6)
            ax.plot([i], [p["own"]], "o", color=GCOLOR[g], ms=7)
        ax.plot([i], [p["loso"]], "^", color=GCOLOR[g], ms=7)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"S{k}" for k in keys])
    ax.set_ylabel(f"{metric} (R$^2$), calibrated inputs-only")
    ax.grid(axis="y", color="0.93")
    proxy = [plt.Line2D([], [], marker="o", ls="", color="0.3", label="own per-subject SNN"),
             plt.Line2D([], [], marker="^", ls="", color="0.3", label="LOSO zero-shot SNN")]
    ax.legend(handles=proxy, fontsize=7)
    fig.suptitle("V6  training data -- leave-one-subject-out zero-shot vs own SNN")
    _save(fig, path, sha, dpi)
    return True, ""


def fig_architecture_emg(f, metric, path, sha, dpi):
    """V7: the same energy-accuracy plane, EMG-only inputs. Same code as V2/V3
    deliberately -- but NOT the same title: an EMG-only panel captioned
    "V2 V3" would be read as the full-sensor result."""
    gate = f.get("gate", 0.02)
    return fig_architecture(f, metric, path, sha, dpi, suptitle=(
        f"V7  architecture x sensor set: EMG-ONLY inputs -- spiking (star) vs "
        f"conventional widths, gate |d| <= {gate}"))


def fig_capacity(f, metric, path, sha, dpi):
    """V8: both architectures' accuracy-energy frontiers on one plane.

    This is the figure that replaces the matched-pair apparatus: with a curve
    on each side you read dominance off the plot instead of hunting for a CNN
    inside a 0.02 gate."""
    import matplotlib.pyplot as plt
    fig_, ax = plt.subplots(figsize=(7.2, 5.0))
    drew = False
    for name, key, colour, marker in (("SNN (spiking)", "snn_frontier", "tab:green", "*"),
                                      ("CNN (conventional)", "cnn_frontier", "0.35", "o")):
        pts = []
        for w, row in (f.get(key) or {}).items():
            a = (row.get("accuracy") or {}).get("able-bodied")
            e = (row.get("energy_pj") or {}).get("able-bodied")
            if a and e and a.get("mean") is not None and e.get("mean") is not None:
                pts.append((e["mean"] / 1000.0, a["mean"], a.get("sd") or 0.0, w))
        if not pts:
            continue
        pts.sort()
        drew = True
        ax.errorbar([p_[0] for p_ in pts], [p_[1] for p_ in pts],
                    yerr=[p_[2] for p_ in pts], marker=marker,
                    ms=11 if marker == "*" else 6, lw=1.5, color=colour,
                    capsize=3, label=name)
        for x, y, _, w in pts:
            ax.annotate(f"x{w}", (x, y), fontsize=6.5, color=colour,
                        textcoords="offset points", xytext=(4, 5))
    if not drew:
        return False, "no frontier points"
    ax.set_xscale("log")
    ax.set_xlabel(ENERGY_LABEL, fontsize=8)
    ax.set_ylabel(f"{metric} (R$^2$), calibrated inputs-only")
    ax.grid(color="0.93")
    ax.legend(fontsize=8)
    fig_.suptitle("V8  capacity frontiers -- same fractional multipliers of each "
                  "architecture's nominal design")
    _save(fig_, path, sha, dpi)
    return True, ""


SPEC = (
    ("protocol", fig_protocol, "fig1_protocol.png"),
    ("architecture", fig_architecture, "fig2_architecture.png"),
    ("sensors", fig_sensors, "fig3_sensors.png"),
    ("encoding", fig_encoding, "fig4_encoding.png"),
    ("training_data", fig_training_data, "fig5_training_data.png"),
    ("architecture_emg", fig_architecture_emg, "fig6_architecture_emg.png"),
    ("capacity", fig_capacity, "fig7_capacity_frontier.png"),
)


# --------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=ROOT / "results" / "uni" / "summary.json")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: <summary dir>/figures)")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    if not args.summary.exists():
        print(f"FATAL: {args.summary} not found -- run scripts/10 (stage collect) first",
              file=sys.stderr)
        return 2
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        print("figures skipped: matplotlib is not installed", file=sys.stderr)
        return 3

    raw = args.summary.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    summary = json.loads(raw)
    metric = summary.get("metric", "median_per_dof")
    factors = summary.get("factors") or {}
    outdir = args.out or (args.summary.parent / "figures")
    outdir.mkdir(parents=True, exist_ok=True)

    figures, skipped = {}, {}
    for key, fn, fname in SPEC:
        f = factors.get(key)
        if f is None:
            skipped[key] = "not run"
            continue
        ok, why = fn(f, metric, outdir / fname, sha, args.dpi)
        if ok:
            figures[key] = fname
            print(f"wrote  {outdir / fname}")
        else:
            skipped[key] = why
            print(f"skip   {key}: {why}")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary_path": str(args.summary),
        "summary_sha256": sha,
        "metric": metric,
        "headline_variant": summary.get("headline_variant"),
        "figures": figures,
        "skipped_factors": skipped,
        "note": "every energy figure is estimated from published per-operation "
                "constants (configs/energy.yaml), never hardware-measured; "
                "regenerate figures from summary.json to audit them",
    }
    (outdir / "figures_manifest.json").write_text(json.dumps(manifest, indent=2),
                                                  encoding="utf-8")
    print(f"wrote  {outdir / 'figures_manifest.json'}  "
          f"({len(figures)} figure(s), {len(skipped)} skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
