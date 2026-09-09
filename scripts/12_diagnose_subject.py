#!/usr/bin/env python
"""Data integrity report for a cached subject: find non-finite values and
degenerate channels BEFORE they cost training hours.

    python scripts/12_diagnose_subject.py --subjects 5
    python scripts/12_diagnose_subject.py --subjects 1 5      # 1 = clean control

Written for the subject-5 incident (2026-09-09): a NaN inside the shipped
.mat walked through download, decimation and normalisation without tripping
anything, poisoned every model weight on the first training step, and
surfaced only as a TypeError three stages later. This script is the
five-second check that names the defect at the source instead.

Per acquisition and per array (emg, acc, gyro, mag, glove, labels) it reports:
  * non-finite (NaN/inf) counts, the channels they live in, their sample-index
    extent and the equivalent seconds;
  * per-channel std -- dead (zero-variance) and NaN-std channels;
  * label-track sanity (value ranges of restimulus / rerepetition);
  * for the test acquisition (A3): the same, sliced per repetition -- the
    calibration slice (rep 1) and the scored slice (rep 2) individually.

Read-only: touches nothing, writes nothing unless --json-out is given.
Exit status: 0 = every checked array finite, 1 = non-finite values found,
2 = no cache found for a requested subject. Torch-free by design (runs on
machines where torch cannot load).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sie.data import cache  # noqa: E402

log = logging.getLogger("diagnose")

LABEL_TRACKS = ("stimulus", "restimulus", "repetition", "rerepetition")


def _runs(flat_idx: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous [start, end] runs in a sorted index array."""
    if flat_idx.size == 0:
        return []
    breaks = np.where(np.diff(flat_idx) > 1)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [flat_idx.size - 1]))
    return [(int(flat_idx[s]), int(flat_idx[e])) for s, e in zip(starts, ends)]


def check_array(name: str, arr: np.ndarray, rate_hz: float) -> dict:
    """Finiteness + degeneracy report for one [n_samples, n_channels] array."""
    arr = np.atleast_2d(arr)
    finite = np.isfinite(arr)
    bad = ~finite
    n_bad = int(bad.sum())
    out = {"name": name, "shape": list(arr.shape), "rate_hz": rate_hz,
           "n_nonfinite": n_bad}
    if n_bad:
        bad_rows = np.where(bad.any(axis=1))[0]
        by_channel = bad.sum(axis=0)
        out["channels"] = {int(c): int(n) for c, n in enumerate(by_channel) if n}
        out["sample_extent"] = [int(bad_rows[0]), int(bad_rows[-1])]
        out["time_extent_s"] = [round(bad_rows[0] / rate_hz, 3),
                                round(bad_rows[-1] / rate_hz, 3)]
        out["n_bad_rows"] = int(bad_rows.size)
        out["runs"] = _runs(bad_rows)[:20]  # first 20 contiguous stretches
        out["n_runs"] = len(_runs(bad_rows))
    # std with NaN present is NaN -- report both views so dead channels are
    # visible even in a poisoned array.
    with np.errstate(invalid="ignore"):
        std = np.nanstd(arr, axis=0)
    out["dead_channels"] = [int(c) for c in np.where(std < 1e-8)[0]]
    out["nan_std_channels"] = [int(c) for c in np.where(~np.isfinite(std))[0]]
    return out


def check_labels(rec) -> dict:
    out = {}
    for track in LABEL_TRACKS:
        if track not in rec.arrays:
            continue
        a = rec.arrays[track]
        finite = np.isfinite(a)
        vals = np.unique(a[finite]).astype(float)
        out[track] = {"n_nonfinite": int((~finite).sum()),
                      "min": float(vals.min()) if vals.size else None,
                      "max": float(vals.max()) if vals.size else None,
                      "n_distinct": int(vals.size)}
    return out


def repetition_slices(rec, modality: str) -> dict[int, np.ndarray]:
    """Per-repetition index masks for one modality, via the rerepetition track.

    The label track runs at the max non-glove rate; a modality at rate r maps
    to it by time. Returns {repetition: bool mask over the modality's samples}.
    """
    reps = np.atleast_2d(rec.arrays["rerepetition"])[:, 0]
    label_rate = rec.rates_hz.get("rerepetition") or rec.rates_hz.get("emg")
    mod_rate = rec.rates_hz[modality]
    n_mod = np.atleast_2d(rec.arrays[modality]).shape[0]
    # label index for each modality sample (nearest in time)
    idx = np.clip(np.round(np.arange(n_mod) * label_rate / mod_rate).astype(int),
                  0, reps.shape[0] - 1)
    mod_reps = reps[idx]
    finite = np.isfinite(mod_reps)
    return {int(r): (mod_reps == r) & finite
            for r in np.unique(mod_reps[finite]).astype(int) if r > 0}


def print_array_report(r: dict, indent: str = "    ") -> None:
    flag = "OK " if r["n_nonfinite"] == 0 else "BAD"
    line = (f"{indent}{flag} {r['name']:<13} {str(r['shape']):<16}"
            f" non-finite {r['n_nonfinite']:>9,}")
    if r["dead_channels"]:
        line += f"  dead ch {r['dead_channels']}"
    print(line)
    if r["n_nonfinite"]:
        ch = ", ".join(f"{c} ({n:,} samples)" for c, n in r["channels"].items())
        print(f"{indent}    channels: {ch}")
        print(f"{indent}    extent: samples {r['sample_extent']} "
              f"= {r['time_extent_s'][0]}s..{r['time_extent_s'][1]}s "
              f"({r['n_bad_rows']:,} affected rows in {r['n_runs']} run(s))")
        for a, b in r["runs"][:5]:
            print(f"{indent}      run [{a}, {b}]  ({(b - a + 1):,} samples, "
                  f"{(b - a + 1) / r['rate_hz']:.2f}s)")


def diagnose_subject(subject: int, interim: Path, test_acq: int,
                     calib_reps: list[int]) -> dict:
    files = sorted(interim.glob(f"S{subject}_A*_native.npz"))
    if not files:
        return {"subject": subject, "error": f"no cache under {interim}"}
    report = {"subject": subject, "acquisitions": {}, "n_nonfinite_total": 0}
    for f in files:
        rec = cache.load(f)
        acq = rec.acquisition
        arrays = {}
        for name in sorted(rec.arrays):
            if name in LABEL_TRACKS:
                continue
            arrays[name] = check_array(name, rec.arrays[name], rec.rates_hz[name])
            report["n_nonfinite_total"] += arrays[name]["n_nonfinite"]
        entry = {"file": f.name, "duration_s": round(rec.duration_s, 1),
                 "arrays": arrays, "labels": check_labels(rec)}
        report["n_nonfinite_total"] += sum(v["n_nonfinite"]
                                           for v in entry["labels"].values())
        # The split-critical slices of the held-out acquisition.
        if acq == test_acq:
            entry["repetition_slices"] = {}
            for name in arrays:
                for rep, mask in repetition_slices(rec, name).items():
                    role = ("calibration" if rep in calib_reps else "test")
                    sub = check_array(f"{name}[rep{rep}]",
                                      np.atleast_2d(rec.arrays[name])[mask],
                                      rec.rates_hz[name])
                    sub["role"] = role
                    entry["repetition_slices"].setdefault(name, []).append(sub)
        report["acquisitions"][acq] = entry
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+", type=int, required=True)
    ap.add_argument("--data-config", type=Path,
                    default=REPO_ROOT / "configs" / "data.yaml")
    ap.add_argument("--json-out", type=Path, default=None,
                    help="also write the full machine-readable report here")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    interim = REPO_ROOT / cfg["decimate"]["dest"]
    test_acq = int(cfg["scope"]["test_acquisition"])
    # The calibration slice is rep 1 under the campaign protocol; the config's
    # default may be empty (strict), so fall back to [1] for slice labelling.
    calib_reps = [int(r) for r in (cfg["splits"].get("calibration_repetitions")
                                   or [1])]

    reports, any_bad, missing = [], False, False
    for s in args.subjects:
        print("=" * 74)
        print(f" subject {s}")
        print("=" * 74)
        rep = diagnose_subject(s, interim, test_acq, calib_reps)
        reports.append(rep)
        if "error" in rep:
            print(f"  {rep['error']}")
            missing = True
            continue
        for acq, entry in sorted(rep["acquisitions"].items()):
            print(f"  A{acq}  {entry['file']}  ({entry['duration_s']}s)")
            for r in entry["arrays"].values():
                print_array_report(r)
            for track, v in entry["labels"].items():
                bad = f"  NON-FINITE {v['n_nonfinite']:,}" if v["n_nonfinite"] else ""
                print(f"    lab {track:<13} values {v['min']}..{v['max']} "
                      f"({v['n_distinct']} distinct){bad}")
            for name, slices in entry.get("repetition_slices", {}).items():
                for r in slices:
                    tag = f"A{acq} {r['name']} ({r['role']})"
                    ok = "OK " if r["n_nonfinite"] == 0 else "BAD"
                    print(f"    {ok} {tag:<34} non-finite {r['n_nonfinite']:>9,}"
                          + (f"  dead ch {r['dead_channels']}" if r["dead_channels"] else ""))
        if rep["n_nonfinite_total"]:
            any_bad = True
            print(f"  ==> subject {s}: {rep['n_nonfinite_total']:,} non-finite "
                  f"values -- NOT usable until handled")
        else:
            print(f"  ==> subject {s}: clean (every array finite)")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json_out}")
    return 2 if missing else (1 if any_bad else 0)


if __name__ == "__main__":
    raise SystemExit(main())
