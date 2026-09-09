#!/usr/bin/env python
"""Restore each modality to its native sampling rate, cache, and evict the raw file.

This is the step that makes the research question exist. NinaPro distributes DB8
with every channel upsampled to 2 kHz and synchronised, which erases the very rate
mismatch the study is about. Here each modality is decimated back to the rate its
sensor actually produced:

    emg 1111 Hz | acc 148 Hz | gyro 148 Hz | mag 74 Hz | glove 100 Hz (target)

Side benefit: ~1.0 GB per file becomes ~50 MB.

With ``evict_raw_after_decimate: true`` (the default) each raw file is deleted once
its cache verifies, so peak disk use stays near one raw file rather than 36 GB.

    python scripts/01_decimate_cache.py
    python scripts/01_decimate_cache.py --keep-raw
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sie.data import cache  # noqa: E402
from sie.data.decimate import decimate_recording  # noqa: E402
from sie.data.matio import load_mat, summarise  # noqa: E402
from sie.encoding.clock import describe_mismatch  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "data.yaml", type=Path)
    parser.add_argument("--keep-raw", action="store_true",
                        help="do not delete the 1 GB .mat after caching")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--subjects", nargs="+", type=int, default=None,
                    help="overrides configs/data.yaml -> scope.subjects")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("decimate")

    cfg = yaml.safe_load(Path(args.config).read_text())
    scope, dec, dl = cfg["scope"], cfg["decimate"], cfg["download"]

    native_rates = {
        name: spec["native_rate_hz"] for name, spec in cfg["modalities"].items()
    }
    log.info("native rates:\n%s", describe_mismatch(
        {k: v for k, v in native_rates.items() if k != "glove"}
    ))

    raw_dir = REPO_ROOT / dl["dest"]
    out_dir = REPO_ROOT / dec["dest"]
    out_dir.mkdir(parents=True, exist_ok=True)

    evict = dl.get("evict_raw_after_decimate", True) and not args.keep_raw

    if args.subjects is not None:

        scope["subjects"] = list(args.subjects)

    for subject in scope["subjects"]:
        for acquisition in scope["acquisitions"]:
            raw_path = raw_dir / f"S{subject}_E1_A{acquisition}.mat"
            if not raw_path.exists():
                log.warning("%s missing -- run 00_download_db8.py first", raw_path.name)
                continue

            log.info("reading %s (%.2f GB)", raw_path.name, raw_path.stat().st_size / 1e9)
            rec = load_mat(raw_path, subject=subject, acquisition=acquisition)
            log.info("  %s", summarise(rec))

            dec_rec = decimate_recording(
                rec,
                native_rates_hz=native_rates,
                shipped_rate_hz=dec["shipped_rate_hz"],
                dtype=dec["dtype"],
            )
            for name, arr in dec_rec.arrays.items():
                log.info("  %-12s %8d samples @ %5d Hz",
                         name, arr.shape[0], dec_rec.rates_hz[name])

            # A shipped defect must be visible HERE, before the raw is deleted.
            # Subject 5's .mat contained NaN; the old pipeline cached it, evicted
            # the 1 GB source on a check that cannot see NaN, and the defect
            # surfaced three stages later as a TypeError. The cache is still
            # written (the data stays exactly as shipped -- windowing drops and
            # counts the affected windows), but the raw is KEPT for forensics.
            nonfinite = {name: int((~np.isfinite(arr)).sum())
                         for name, arr in dec_rec.arrays.items()}
            nonfinite = {k: v for k, v in nonfinite.items() if v}
            if nonfinite:
                for name, n in sorted(nonfinite.items()):
                    log.warning("  %-12s %d NON-FINITE value(s) in the decimated array", name, n)
                log.warning("  S%d_A%d ships with non-finite data. Cached as-is; "
                            "diagnose with: python scripts/12_diagnose_subject.py "
                            "--subjects %d", subject, acquisition, subject)

            cached = cache.save(dec_rec, out_dir)
            log.info("  cached -> %s (%.1f MB)", cached.name, cached.stat().st_size / 1e6)

            if evict and not nonfinite:
                cache.evict_raw(raw_path, cached)
                log.info("  evicted %s", raw_path.name)
            elif evict:
                log.warning("  raw %s KEPT despite eviction being on: it contains "
                            "the defect's only original copy", raw_path.name)

    log.info("done. next: python scripts/02_encode_preview.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
