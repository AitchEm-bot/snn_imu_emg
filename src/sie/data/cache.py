"""float32 .npz cache for decimated recordings, with raw eviction.

One raw DB8 file is ~1.0 GB; its decimated cache is ~50 MB. Caching lets the
pipeline fetch, decimate and evict one file at a time so peak disk use stays
near a single raw file instead of 36 GB.

Cache key encodes the decimation parameters -- change a native rate and the cache
invalidates rather than silently serving data decimated under the old settings.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from .decimate import DecimatedRecording

log = logging.getLogger(__name__)


def rates_tag(rates_hz: dict[str, int]) -> str:
    """Short stable hash of the decimation settings.

    In the filename, not just inside the file. A cache whose key ignores the
    parameters will happily serve arrays decimated under last week's rates, and
    the mismatch shows up as a modelling result rather than a stale file.
    """
    payload = json.dumps(dict(sorted(rates_hz.items())), separators=(",", ":"))
    return hashlib.sha1(payload.encode()).hexdigest()[:8]


def cache_path(dest_dir: Path, subject: int, acquisition: int, tag: str = "native") -> Path:
    return Path(dest_dir) / f"S{subject}_A{acquisition}_{tag}.npz"


def save(rec: DecimatedRecording, dest_dir: Path, tag: str = "native") -> Path:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(dest_dir, rec.subject, rec.acquisition, tag)

    payload = {f"array__{k}": v.astype(np.float32, copy=False) for k, v in rec.arrays.items()}
    payload["__meta__"] = np.frombuffer(
        json.dumps({
            "subject": rec.subject,
            "acquisition": rec.acquisition,
            "rates_hz": rec.rates_hz,
            "duration_s": rec.duration_s,
            "modalities": sorted(rec.arrays),
        }).encode(), dtype=np.uint8)

    np.savez_compressed(path, **payload)
    log.info("cached %s (%.1f MB)", path.name, path.stat().st_size / 1e6)
    return path


def load(path: Path) -> DecimatedRecording:
    """Inverse of save(); restores rates_hz so downstream never guesses."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(bytes(data["__meta__"]).decode())
        arrays = {k[len("array__"):]: data[k] for k in data.files if k.startswith("array__")}
    rec = DecimatedRecording(
        subject=int(meta["subject"]),
        acquisition=int(meta["acquisition"]),
        arrays=arrays,
        rates_hz={k: int(v) for k, v in meta["rates_hz"].items()},
        duration_s=float(meta["duration_s"]),
    )
    # Non-finite values are WARNED about, not refused: the data is kept exactly
    # as shipped (subject 5's .mat arrived with NaN inside), and the handling
    # rule -- drop and count affected windows -- lives at windowing under
    # VALIDATION.md's non-finite data rule. This warning is what makes a
    # poisoned cache impossible to load unknowingly.
    for name, arr in rec.arrays.items():
        n_bad = int((~np.isfinite(arr)).sum())
        if n_bad:
            log.warning("%s: array %r contains %d NON-FINITE value(s) -- "
                        "downstream windows touching them will be dropped and "
                        "counted; diagnose with scripts/12_diagnose_subject.py",
                        Path(path).name, name, n_bad)
    # Trust the arrays over the metadata. A stored duration that disagrees with
    # the arrays is a stale or buggy write, and silently using it yields zero
    # windows from a full recording -- an empty dataset with no obvious cause.
    implied = rec.implied_duration_s()
    if abs(rec.duration_s - implied) > max(0.05 * implied, 0.1):
        log.warning("%s: stored duration %.4fs disagrees with the arrays (%.2fs); "
                    "using the arrays", Path(path).name, rec.duration_s, implied)
        rec.duration_s = implied
    return rec


def evict_raw(raw_path: Path, cache_file: Path) -> bool:
    """Delete raw ONLY after verifying the cache loads. Never before.

    The verification is a real load, not an existence check. A truncated or
    half-written .npz exists and has a plausible size; deleting a gigabyte of
    source data on that evidence means re-downloading it.
    """
    raw_path, cache_file = Path(raw_path), Path(cache_file)
    if not cache_file.exists():
        log.warning("no cache at %s -- keeping raw", cache_file)
        return False
    try:
        rec = load(cache_file)
        if not rec.arrays or any(a.size == 0 for a in rec.arrays.values()):
            raise ValueError("cache contains an empty array")
    except Exception as exc:
        log.warning("cache %s failed to verify (%s) -- keeping raw", cache_file.name, exc)
        return False

    if raw_path.exists():
        freed = raw_path.stat().st_size
        raw_path.unlink()
        log.info("evicted %s (freed %.2f GB)", raw_path.name, freed / 1e9)
        return True
    return False
