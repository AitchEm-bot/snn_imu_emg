"""Resumable fetcher for NinaPro DB8.

Download is direct HTTP -- no login, no registration, no license click-through.
Files are served from ``https://ninapro.hevs.ch/files/DB8/S{n}_E1_A{k}.mat`` and
the server honours Range requests (verified: ``206 Partial Content``), so an
interrupted download resumes instead of restarting.

Each file is ~1.0 GB because NinaPro ships every channel upsampled to 2 kHz.
See ARCHITECTURE.md section 2.2. ``01_decimate_cache.py`` shrinks each to ~50 MB
and (by config) evicts the raw file.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import requests

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://ninapro.hevs.ch/files/DB8"
FILENAME_TEMPLATE = "S{subject}_E1_A{acquisition}.mat"


@dataclass(frozen=True)
class Db8File:
    """One DB8 acquisition file."""

    subject: int
    acquisition: int

    @property
    def name(self) -> str:
        return FILENAME_TEMPLATE.format(
            subject=self.subject, acquisition=self.acquisition
        )

    def url(self, base_url: str = DEFAULT_BASE_URL) -> str:
        return f"{base_url.rstrip('/')}/{self.name}"


def enumerate_files(
    subjects: Iterable[int], acquisitions: Iterable[int]
) -> list[Db8File]:
    """Cartesian product of subjects x acquisitions, in stable order."""
    return [
        Db8File(subject=s, acquisition=a)
        for s in sorted(subjects)
        for a in sorted(acquisitions)
    ]


def remote_size(url: str, timeout: float = 30.0) -> int | None:
    """Content-Length of ``url``, or None if the server does not report it.

    HEAD on this host returns no Content-Length, so we use a 1-byte Range GET
    and read the total out of the Content-Range header.
    """
    resp = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=timeout, stream=True)
    resp.close()
    content_range = resp.headers.get("Content-Range")
    if content_range and "/" in content_range:
        total = content_range.rsplit("/", 1)[-1].strip()
        if total.isdigit():
            return int(total)
    length = resp.headers.get("Content-Length")
    return int(length) if length and length.isdigit() else None


def download_file(
    item: Db8File,
    dest_dir: Path,
    *,
    base_url: str = DEFAULT_BASE_URL,
    resume: bool = True,
    chunk_bytes: int = 8 * 1024 * 1024,
    verify_size: bool = True,
    max_retries: int = 5,
    timeout: float = 60.0,
) -> Path:
    """Download one DB8 file, resuming a partial ``.part`` if present.

    Returns the path to the completed file. Skips work entirely if the target
    already exists at the expected size.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / item.name
    partial = dest_dir / f"{item.name}.part"
    url = item.url(base_url)

    expected = remote_size(url, timeout=timeout) if verify_size else None

    if target.exists():
        if expected is None or target.stat().st_size == expected:
            log.info("%s already present (%d bytes) -- skipping", item.name, target.stat().st_size)
            return target
        log.warning(
            "%s exists but is %d bytes, expected %d -- refetching",
            item.name, target.stat().st_size, expected,
        )
        target.unlink()

    for attempt in range(1, max_retries + 1):
        offset = partial.stat().st_size if (resume and partial.exists()) else 0
        if not resume and partial.exists():
            partial.unlink()
            offset = 0

        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if offset and resp.status_code != 206:
                    # Server declined the range; start over rather than corrupt the file.
                    log.warning("Range request refused (%s); restarting %s", resp.status_code, item.name)
                    partial.unlink(missing_ok=True)
                    continue
                resp.raise_for_status()

                mode = "ab" if offset else "wb"
                written = offset
                with open(partial, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_bytes):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        written += len(chunk)
                        if expected:
                            _log_progress(item.name, written, expected)

            if expected is not None and partial.stat().st_size != expected:
                raise OSError(
                    f"{item.name}: got {partial.stat().st_size} bytes, expected {expected}"
                )

            partial.replace(target)
            log.info("%s complete (%d bytes)", item.name, target.stat().st_size)
            return target

        except (requests.RequestException, OSError) as exc:
            if attempt == max_retries:
                raise
            backoff = 2 ** attempt
            log.warning(
                "%s attempt %d/%d failed (%s) -- retrying in %ds",
                item.name, attempt, max_retries, exc, backoff,
            )
            time.sleep(backoff)

    raise RuntimeError(f"unreachable: {item.name}")


def download_all(
    files: Iterable[Db8File], dest_dir: Path, **kwargs
) -> Iterator[Path]:
    """Download each file in turn, yielding paths as they complete.

    Yields lazily so the caller can decimate-and-evict one 1 GB file before
    fetching the next, keeping peak disk use near a single file.
    """
    for item in files:
        yield download_file(item, dest_dir, **kwargs)


_last_logged: dict[str, int] = {}


def _log_progress(name: str, written: int, expected: int, every_pct: int = 10) -> None:
    pct = int(100 * written / expected)
    bucket = pct // every_pct
    if _last_logged.get(name) != bucket:
        _last_logged[name] = bucket
        log.info("%s %3d%% (%.2f/%.2f GB)", name, pct, written / 1e9, expected / 1e9)
