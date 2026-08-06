#!/usr/bin/env python
"""Download NinaPro DB8 acquisitions.

No manual download is required: the files are served over plain HTTP with no
login, no registration and no license click-through, and the server honours
Range requests so interrupted transfers resume.

Each file is ~1.0 GB (NinaPro ships everything upsampled to 2 kHz). Prototype
scope is subject 1 only -- three files, ~3 GB. Scale by editing
``configs/data.yaml -> scope.subjects``.

    python scripts/00_download_db8.py
    python scripts/00_download_db8.py --subjects 1 2 3
    python scripts/00_download_db8.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sie.data.download import (  # noqa: E402
    Db8File,
    download_file,
    enumerate_files,
    remote_size,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "data.yaml", type=Path)
    parser.add_argument("--subjects", nargs="+", type=int, default=None,
                        help="override configs/data.yaml scope.subjects")
    parser.add_argument("--acquisitions", nargs="+", type=int, default=None)
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="list files and total size, download nothing")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("download")

    cfg = yaml.safe_load(Path(args.config).read_text())
    source = cfg["source"]
    dl = cfg["download"]
    scope = cfg["scope"]

    subjects = args.subjects or scope["subjects"]
    acquisitions = args.acquisitions or scope["acquisitions"]
    dest = args.dest or (REPO_ROOT / dl["dest"])

    files = enumerate_files(subjects, acquisitions)
    log.info(
        "%d file(s): subjects %s x acquisitions %s -> %s",
        len(files), subjects, acquisitions, dest,
    )

    if args.dry_run:
        total = 0
        for item in files:
            size = remote_size(item.url(source["base_url"]))
            total += size or 0
            log.info("  %-18s %6.2f GB  %s",
                     item.name, (size or 0) / 1e9, item.url(source["base_url"]))
        log.info("total %.2f GB raw -> ~%.0f MB cached after decimation",
                 total / 1e9, total / 1e9 * 50)
        return 0

    for item in files:
        download_file(
            item,
            dest,
            base_url=source["base_url"],
            resume=dl.get("resume", True),
            chunk_bytes=dl.get("chunk_bytes", 8 * 1024 * 1024),
            verify_size=dl.get("verify_size", True),
        )

    log.info("done. next: python scripts/01_decimate_cache.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
