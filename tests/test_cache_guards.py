"""A poisoned cache must be impossible to load unknowingly.

Subject 5's .mat shipped with NaN inside (2026-09). The cache keeps the data
exactly as shipped -- altering it would be imputation -- but every load must
say so, loudly, because the zero-variance guards downstream are NaN-transparent
and the first silent consumer poisons a whole training run.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.data import cache                       # noqa: E402
from sie.data.decimate import DecimatedRecording  # noqa: E402


def _rec(arr: np.ndarray) -> DecimatedRecording:
    return DecimatedRecording(subject=99, acquisition=1, arrays={"emg": arr},
                              rates_hz={"emg": 1111}, duration_s=arr.shape[0] / 1111)


def test_cache_load_warns_on_non_finite(tmp_path, caplog):
    arr = np.zeros((2222, 2), dtype=np.float32)
    arr[5, 1] = np.nan
    path = cache.save(_rec(arr), tmp_path)
    with caplog.at_level(logging.WARNING, logger="sie.data.cache"):
        cache.load(path)
    assert any("NON-FINITE" in r.getMessage() for r in caplog.records
               if r.levelno >= logging.WARNING)


def test_cache_load_is_silent_on_clean_data(tmp_path, caplog):
    arr = np.random.default_rng(0).normal(size=(2222, 2)).astype(np.float32)
    path = cache.save(_rec(arr), tmp_path)
    with caplog.at_level(logging.WARNING, logger="sie.data.cache"):
        cache.load(path)
    assert not [r for r in caplog.records if "NON-FINITE" in r.getMessage()]
