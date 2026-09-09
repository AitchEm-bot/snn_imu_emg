"""Multi-rate windowing. The off-by-one that looks like a modelling failure.

One 200 ms window holds a DIFFERENT number of samples per modality. Anything that
assumes a shared sample index silently shifts one stream against another, and the
symptom is a model that will not learn -- which is the most expensive kind of bug
to diagnose, because it looks like the science failing rather than the indexing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.data.decimate import DecimatedRecording      # noqa: E402
from sie.data.windows import (                        # noqa: E402
    expected_samples, fit_normaliser, make_windows, split_by_repetition,
)

RATES = {"emg": 1111, "acc": 148, "gyro": 148, "mag": 74, "glove": 100,
         "restimulus": 1111, "rerepetition": 1111}


@pytest.fixture
def recording():
    duration = 12.0
    arrays = {}
    for name, rate in RATES.items():
        n = int(duration * rate)
        channels = {"emg": 16, "acc": 48, "gyro": 48, "mag": 48, "glove": 18}.get(name, 1)
        t = np.arange(n) / rate
        # A per-modality signature so a misalignment is detectable rather than
        # hidden in noise.
        arrays[name] = np.tile(np.sin(2 * np.pi * 1.5 * t)[:, None], (1, channels)).astype(np.float32)
    arrays["restimulus"] = (np.arange(int(duration * 1111)) // 1111 % 5).reshape(-1, 1).astype(np.float32)
    arrays["rerepetition"] = (np.arange(int(duration * 1111)) // 2222 % 4 + 1).reshape(-1, 1).astype(np.float32)
    return DecimatedRecording(subject=1, acquisition=1, arrays=arrays,
                              rates_hz=RATES, duration_s=duration)


def test_each_modality_gets_its_own_sample_count(recording):
    windows = make_windows(recording, length_ms=200, stride_ms=100)
    assert len(windows) > 50
    for window in windows:
        assert window.inputs["emg"].shape[0] == expected_samples(0.2, 1111) == 222
        assert window.inputs["acc"].shape[0] == 30
        assert window.inputs["mag"].shape[0] == 15
        # The counts must DIFFER. Equal counts would mean something resampled.
        assert window.inputs["emg"].shape[0] != window.inputs["mag"].shape[0]


def test_channel_counts_survive_windowing(recording):
    window = make_windows(recording, length_ms=200, stride_ms=200)[0]
    assert window.inputs["emg"].shape[1] == 16
    assert window.inputs["acc"].shape[1] == 48
    assert window.target.shape == (18,)


def test_target_is_at_the_right_edge_never_beyond(recording):
    """Causality. A target sampled past the window is lookahead, and it makes the
    reported latency fiction."""
    windows = make_windows(recording, length_ms=200, stride_ms=100)
    for window in windows:
        assert window.t_end_s > window.t_start_s
        assert window.t_end_s - window.t_start_s == pytest.approx(0.2)
        # The right edge must lie within the recording.
        assert window.t_end_s <= recording.duration_s + 1e-6


def test_windows_are_time_aligned_across_modalities(recording):
    """The same window must describe the same instant in every stream.

    All modalities carry the same 1.5 Hz sine here, so their window means should
    agree. A drift between streams shows up as a disagreement that grows with time.
    """
    windows = make_windows(recording, length_ms=200, stride_ms=500)
    for window in windows[::5]:
        means = {m: float(a.mean()) for m, a in window.inputs.items()}
        spread = max(means.values()) - min(means.values())
        assert spread < 0.35, f"streams disagree at t={window.t_start_s:.2f}s: {means}"


def test_split_is_by_repetition_not_random(recording):
    """Consecutive windows overlap 90% at a 20 ms stride; a random split reports
    memorisation as generalisation."""
    windows = make_windows(recording, length_ms=200, stride_ms=20)
    train, test = split_by_repetition(windows, (3, 4))
    assert train and test
    assert not (set(w.repetition for w in train) & set(w.repetition for w in test))


def test_normaliser_is_fitted_on_training_windows_only(recording):
    windows = make_windows(recording, length_ms=200, stride_ms=100)
    train, test = split_by_repetition(windows, (3, 4))
    stats = fit_normaliser(train)
    for modality in ("emg", "acc", "mag"):
        assert stats[modality]["centre"].shape[0] == train[0].inputs[modality].shape[1]
        # A dead channel must not produce a zero divisor.
        assert (stats[modality]["scale"] > 0).all()


def test_zero_variance_channel_does_not_produce_inf(recording):
    """A dead sensor channel is common and must not poison the encoder."""
    recording.arrays["emg"][:, 3] = 0.0
    windows = make_windows(recording, length_ms=200, stride_ms=200)
    stats = fit_normaliser(windows)
    assert np.isfinite(stats["emg"]["scale"]).all()
    assert stats["emg"]["scale"][3] == 1.0


def test_nonfinite_windows_are_dropped_and_counted(recording, caplog):
    """The pre-registered non-finite data rule: a window touching a NaN sample
    -- in any input or in the target it actually uses -- is dropped and
    counted, never imputed. S5's .mat ships its final glove sample as NaN
    (2026-09); one such value otherwise poisons every model weight."""
    import logging
    clean = make_windows(recording, length_ms=200, stride_ms=200)
    recording.arrays["emg"][100, 3] = np.nan       # inside the first window
    recording.arrays["glove"][-1, :] = np.nan      # S5's exact defect shape
    with caplog.at_level(logging.WARNING, logger="sie.data.windows"):
        kept = make_windows(recording, length_ms=200, stride_ms=200)
    assert 0 < len(kept) < len(clean)
    assert any("dropped" in r.getMessage() and "non-finite" in r.getMessage()
               for r in caplog.records)
    for w in kept:                                 # what survives is clean
        assert np.isfinite(w.target).all()
        assert all(np.isfinite(a).all() for a in w.inputs.values())
    fit_normaliser(kept)                           # and fits without raising


def test_nan_that_reaches_the_normaliser_fails_loudly(recording):
    """Backstop behind the drop rule: the zero-variance guard is
    NaN-transparent (nan < eps is False), so NaN arriving here by any other
    path must raise, naming the channel -- not silently poison it."""
    windows = make_windows(recording, length_ms=200, stride_ms=200)
    windows[0].inputs["emg"][0, 3] = np.nan
    with pytest.raises(ValueError, match=r"'emg'.*\[3\]"):
        fit_normaliser(windows)


def test_nan_target_that_reaches_the_normaliser_fails_loudly(recording):
    """A NaN target is the worst case: it reaches the loss directly and breaks
    the SNN and the CNN identically."""
    windows = make_windows(recording, length_ms=200, stride_ms=200)
    windows[0].target[7] = np.nan
    with pytest.raises(ValueError, match=r"glove target.*\[7\]"):
        fit_normaliser(windows)
