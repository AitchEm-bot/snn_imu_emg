"""Multi-subject runs must not express one person's signal in another's units.

Surface EMG amplitude is a property of the person as much as the movement: skin
impedance, subcutaneous fat, muscle mass and electrode contact all scale it. Fit
one z-score across pooled subjects and subject A's contraction is divided by
subject B's anatomy -- the network cannot recover what the division destroyed,
and nothing crashes to say so.

That is the same failure shape as the acquisition bug in test_split_protocol.py:
identity the pipeline needs is dropped early, and the consequence surfaces as a
slightly worse number rather than an error. `MultiRateWindow` did not carry
`subject` at all until this suite existed, so the pooled normaliser was the only
one that COULD be written.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie import pipeline                                    # noqa: E402
from sie.data.decimate import DecimatedRecording            # noqa: E402
from sie.data.windows import (                              # noqa: E402
    apply_normaliser_per_subject, fit_normaliser,
    fit_normaliser_per_subject, make_windows,
)

RATES = {"emg": 1111, "acc": 148, "gyro": 148, "mag": 74, "glove": 100,
         "restimulus": 1111, "rerepetition": 1111}
CHANNELS = {"emg": 16, "acc": 48, "gyro": 48, "mag": 48, "glove": 18}
REPS_PER_ACQUISITION = {1: 10, 2: 10, 3: 2}
SECONDS_PER_REP = 2.0

# The whole point: two people whose signals live on different scales, which is
# what real EMG does across subjects.
SUBJECT_GAIN = {1: 1.0, 2: 8.0}
SUBJECT_OFFSET = {1: 0.0, 2: 5.0}


def _recording(subject: int, acquisition: int) -> DecimatedRecording:
    n_reps = REPS_PER_ACQUISITION[acquisition]
    duration = n_reps * SECONDS_PER_REP
    arrays = {}
    for name, rate in RATES.items():
        n = int(duration * rate)
        t = np.arange(n) / rate
        signal = (np.sin(2 * np.pi * 1.5 * t) + acquisition) * SUBJECT_GAIN[subject] \
            + SUBJECT_OFFSET[subject]
        arrays[name] = np.tile(signal[:, None],
                               (1, CHANNELS.get(name, 1))).astype(np.float32)

    n_label = int(duration * RATES["rerepetition"])
    rep_index = np.arange(n_label) // int(SECONDS_PER_REP * RATES["rerepetition"])
    arrays["rerepetition"] = (rep_index + 1).reshape(-1, 1).astype(np.float32)
    arrays["restimulus"] = (rep_index % 5).reshape(-1, 1).astype(np.float32)

    return DecimatedRecording(subject=subject, acquisition=acquisition, arrays=arrays,
                              rates_hz=RATES, duration_s=duration)


@pytest.fixture
def recordings():
    return [_recording(s, a) for s in (1, 2) for a in (1, 2, 3)]


@pytest.fixture
def windows(recordings):
    out = []
    for rec in recordings:
        out += make_windows(rec, length_ms=200, stride_ms=100)
    return out


@pytest.fixture
def data_cfg():
    modalities = {m: {"columns": CHANNELS[m], "native_rate_hz": RATES[m], "role": "input",
                      "encoder": "delta" if m == "emg" else "rate"}
                  for m in ("emg", "acc", "gyro", "mag")}
    modalities["glove"] = {"columns": 18, "native_rate_hz": 100, "role": "target",
                           "encoder": None}
    return {
        "scope": {"subjects": [1, 2], "acquisitions": [1, 2, 3], "test_acquisition": 3},
        "modalities": modalities,
        "splits": {"val_repetitions": [9, 10]},
        "normalisation": {"method": "zscore", "per_subject": True},
    }


@pytest.fixture
def encoder_cfg():
    return {"delta": {"theta_percentile": 90.0}, "rate": {"n_fields": 4},
            "clock": {"strategy": "phase_accumulator", "base_rate_hz": 1111}}


# --------------------------------------------------------------------------

def test_windows_carry_their_subject(recordings):
    """No split or normaliser can key on identity the window never recorded."""
    for rec in recordings:
        for window in make_windows(rec, length_ms=200, stride_ms=200):
            assert window.subject == rec.subject


def test_one_normaliser_is_fitted_per_subject(windows):
    stats = fit_normaliser_per_subject(windows)
    assert sorted(stats) == [1, 2]
    # Subject 2's signal is 8x subject 1's, so their scales must differ. If these
    # matched, the split would be fitting the same statistics twice.
    s1 = stats[1]["emg"]["scale"].mean()
    s2 = stats[2]["emg"]["scale"].mean()
    assert s2 > 4 * s1, f"expected distinct per-subject scales, got {s1:.3f} and {s2:.3f}"


def test_per_subject_normalisation_centres_every_subject(windows):
    """The property. Pooled, the 8x subject dominates and neither ends up centred."""
    per_subject = fit_normaliser_per_subject(windows)
    apply_normaliser_per_subject(windows, per_subject)

    for subject in (1, 2):
        stacked = np.concatenate([w.inputs["emg"] for w in windows
                                  if w.subject == subject])
        assert abs(stacked.mean()) < 0.05, (
            f"subject {subject} not centred after per-subject normalisation")
        assert abs(stacked.std() - 1.0) < 0.1


def test_pooled_normalisation_leaves_subjects_off_scale(windows):
    """REGRESSION: what the pooled path does, so the reason for the split is legible."""
    pooled = fit_normaliser(windows)
    from sie.data.windows import apply_normaliser
    apply_normaliser(windows, pooled)

    means = {s: np.concatenate([w.inputs["emg"] for w in windows if w.subject == s]).mean()
             for s in (1, 2)}
    assert abs(means[1] - means[2]) > 0.5, (
        "pooled statistics should leave subjects on different scales -- that is the "
        "defect this module exists for")


def test_per_subject_matches_pooled_when_there_is_one_subject(recordings):
    """Single-subject runs must be bit-identical, or turning the flag on silently
    changes the meaning of every result already published."""
    one = [r for r in recordings if r.subject == 1]
    w_pooled, w_per = [], []
    for rec in one:
        w_pooled += make_windows(rec, length_ms=200, stride_ms=100)
        w_per += make_windows(rec, length_ms=200, stride_ms=100)

    from sie.data.windows import apply_normaliser
    apply_normaliser(w_pooled, fit_normaliser(w_pooled))
    apply_normaliser_per_subject(w_per, fit_normaliser_per_subject(w_per))

    for a, b in zip(w_pooled, w_per):
        np.testing.assert_allclose(a.inputs["emg"], b.inputs["emg"], rtol=1e-6)


def test_unseen_subject_raises_rather_than_borrowing_statistics(windows):
    """A held-out SUBJECT is a legitimate protocol, but it needs its own
    calibration path -- silently borrowing someone else's statistics would report
    cross-subject generalisation that was never tested."""
    only_one = fit_normaliser_per_subject([w for w in windows if w.subject == 1])
    with pytest.raises(KeyError, match="calibration path"):
        apply_normaliser_per_subject(windows, only_one)


def test_prepare_records_subjects_and_normalisation_mode(recordings, data_cfg, encoder_cfg):
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    protocol = prepared["split_protocol"]

    assert protocol["subjects"] == [1, 2]
    assert protocol["normalisation"] == "per-subject"

    data_cfg["normalisation"]["per_subject"] = False
    pooled = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    assert pooled["split_protocol"]["normalisation"] == "pooled"


def test_every_subject_appears_on_both_sides_of_the_split(recordings, data_cfg, encoder_cfg):
    """This protocol holds out a SESSION, not a person. Every subject should be in
    train and in test; a subject missing from one side means the split silently
    became cross-subject, which is a different experiment."""
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    for split in ("train", "val", "test"):
        assert {w.subject for w in prepared["splits"][split]} == {1, 2}, \
            f"{split} does not contain every subject"
