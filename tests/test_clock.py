"""The multi-rate clock -- the mechanism claim C1 rests on.

If these fail, the streams are misaligned and every accuracy number afterwards is
measuring a desynchronisation rather than a model.
"""
from __future__ import annotations

import sys
from math import lcm
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.encoding.base import SpikeTrain          # noqa: E402
from sie.encoding.clock import MultiRateClock     # noqa: E402

RATES = {"emg": 1111, "acc": 148, "gyro": 148, "mag": 74}


@pytest.fixture
def clock():
    return MultiRateClock(RATES, strategy="phase_accumulator", base_rate_hz=1111)


def test_lcm_grid_is_untenable():
    """The premise for the phase accumulator, asserted rather than asserted-in-prose.

    An exact common grid would need 164,428 Hz -- 148x the fastest sensor. Every
    neuron would update 148 times per EMG sample, and the energy claim would be
    dead on arrival.
    """
    exact = 1
    for rate in RATES.values():
        exact = lcm(exact, rate)
    assert exact == 164428
    assert exact / max(RATES.values()) > 100


def test_arrival_counts_match_the_native_rates(clock):
    """Each modality must deliver its own sample count in the window, not a shared one."""
    grid = clock.build_grid(0.2)
    assert grid.n_ticks == pytest.approx(222, abs=1)
    for modality, rate in RATES.items():
        expected = 0.2 * rate
        actual = int(grid.arrivals[modality].sum())
        assert abs(actual - expected) <= 1, f"{modality}: {actual} arrivals, expected ~{expected}"


def test_duty_cycle_is_the_free_silence(clock):
    """A slow modality must be idle most ticks. That idleness IS the mechanism."""
    grid = clock.build_grid(0.2)
    assert grid.duty_cycle("emg") == pytest.approx(1.0, abs=0.01)
    assert grid.duty_cycle("mag") < 0.10
    assert grid.duty_cycle("acc") < 0.20
    # And the arithmetic must hold: duty ratio tracks the rate ratio.
    assert grid.duty_cycle("acc") / grid.duty_cycle("mag") == pytest.approx(148 / 74, rel=0.15)


def test_sample_index_is_monotone_and_gapless(clock):
    """Every sample must be used exactly once, in order.

    A repeated index means a sample was held (interpolation by accident); a skipped
    one means data was silently dropped. Both look like noise downstream.
    """
    grid = clock.build_grid(0.5)
    for modality in RATES:
        active = grid.arrivals[modality]
        index = grid.sample_index[modality][active]
        assert (np.diff(index) == 1).all(), f"{modality}: sample index is not consecutive"
        assert index[0] == 0


def test_merge_leaves_silence_untouched(clock):
    """Ticks with no arrival must be all-zero -- nothing interpolated, nothing held."""
    grid = clock.build_grid(0.2)
    trains = {}
    for modality, rate in RATES.items():
        n = int(grid.arrivals[modality].sum())
        trains[modality] = SpikeTrain(
            spikes=np.ones((n, 4), dtype=np.uint8), rate_hz=rate,
            unit_names=[f"{modality}_{i}" for i in range(4)])

    merged = clock.merge(trains, grid)
    for modality in RATES:
        silent = merged[modality][~grid.arrivals[modality]]
        assert silent.sum() == 0, f"{modality} emitted spikes on ticks it was idle"
        active = merged[modality][grid.arrivals[modality]]
        assert active.sum() == active.size, "an arriving sample lost its spikes"


def test_no_modality_drifts_over_a_long_window(clock):
    """The phase accumulator must not accumulate rounding error.

    Over 10 seconds a 0.1% per-tick drift would misalign EMG and magnetometer by
    tens of milliseconds -- enough to destroy the correlation the model needs, and
    entirely invisible in a 200 ms unit test.
    """
    grid = clock.build_grid(10.0)
    for modality, rate in RATES.items():
        expected = 10.0 * rate
        actual = int(grid.arrivals[modality].sum())
        assert abs(actual - expected) / expected < 0.002, (
            f"{modality} drifted: {actual} arrivals over 10 s, expected {expected}"
        )
