"""Restore each DB8 modality to its native sampling rate.

This is step one of the pipeline and it is not an optimisation.

NinaPro distributes DB8 with every channel already upsampled to 2 kHz and
time-synchronised. The rate mismatch the study is about -- EMG 1111 Hz, acc/gyro
148 Hz, mag 74 Hz, glove 100 Hz -- has therefore been erased in the files as
shipped. Decimating each modality back to the rate its sensor actually produced
is what restores the phenomenon under investigation. Skip this and there is no
research question, only interpolated noise.

Side benefit: ~1.0 GB per file becomes ~50 MB.

Resampling uses ``scipy.signal.resample_poly`` (polyphase FIR with an anti-alias
filter). Naive slicing ``x[::k]`` would alias EMG energy above the target Nyquist
straight into the passband and is never correct here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .matio import SHIPPED_RATE_HZ, Db8Recording

log = logging.getLogger(__name__)

# Native rates. ARCHITECTURE.md section 2.1.
NATIVE_RATES_HZ = {
    "emg": 1111,
    "acc": 148,
    "gyro": 148,
    "mag": 74,
    "glove": 100,
}

# Labels are step functions; resampling them with an FIR filter would smear the
# transitions across movement boundaries. Nearest-neighbour instead.
LABEL_FIELDS = ("stimulus", "restimulus", "repetition", "rerepetition")


@dataclass
class DecimatedRecording:
    """One acquisition with each modality back at its own native rate.

    Arrays no longer share a sample count -- that is the point. ``rates_hz``
    carries what each one means.
    """

    subject: int
    acquisition: int
    arrays: dict[str, np.ndarray]
    rates_hz: dict[str, int]
    duration_s: float

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]

    def n_samples(self, key: str) -> int:
        return self.arrays[key].shape[0]

    def implied_duration_s(self) -> float:
        """Duration implied by the arrays themselves.

        Cross-check for ``duration_s``: if a stored duration disagrees with what
        the arrays actually contain, the stored one is wrong, and every windowing
        decision downstream inherits it.
        """
        return max(n / self.rates_hz[k] for k, n in
                   ((k, v.shape[0]) for k, v in self.arrays.items())
                   if k in self.rates_hz)


def decimate_recording(
    rec: Db8Recording,
    *,
    native_rates_hz: dict[str, int] | None = None,
    shipped_rate_hz: int = SHIPPED_RATE_HZ,
    dtype: str = "float32",
) -> DecimatedRecording:
    """Resample every modality from the shipped rate down to its native rate."""
    rates = dict(native_rates_hz or NATIVE_RATES_HZ)
    out: dict[str, np.ndarray] = {}
    out_rates: dict[str, int] = {}

    for name, target_hz in rates.items():
        if name not in rec.arrays:
            log.warning("modality '%s' not in recording -- skipping", name)
            continue
        signal = np.asarray(rec[name], dtype=np.float64)
        out[name] = resample_signal(
            signal, shipped_rate_hz, target_hz
        ).astype(dtype, copy=False)
        out_rates[name] = target_hz
        log.debug(
            "%s: %d -> %d samples (%d -> %d Hz)",
            name, signal.shape[0], out[name].shape[0], shipped_rate_hz, target_hz,
        )

    # Labels ride along on the fastest input stream's grid so every EMG tick has
    # a label; slower branches index into it via the clock.
    label_rate = max(
        r for n, r in out_rates.items() if n != "glove"
    ) if out_rates else shipped_rate_hz
    for field in LABEL_FIELDS:
        if field in rec.arrays:
            out[field] = _resample_labels(
                np.asarray(rec[field]), shipped_rate_hz, label_rate
            )
            out_rates[field] = label_rate

    return DecimatedRecording(
        subject=rec.subject,
        acquisition=rec.acquisition,
        arrays=out,
        rates_hz=out_rates,
        duration_s=rec.n_samples / shipped_rate_hz,
    )


def resample_signal(x: np.ndarray, source_hz: int, target_hz: int) -> np.ndarray:
    """Anti-aliased resample of ``[n_samples, n_channels]`` from source to target.

    ``Fraction.limit_denominator`` keeps the polyphase up/down factors tractable:
    2000 -> 1111 is exactly 1111/2000, which is fine, but pathological ratios
    would otherwise blow up the filter length.
    """
    if source_hz == target_hz:
        return np.asarray(x, dtype=np.float64)

    ratio = Fraction(target_hz, source_hz).limit_denominator(4000)
    up, down = ratio.numerator, ratio.denominator
    log.debug("resample %d -> %d Hz via up=%d down=%d", source_hz, target_hz, up, down)
    return resample_poly(x, up=up, down=down, axis=0)


def _resample_labels(labels: np.ndarray, source_hz: int, target_hz: int) -> np.ndarray:
    """Nearest-neighbour resample for integer label channels.

    Never filter these -- an FIR would produce fractional class indices at every
    movement transition.
    """
    labels = np.atleast_2d(labels)
    n_out = int(round(labels.shape[0] * target_hz / source_hz))
    idx = np.clip(
        np.round(np.arange(n_out) * source_hz / target_hz).astype(int),
        0,
        labels.shape[0] - 1,
    )
    return labels[idx].astype(np.int16, copy=False)


def expected_sizes(shipped_bytes: int = 1_000_769_862) -> dict[str, float]:
    """Rough before/after byte accounting, for the README and the decimate log."""
    shipped_vals_per_s = SHIPPED_RATE_HZ * sum(
        [16, 48, 48, 48, 18, 4]  # emg acc gyro mag glove labels
    )
    native_vals_per_s = (
        1111 * 16 + 148 * 48 + 148 * 48 + 74 * 48 + 100 * 18 + 1111 * 4
    )
    reduction = shipped_vals_per_s / native_vals_per_s
    # plus float64 -> float32
    return {
        "shipped_gb": shipped_bytes / 1e9,
        "rate_reduction_x": reduction,
        "estimated_cached_mb": shipped_bytes / reduction / 2 / 1e6,
    }
