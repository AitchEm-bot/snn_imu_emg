"""Time-to-first-spike (latency) coding -- alternative encoder.

One spike per unit per window: larger value -> earlier spike. Gives a HARD spike
budget (exactly n_units spikes per window), so it caps energy by construction.
Kept in reserve for the case where the delta/rate encoders cannot be pushed
sparse enough without losing accuracy.

THE TRADE THIS MAKES. A hard budget is the strongest possible energy guarantee and
it costs temporal resolution: with ``window_ticks`` bins, the encoder can express
only that many distinct values per channel, and everything within a bin is
indistinguishable. At 16 bins that is 4 bits of amplitude. For EMG -- where the
information is in the envelope rather than in fine amplitude -- that may be
enough; for the IMU it probably is not, which is why this is the reserve encoder
and not the default.

It also cannot represent a change ARRIVING mid-window. Delta coding fires when the
signal moves; latency coding fires once, early, based on a value already summarised
over the whole window. So the two encoders answer different questions, and swapping
one for the other is a change to what the network can see, not just to its
sparsity.
"""
from __future__ import annotations

import numpy as np

from .base import SpikeEncoder, SpikeTrain


class TemporalEncoder(SpikeEncoder):
    """Latency coding: one spike per channel per window, earlier means larger."""

    def __init__(self, n_channels: int, rate_hz: int, *, window_ticks: int = 16,
                 invert: bool = True, range_percentiles: tuple[float, float] = (1.0, 99.0),
                 name: str = "temporal") -> None:
        super().__init__(n_channels, rate_hz, name)
        self.window_ticks = int(window_ticks)
        self.invert = bool(invert)
        self.range_percentiles = range_percentiles
        self._low: np.ndarray | None = None
        self._high: np.ndarray | None = None

    def _as_2d(self, signal: np.ndarray) -> np.ndarray:
        """Validate shape locally rather than assuming a base-class helper.

        The base SpikeEncoder does not provide one, and a silently wrong channel
        axis here would transpose every spike train downstream.
        """
        signal = np.asarray(signal, dtype=np.float64)
        if signal.ndim != 2:
            raise ValueError(f"expected [n_samples, n_channels], got {signal.shape}")
        if signal.shape[1] != self.n_channels:
            raise ValueError(
                f"encoder built for {self.n_channels} channels, got {signal.shape[1]}"
            )
        return signal

    @property
    def n_units(self) -> int:
        # One unit per channel. The information is in WHEN it fires, not in how
        # many units fire, which is the whole point of the scheme.
        return self.n_channels

    def fit(self, signal: np.ndarray) -> "TemporalEncoder":
        """Calibrate the amplitude range per channel. Training data only."""
        signal = self._as_2d(signal)
        low, high = self.range_percentiles
        self._low = np.percentile(signal, low, axis=0)
        self._high = np.percentile(signal, high, axis=0)
        # A dead channel has zero span; a zero divisor would put every spike in
        # bin 0 and make the channel look maximally active rather than silent.
        span = self._high - self._low
        self._high = np.where(span < 1e-9, self._low + 1.0, self._high)
        self._fitted = True
        return self

    def reset(self) -> None:
        """No cross-window state to clear.

        Latency coding is memoryless by construction: each window is summarised
        independently. That is a genuine difference from the delta encoder, whose
        reference value carries across windows and MUST be reset.
        """
        return None

    def encode(self, signal: np.ndarray) -> SpikeTrain:
        """``signal`` [n_samples, n_channels] -> [window_ticks, n_channels].

        The output length is ``window_ticks``, NOT the input sample count: the
        whole window collapses to one spike time per channel. A caller that
        expects sample-aligned output will silently mis-shape the batch, so the
        rate carried on the SpikeTrain is the tick rate, not the source rate.
        """
        self._require_fitted()
        signal = self._as_2d(signal)

        # Summarise the window per channel. Mean absolute deviation from the
        # channel's own baseline, which is what "how active was this channel"
        # means for both EMG envelopes and IMU magnitudes.
        summary = np.abs(signal - signal.mean(axis=0, keepdims=True)).mean(axis=0)

        normalised = (summary - self._low) / (self._high - self._low)
        normalised = np.clip(normalised, 0.0, 1.0)

        if self.invert:
            # Larger value -> EARLIER spike.
            tick = np.round((1.0 - normalised) * (self.window_ticks - 1))
        else:
            tick = np.round(normalised * (self.window_ticks - 1))

        spikes = np.zeros((self.window_ticks, self.n_channels), dtype=np.uint8)
        spikes[tick.astype(int), np.arange(self.n_channels)] = 1

        return SpikeTrain(
            spikes=spikes,
            rate_hz=self.window_ticks,   # tick rate, not the source sample rate
            unit_names=[f"{self.name}_c{i}" for i in range(self.n_channels)],
        )

    def spike_budget(self) -> int:
        """Exactly one spike per channel per window. The guarantee, stated."""
        return self.n_channels
