"""Gaussian population rate encoder -- for accelerometer, gyroscope, magnetometer.

Why not delta coding for the IMU? Delta coding transmits *change* and discards
absolute level. For EMG that is correct. For an IMU it is wrong: limb orientation
IS an absolute quantity, and a stationary forearm held at 45 degrees carries real
information while producing no deltas at all. A delta encoder would render it
silent and identical to a forearm at 0 degrees.

Population coding fixes that. Each channel is tiled with ``k`` Gaussian receptive
fields across its training range. A given value excites the nearest field most
strongly, so a *static* value still produces a distinctive, sustained firing
pattern. This is the standard sensory-coding motif and it is what makes the word
"modality-specific" in the paper title earned rather than decorative.

    channel value v  ->  field j fires at  r_j = r_max * exp(-(v - mu_j)^2 / 2 sigma^2)

Spikes are then drawn deterministically (phase accumulator, default) or
stochastically (Poisson). Deterministic is the default because a Poisson encoder
makes energy measurements noisy across repeated runs of the same input, which is
not a property you want when energy is the headline claim.
"""

from __future__ import annotations

import logging

import numpy as np

from .base import SpikeEncoder, SpikeTrain

log = logging.getLogger(__name__)


class PopulationRateEncoder(SpikeEncoder):
    """Gaussian receptive-field population code.

    Output width is ``n_channels * n_fields`` -- for DB8 accelerometer,
    48 channels x 8 fields = 384 spike units.

    Parameters
    ----------
    n_fields:
        Receptive fields per channel. More fields means finer value resolution and
        more spikes; it trades directly against energy.
    field_sigma_frac:
        Field width as a fraction of the channel's calibrated range. Fields should
        overlap -- too narrow and intermediate values excite nothing; too wide and
        all fields respond identically and the code carries no information.
    range_percentiles:
        Robust range for tiling. Raw min/max would let one outlier sample stretch
        the tiling so that all real data falls inside a single field.
    stochastic:
        Poisson spiking instead of the deterministic phase accumulator.
    """

    def __init__(
        self,
        n_channels: int,
        rate_hz: int,
        *,
        n_fields: int = 8,
        field_sigma_frac: float = 0.15,
        range_percentiles: tuple[float, float] = (1.0, 99.0),
        max_rate_hz: float | None = None,
        min_rate_hz: float = 0.0,
        stochastic: bool = False,
        seed: int = 20260801,
        name: str = "rate",
    ) -> None:
        super().__init__(n_channels, rate_hz, name)
        self.n_fields = n_fields
        self.field_sigma_frac = field_sigma_frac
        self.range_percentiles = range_percentiles
        # A modality cannot fire faster than it is sampled.
        self.max_rate_hz = float(max_rate_hz if max_rate_hz is not None else rate_hz)
        self.min_rate_hz = float(min_rate_hz)
        self.stochastic = stochastic
        self._rng = np.random.default_rng(seed)

        self.centres: np.ndarray | None = None   # [n_channels, n_fields]
        self.sigma: np.ndarray | None = None     # [n_channels]
        self._phase: np.ndarray | None = None    # [n_channels * n_fields]

    @property
    def n_units(self) -> int:
        return self.n_channels * self.n_fields

    # -- calibration --------------------------------------------------------

    def fit(self, signal: np.ndarray) -> "PopulationRateEncoder":
        """Tile receptive fields across each channel's training range."""
        signal = np.asarray(signal, dtype=np.float64)
        self._check_channels(signal)

        lo = np.percentile(signal, self.range_percentiles[0], axis=0)
        hi = np.percentile(signal, self.range_percentiles[1], axis=0)

        # A constant channel (dead sensor, or a magnetometer axis that never
        # moved) would give zero span and NaN fields. Give it a nominal span and
        # say so, rather than letting NaNs surface three modules downstream.
        span = hi - lo
        degenerate = span < 1e-9
        if degenerate.any():
            log.warning(
                "%s: %d channel(s) near-constant over the training set; "
                "assigned nominal span", self.name, int(degenerate.sum()),
            )
            span = np.where(degenerate, 1.0, span)
            hi = lo + span

        self.centres = np.stack(
            [np.linspace(lo[c], hi[c], self.n_fields) for c in range(self.n_channels)]
        )
        self.sigma = np.maximum(span * self.field_sigma_frac, 1e-9)

        self._fitted = True
        log.info(
            "%s calibrated: %d channels x %d fields = %d units",
            self.name, self.n_channels, self.n_fields, self.n_units,
        )
        return self

    # -- encoding -----------------------------------------------------------

    def reset(self) -> None:
        self._phase = None

    def activation(self, signal: np.ndarray) -> np.ndarray:
        """Per-field firing rate in Hz. ``[n_samples, n_channels * n_fields]``.

        Exposed separately from :meth:`encode` because the raw rate field is the
        useful thing to plot when diagnosing a code that has collapsed (all fields
        saturated, or all silent).
        """
        self._require_fitted()
        signal = np.asarray(signal, dtype=np.float64)
        self._check_channels(signal)

        # [n, channels, 1] - [channels, fields] -> [n, channels, fields]
        diff = signal[:, :, None] - self.centres[None, :, :]
        gauss = np.exp(-0.5 * (diff / self.sigma[None, :, None]) ** 2)
        rates = self.min_rate_hz + (self.max_rate_hz - self.min_rate_hz) * gauss
        return rates.reshape(signal.shape[0], self.n_units)

    def encode(self, signal: np.ndarray) -> SpikeTrain:
        rates = self.activation(signal)
        n = rates.shape[0]
        dt = 1.0 / self.rate_hz

        if self.stochastic:
            # Bernoulli approximation to a Poisson process at this dt.
            p = np.clip(rates * dt, 0.0, 1.0)
            spikes = (self._rng.random(p.shape) < p).astype(np.uint8)
        else:
            # Deterministic phase accumulator: each unit accumulates rate*dt and
            # fires whenever the accumulator passes 1. Same mean rate as Poisson,
            # no run-to-run variance in the energy number.
            if self._phase is None:
                self._phase = np.zeros(self.n_units, dtype=np.float64)
            spikes = np.zeros((n, self.n_units), dtype=np.uint8)
            phase = self._phase
            for t in range(n):
                phase = phase + rates[t] * dt
                fired = phase >= 1.0
                spikes[t, fired] = 1
                phase = np.where(fired, phase - 1.0, phase)
            self._phase = phase

        names = [
            f"{self.name}{ch}_f{f}"
            for ch in range(self.n_channels)
            for f in range(self.n_fields)
        ]
        return SpikeTrain(spikes=spikes, rate_hz=self.rate_hz, unit_names=names)

    def _check_channels(self, signal: np.ndarray) -> None:
        if signal.ndim != 2 or signal.shape[1] != self.n_channels:
            raise ValueError(
                f"{self.name} expects [n, {self.n_channels}], got {signal.shape}"
            )
