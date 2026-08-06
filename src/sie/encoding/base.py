"""Spike encoder interface.

Every encoder is **causal and stateful**: it sees samples in order, never looks
ahead, and carries state between calls. That is not stylistic -- it means the
identical code path is valid for offline training and for streaming inference,
so the latency measured in ``metrics/latency.py`` is the latency the method
actually has, not an artefact of batch processing.

Encoders consume one modality at its **native** rate and emit spikes on that same
timebase. Merging the four differently-rated spike trains onto one simulation
tick grid is ``clock.py``'s job, deliberately kept separate: the encoders know
nothing about the global clock, which is what lets the clock strategy be swapped
for the C1 ablation without touching any encoder.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class SpikeTrain:
    """Sparse binary spike output from one encoder.

    Attributes
    ----------
    spikes:
        ``[n_samples, n_units]`` uint8, values in {0, 1}. Dense storage is fine at
        these sizes; the sparsity is exploited by the network, not by the array.
    rate_hz:
        Native rate of the source modality. Carried explicitly so the clock never
        has to infer it.
    unit_names:
        Length ``n_units``. Populated by the encoder so a raster plot or an
        attribution can be traced back to a physical channel.
    """

    spikes: np.ndarray
    rate_hz: int
    unit_names: list[str]

    def __post_init__(self) -> None:
        if self.spikes.ndim != 2:
            raise ValueError(f"spikes must be 2-D, got shape {self.spikes.shape}")
        if len(self.unit_names) != self.spikes.shape[1]:
            raise ValueError(
                f"{len(self.unit_names)} unit names for {self.spikes.shape[1]} units"
            )

    @property
    def n_units(self) -> int:
        return self.spikes.shape[1]

    @property
    def n_samples(self) -> int:
        return self.spikes.shape[0]

    @property
    def mean_firing_rate_hz(self) -> float:
        """Spikes per unit per second. The number that drives the energy result."""
        if self.n_samples == 0:
            return 0.0
        return float(self.spikes.sum()) / self.n_units / (self.n_samples / self.rate_hz)

    @property
    def sparsity(self) -> float:
        """Fraction of (sample, unit) slots carrying a spike."""
        return float(self.spikes.mean())


class SpikeEncoder(ABC):
    """Base class for all modality encoders.

    Lifecycle::

        enc = SomeEncoder(...)
        enc.fit(train_signal)      # calibrate thresholds / field centres
        enc.reset()                # clear streaming state
        train = enc.encode(signal) # causal, stateful

    ``fit`` must only ever see training data. Calibrating a threshold on the test
    set leaks the test distribution into the spike rate, and therefore into the
    energy number -- a subtle way to accidentally fabricate an energy advantage.
    """

    def __init__(self, n_channels: int, rate_hz: int, name: str = "") -> None:
        self.n_channels = n_channels
        self.rate_hz = rate_hz
        self.name = name or type(self).__name__
        self._fitted = False

    @abstractmethod
    def fit(self, signal: np.ndarray) -> "SpikeEncoder":
        """Calibrate on training data. ``signal`` is ``[n_samples, n_channels]``."""

    @abstractmethod
    def encode(self, signal: np.ndarray) -> SpikeTrain:
        """Encode ``[n_samples, n_channels]`` into spikes at ``self.rate_hz``."""

    @abstractmethod
    def reset(self) -> None:
        """Clear streaming state between independent sequences.

        Forgetting this leaks the end of one recording into the start of the next
        and quietly corrupts every window at a file boundary.
        """

    @property
    @abstractmethod
    def n_units(self) -> int:
        """Output unit count. Determines the first layer's input width."""

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                f"{self.name}.fit() must be called on training data before encode()"
            )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(channels={self.n_channels}, "
            f"units={self.n_units}, rate={self.rate_hz}Hz, fitted={self._fitted})"
        )
