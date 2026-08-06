"""Multi-rate clock -- how four streams at 1111 / 148 / 148 / 74 Hz share one
simulation tick grid without resampling any of them.

THIS MODULE IS THE CONTRIBUTION (claim C1). Read ARCHITECTURE.md section 4 first.

The problem
-----------
Lava, like any clocked SNN simulator, advances in discrete timesteps. The four
DB8 modalities have no practical common tick: 1111 = 11 x 101 and 148 = 4 x 37,
so lcm(1111, 148, 74) = 164,428. An exact common grid would run the simulation
148x faster than the fastest sensor. Idle ticks still cost neuron updates, so
that grid does not merely waste time -- it destroys the energy claim outright.

The resolution
--------------
Run the base tick at the FASTEST native rate (1111 Hz, dt = 0.900 ms) and give
each slower modality a fractional phase accumulator:

    step_m  = f_base / f_m          emg 1.000, acc 7.507, gyro 7.507, mag 15.014

    phase_m += 1 every tick
    when phase_m >= step_m:  phase_m -= step_m;  emit the next REAL sample of m
    otherwise:               emit nothing

The critical property: **a slow modality is silent between its own samples.**
Not zeros, not a held last value -- silence. In an event-driven network silence
costs nothing, which is exactly why an SNN can natively host mismatched rates and
a synchronous CNN cannot. No sample is invented and no sample is discarded.

Three strategies are implemented because the paper needs to compare them:

  phase_accumulator  the proposal
  resample_common    the control -- resample everything to one rate, which is
                     what a conventional pipeline is forced to do (and what the
                     CNN baseline always receives)
  lcm                implemented only to demonstrate why it is untenable
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from math import gcd

import numpy as np

from .base import SpikeTrain

log = logging.getLogger(__name__)


def lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


@dataclass
class TickGrid:
    """The unified simulation timebase and each modality's arrival schedule.

    Attributes
    ----------
    base_rate_hz:
        Simulation tick rate.
    n_ticks:
        Ticks in this window.
    arrivals:
        modality -> boolean ``[n_ticks]``. True where that modality delivers a
        real sample. Row sums are the modality's sample count in the window.
    sample_index:
        modality -> int ``[n_ticks]``. Index into that modality's own sample
        array at each tick; -1 where nothing arrives.
    """

    base_rate_hz: int
    n_ticks: int
    arrivals: dict[str, np.ndarray] = field(default_factory=dict)
    sample_index: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def dt_s(self) -> float:
        return 1.0 / self.base_rate_hz

    @property
    def dt_ms(self) -> float:
        return 1000.0 / self.base_rate_hz

    def duty_cycle(self, modality: str) -> float:
        """Fraction of ticks on which this modality is active.

        The complement is free silence -- the quantity C1 is about. For mag at a
        1111 Hz base this is ~0.067, i.e. it is idle 93% of ticks and pays nothing
        for them.
        """
        return float(self.arrivals[modality].mean())

    def summary(self) -> str:
        lines = [
            f"base {self.base_rate_hz} Hz, dt {self.dt_ms:.3f} ms, {self.n_ticks} ticks",
            "modality   arrivals   duty",
        ]
        for m, arr in self.arrivals.items():
            lines.append(f"{m:<10} {int(arr.sum()):>8}   {self.duty_cycle(m):>5.3f}")
        return "\n".join(lines)


class MultiRateClock:
    """Builds a :class:`TickGrid` and merges native-rate spike trains onto it."""

    def __init__(
        self,
        rates_hz: dict[str, int],
        *,
        strategy: str = "phase_accumulator",
        base_rate_hz: int | None = None,
        lcm_max_ticks: int = 200_000,
    ) -> None:
        if not rates_hz:
            raise ValueError("rates_hz must not be empty")
        self.rates_hz = dict(rates_hz)
        self.strategy = strategy
        self.lcm_max_ticks = lcm_max_ticks

        if strategy == "phase_accumulator":
            # Fastest modality drives the clock: no stream is ever upsampled, and
            # the fastest one needs no accumulator at all.
            self.base_rate_hz = base_rate_hz or max(rates_hz.values())
        elif strategy == "resample_common":
            self.base_rate_hz = base_rate_hz or max(rates_hz.values())
        elif strategy == "lcm":
            base = 1
            for r in rates_hz.values():
                base = lcm(base, r)
            self.base_rate_hz = base
            log.warning(
                "lcm strategy: base rate is %d Hz (%.0fx the fastest sensor). "
                "This is implemented to document why it is untenable, not to use.",
                base, base / max(rates_hz.values()),
            )
        else:
            raise ValueError(f"unknown clock strategy {strategy!r}")

        self.steps = {m: self.base_rate_hz / r for m, r in self.rates_hz.items()}

    # -- grid construction --------------------------------------------------

    def build_grid(self, duration_s: float) -> TickGrid:
        n_ticks = int(round(duration_s * self.base_rate_hz))
        if n_ticks > self.lcm_max_ticks:
            raise ValueError(
                f"{n_ticks} ticks exceeds lcm_max_ticks={self.lcm_max_ticks}. "
                f"With strategy={self.strategy!r} at {self.base_rate_hz} Hz this is "
                f"the intended guard, not a bug -- see ARCHITECTURE.md 4.2."
            )

        grid = TickGrid(base_rate_hz=self.base_rate_hz, n_ticks=n_ticks)

        for modality, step in self.steps.items():
            arrivals = np.zeros(n_ticks, dtype=bool)
            index = np.full(n_ticks, -1, dtype=np.int64)

            phase = 0.0
            sample = 0
            for tick in range(n_ticks):
                phase += 1.0
                if phase >= step - 1e-12:
                    phase -= step
                    arrivals[tick] = True
                    index[tick] = sample
                    sample += 1

            grid.arrivals[modality] = arrivals
            grid.sample_index[modality] = index

        return grid

    # -- merging ------------------------------------------------------------

    def merge(
        self, trains: dict[str, SpikeTrain], grid: TickGrid | None = None
    ) -> dict[str, np.ndarray]:
        """Place each native-rate spike train onto the tick grid.

        Returns modality -> ``[n_ticks, n_units]`` uint8. Rows where the modality
        did not deliver a sample are all-zero: that is the silence, and it is the
        whole point. Nothing is interpolated and no value is held.
        """
        if grid is None:
            duration = max(t.n_samples / t.rate_hz for t in trains.values())
            grid = self.build_grid(duration)

        out: dict[str, np.ndarray] = {}
        for modality, train in trains.items():
            if modality not in grid.arrivals:
                raise KeyError(f"modality {modality!r} not in clock grid")

            arrivals = grid.arrivals[modality]
            index = grid.sample_index[modality]
            merged = np.zeros((grid.n_ticks, train.n_units), dtype=np.uint8)

            active = np.flatnonzero(arrivals)
            src = index[active]
            # Trailing ticks can index past the end when the window does not
            # divide evenly; drop them rather than wrapping or padding.
            keep = src < train.n_samples
            merged[active[keep]] = train.spikes[src[keep]]
            out[modality] = merged

        return out

    # -- control condition --------------------------------------------------

    def resample_common_view(
        self, signals: dict[str, np.ndarray], target_rate_hz: int
    ) -> dict[str, np.ndarray]:
        """The control condition, and the CNN baseline's only possible input.

        Every stream is resampled to one rate. Upsampling the slow streams invents
        samples that were never measured and makes the network pay for them on
        every tick; downsampling the fast streams destroys EMG bandwidth. Both
        arms are run in ``scripts/07_ablation_rates.py``.

        If this view matches or beats ``phase_accumulator`` on the
        accuracy-per-joule plane, claim C1 is not supported. Report that.
        """
        from scipy.signal import resample_poly
        from fractions import Fraction

        out = {}
        for modality, x in signals.items():
            src = self.rates_hz[modality]
            if src == target_rate_hz:
                out[modality] = np.asarray(x)
                continue
            ratio = Fraction(target_rate_hz, src).limit_denominator(4000)
            out[modality] = resample_poly(
                x, up=ratio.numerator, down=ratio.denominator, axis=0
            )
        return out


def describe_mismatch(rates_hz: dict[str, int]) -> str:
    """Human summary of the rate spread -- for the paper's methods paragraph."""
    slowest = min(rates_hz.values())
    lines = ["modality   rate Hz   ratio to slowest   step @ fastest-base"]
    fastest = max(rates_hz.values())
    for m, r in sorted(rates_hz.items(), key=lambda kv: -kv[1]):
        lines.append(f"{m:<10} {r:>7}   {r / slowest:>16.2f}   {fastest / r:>18.3f}")
    exact = 1
    for r in rates_hz.values():
        exact = lcm(exact, r)
    lines.append(f"\nexact LCM tick grid would be {exact:,} Hz "
                 f"({exact / fastest:.0f}x the fastest sensor) -- untenable")
    return "\n".join(lines)
