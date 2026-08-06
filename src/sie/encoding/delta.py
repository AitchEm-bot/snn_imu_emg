"""Send-on-delta (threshold-crossing) encoder -- for EMG.

This is the "if it passed the threshold" step from the project brief.

EMG is high-rate, high-bandwidth, roughly zero-mean and bursty. What matters is
*change*, not absolute level, which makes delta modulation the natural encoding:
emit a spike only when the signal has moved more than theta since the last spike.

    if x[t] - x_ref > +theta:  emit ON  spike; x_ref += theta
    if x[t] - x_ref < -theta:  emit OFF spike; x_ref -= theta

Bipolar output: each input channel becomes two spike units (ON for rising, OFF
for falling), so DB8's 16 EMG channels give 32 spike inputs. Sign matters for
myoelectric signals and a single unipolar channel throws it away.

THETA SETS THE ENERGY RESULT
----------------------------
Lower theta means more spikes, more SynOps, more joules, and usually better
accuracy. A single hand-picked theta is the most common way neuromorphic energy
claims get inflated. Sweep it (``encoders.yaml -> delta.sweep_percentiles``) and
report the whole accuracy-energy curve. ``calibrate_for_target_rate`` exists so
the sweep can be specified in interpretable units (target firing rate) rather
than in arbitrary threshold values.
"""

from __future__ import annotations

import logging

import numpy as np

from .base import SpikeEncoder, SpikeTrain

log = logging.getLogger(__name__)


class DeltaEncoder(SpikeEncoder):
    """Per-channel send-on-delta encoder with optional bipolar output.

    Parameters
    ----------
    theta_mode:
        ``"percentile"`` -- theta is a percentile of ``|diff(x)|`` on the training
        set (default, robust to EMG's heavy tails).
        ``"fixed"`` -- caller supplies theta directly.
        ``"target_rate"`` -- theta is searched so the mean firing rate hits
        ``target_firing_rate_hz``; use this for interpretable sweeps.
    target_firing_rate_hz:
        Spikes per second **per input channel**, counting ON and OFF together.
        Note this is not the same as ``SpikeTrain.mean_firing_rate_hz``, which is
        per *unit*: with ``bipolar=True`` each channel becomes two units, so a
        50 Hz target reads back as ~25 Hz per unit. Both numbers are correct;
        confusing them halves or doubles every energy estimate downstream.
    refractory_samples:
        Minimum gap between spikes on one unit. Bounds the worst-case firing rate,
        which bounds worst-case energy -- a property worth having when the claim
        is about energy.
    """

    def __init__(
        self,
        n_channels: int,
        rate_hz: int,
        *,
        bipolar: bool = True,
        theta_mode: str = "percentile",
        theta_percentile: float = 90.0,
        theta_fixed: float | np.ndarray | None = None,
        target_firing_rate_hz: float = 50.0,
        refractory_samples: int = 1,
        name: str = "delta",
    ) -> None:
        super().__init__(n_channels, rate_hz, name)
        self.bipolar = bipolar
        self.theta_mode = theta_mode
        self.theta_percentile = theta_percentile
        self.target_firing_rate_hz = target_firing_rate_hz
        self.refractory_samples = max(1, int(refractory_samples))

        self.theta = self._broadcast(theta_fixed) if theta_fixed is not None else None
        self._x_ref: np.ndarray | None = None
        self._last_spike: np.ndarray | None = None
        if theta_fixed is not None:
            self._fitted = True

    @property
    def n_units(self) -> int:
        return self.n_channels * (2 if self.bipolar else 1)

    # -- calibration --------------------------------------------------------

    def fit(self, signal: np.ndarray) -> "DeltaEncoder":
        """Calibrate theta per channel. Training data only."""
        signal = np.asarray(signal, dtype=np.float64)
        self._check_channels(signal)

        if self.theta_mode == "fixed":
            if self.theta is None:
                raise ValueError("theta_mode='fixed' requires theta_fixed")
        elif self.theta_mode == "percentile":
            diffs = np.abs(np.diff(signal, axis=0))
            self.theta = np.percentile(diffs, self.theta_percentile, axis=0)
        elif self.theta_mode == "target_rate":
            self.theta = self.calibrate_for_target_rate(
                signal, self.target_firing_rate_hz
            )
        else:
            raise ValueError(f"unknown theta_mode {self.theta_mode!r}")

        # A zero threshold makes every sample a spike -- a dead channel would
        # otherwise silently become the most expensive one in the network.
        floor = 1e-8
        n_clamped = int((self.theta < floor).sum())
        if n_clamped:
            log.warning("%s: %d channel(s) had theta<%g; clamped", self.name, n_clamped, floor)
        self.theta = np.maximum(self.theta, floor)

        self._fitted = True
        log.info(
            "%s calibrated: theta median %.4g (min %.4g, max %.4g)",
            self.name, float(np.median(self.theta)), float(self.theta.min()), float(self.theta.max()),
        )
        return self

    def calibrate_for_target_rate(
        self,
        signal: np.ndarray,
        target_hz: float,
        *,
        iters: int = 20,
        max_calib_samples: int = 20_000,
        n_chunks: int = 8,
    ) -> np.ndarray:
        """Bisection search for a per-channel theta hitting ``target_hz``.

        Firing rate is monotonically decreasing in theta, so bisection converges
        reliably. The count at each candidate theta is obtained by *running the
        encoder*, not by a closed form.

        That matters. The obvious shortcut -- total absolute excursion divided by
        theta -- silently assumes the signal ramps monotonically. EMG oscillates,
        so once theta exceeds the local peak-to-peak the reference never advances
        and the encoder emits nothing, while the closed form still happily
        predicts ``excursion / theta`` spikes. Calibrating against that estimate
        returns a theta several times the signal amplitude and the channel goes
        permanently silent.

        Running the encoder is exact but costs a Python loop, so calibration uses
        ``n_chunks`` evenly-spaced contiguous windows totalling at most
        ``max_calib_samples``. Contiguous matters -- delta coding is stateful, and
        a strided subsample would fabricate jumps between neighbouring samples.
        Spread across the recording matters too, so calibration sees both rest and
        contraction rather than whichever the file happens to start with.
        """
        signal = np.asarray(signal, dtype=np.float64)
        calib = self._calibration_subsample(signal, max_calib_samples, n_chunks)
        duration_s = calib.shape[0] / self.rate_hz
        target_spikes = target_hz * duration_s

        diffs = np.abs(np.diff(signal, axis=0))
        lo = np.full(self.n_channels, 1e-8)
        # Peak-to-peak upper bound: above the full range of a channel, no theta
        # can ever fire, so the bracket is guaranteed to contain the solution.
        hi = np.maximum(signal.max(axis=0) - signal.min(axis=0),
                        np.maximum(diffs.max(axis=0), 1e-7))

        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            counts = self._count_spikes(calib, mid)
            too_many = counts > target_spikes
            lo = np.where(too_many, mid, lo)      # need a larger theta
            hi = np.where(too_many, hi, mid)      # need a smaller theta

        theta = 0.5 * (lo + hi)

        achieved = self._count_spikes(calib, theta) / max(duration_s, 1e-9)
        off = np.abs(achieved - target_hz) / max(target_hz, 1e-9)
        if np.median(off) > 0.25:
            log.warning(
                "%s: target_rate calibration median error %.0f%% "
                "(target %.1f Hz, achieved median %.1f Hz). The bracket may not "
                "contain a solution for some channels.",
                self.name, np.median(off) * 100, target_hz, float(np.median(achieved)),
            )
        return theta

    def _calibration_subsample(
        self, signal: np.ndarray, max_samples: int, n_chunks: int
    ) -> np.ndarray:
        """Evenly-spaced contiguous chunks, concatenated."""
        n = signal.shape[0]
        if n <= max_samples:
            return signal
        chunk = max(2, max_samples // n_chunks)
        starts = np.linspace(0, n - chunk, n_chunks).astype(int)
        return np.concatenate([signal[s:s + chunk] for s in starts], axis=0)

    # -- encoding -----------------------------------------------------------

    def reset(self) -> None:
        self._x_ref = None
        self._last_spike = None

    def encode(self, signal: np.ndarray) -> SpikeTrain:
        self._require_fitted()
        signal = np.asarray(signal, dtype=np.float64)
        self._check_channels(signal)

        n, c = signal.shape
        if self._x_ref is None:
            # Anchor on the first sample so a large DC offset does not produce a
            # spike avalanche in the first few ticks.
            self._x_ref = signal[0].copy()
            self._last_spike = np.full(c, -self.refractory_samples - 1, dtype=np.int64)

        on = np.zeros((n, c), dtype=np.uint8)
        off = np.zeros((n, c), dtype=np.uint8)
        x_ref = self._x_ref
        last = self._last_spike
        theta = self.theta

        for t in range(n):
            ready = (t - last) >= self.refractory_samples
            delta = signal[t] - x_ref

            fire_on = ready & (delta > theta)
            fire_off = ready & (delta < -theta)

            on[t, fire_on] = 1
            off[t, fire_off] = 1

            # Step the reference by exactly theta (not to x[t]) so a fast ramp
            # produces a spike train whose *rate* encodes the slope. Snapping to
            # x[t] would collapse any ramp to a single spike.
            x_ref = np.where(fire_on, x_ref + theta, x_ref)
            x_ref = np.where(fire_off, x_ref - theta, x_ref)
            last = np.where(fire_on | fire_off, t, last)

        self._x_ref = x_ref
        self._last_spike = last

        if self.bipolar:
            spikes = np.concatenate([on, off], axis=1)
            names = (
                [f"emg{ch}_ON" for ch in range(c)] + [f"emg{ch}_OFF" for ch in range(c)]
            )
        else:
            spikes = (on | off)
            names = [f"emg{ch}" for ch in range(c)]

        return SpikeTrain(spikes=spikes, rate_hz=self.rate_hz, unit_names=names)

    # -- helpers ------------------------------------------------------------

    def _count_spikes(self, signal: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Spike count per channel (ON + OFF) for a candidate theta.

        Runs the actual encoder dynamics. See
        :meth:`calibrate_for_target_rate` for why the closed-form shortcut is
        wrong on oscillating signals.
        """
        n, c = signal.shape
        x_ref = signal[0].copy()
        last = np.full(c, -self.refractory_samples - 1, dtype=np.int64)
        counts = np.zeros(c, dtype=np.float64)

        for t in range(n):
            ready = (t - last) >= self.refractory_samples
            delta = signal[t] - x_ref
            fire_on = ready & (delta > theta)
            fire_off = ready & (delta < -theta)
            fired = fire_on | fire_off
            counts += fired
            x_ref = np.where(fire_on, x_ref + theta, x_ref)
            x_ref = np.where(fire_off, x_ref - theta, x_ref)
            last = np.where(fired, t, last)

        return counts

    def _broadcast(self, theta) -> np.ndarray:
        arr = np.asarray(theta, dtype=np.float64)
        return np.full(self.n_channels, float(arr)) if arr.ndim == 0 else arr

    def _check_channels(self, signal: np.ndarray) -> None:
        if signal.ndim != 2 or signal.shape[1] != self.n_channels:
            raise ValueError(
                f"{self.name} expects [n, {self.n_channels}], got {signal.shape}"
            )
