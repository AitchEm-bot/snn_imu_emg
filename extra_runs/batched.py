"""The original encoders and resampling, applied to many windows in one go.

Same arithmetic as src/sie/encoding, with a window axis in front. The originals
handle one 200 ms window at a time, which makes building the data slower than
training on it. tests/test_extra_runs.py checks both against each other exactly.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


def _delta(enc, x):
    """DeltaEncoder.encode, starting from a reset encoder, for x = [window, sample, channel]."""
    n, ticks, c = x.shape
    on, off = np.zeros((2, n, ticks, c), np.uint8)
    ref, last = x[:, 0].copy(), np.full((n, c), -enc.refractory_samples - 1, np.int64)
    for t in range(ticks):
        ready, delta = (t - last) >= enc.refractory_samples, x[:, t] - ref
        up, down = ready & (delta > enc.theta), ready & (delta < -enc.theta)
        on[:, t], off[:, t] = up, down
        ref = np.where(up, ref + enc.theta, ref)
        ref = np.where(down, ref - enc.theta, ref)
        last = np.where(up | down, t, last)
    return np.concatenate([on, off], axis=2) if enc.bipolar else on | off


def _rate(enc, x):
    """PopulationRateEncoder.encode (deterministic), starting from a reset encoder."""
    if enc.stochastic:
        raise ValueError("only the deterministic rate encoder is supported")
    n, ticks, _ = x.shape
    gauss = np.exp(-0.5 * ((x[..., None] - enc.centres) / enc.sigma[:, None]) ** 2)
    rates = (enc.min_rate_hz + (enc.max_rate_hz - enc.min_rate_hz) * gauss).reshape(n, ticks, enc.n_units)
    spikes, phase = np.zeros((n, ticks, enc.n_units), np.uint8), np.zeros((n, enc.n_units))
    for t in range(ticks):
        phase = phase + rates[:, t] * (1.0 / enc.rate_hz)
        fired = phase >= 1.0
        spikes[:, t] = fired
        phase = np.where(fired, phase - 1.0, phase)
    return spikes


def spikes(windows, encoders, grid, chunk=1000):
    """TickGridDataset for every window: {sensor: [window, arriving tick, unit]} and the ticks."""
    ticks = {m: np.flatnonzero(grid.arrivals[m]) for m in encoders}
    out = {m: np.zeros((len(windows), len(t), encoders[m].n_units), np.uint8) for m, t in ticks.items()}
    kinds = {"DeltaEncoder": _delta, "PopulationRateEncoder": _rate}
    for i in range(0, len(windows), chunk):
        part = windows[i:i + chunk]
        for m, enc in encoders.items():
            x = np.stack([w.inputs[m] for w in part]).astype(np.float64)
            s, src = kinds[type(enc).__name__](enc, x), grid.sample_index[m][ticks[m]]
            keep = src < s.shape[1]
            out[m][i:i + chunk][:, keep] = s[:, src[keep]]
    return out, ticks


def common_rate(windows, clock, rate, chunk=1000):
    """CommonRateDataset for every window: [window, channel, sample] at one rate."""
    parts = []
    for i in range(0, len(windows), chunk):
        streams = []
        for m in sorted(windows[0].inputs):
            x = np.stack([w.inputs[m] for w in windows[i:i + chunk]])
            if clock.rates_hz[m] != rate:
                ratio = Fraction(rate, clock.rates_hz[m]).limit_denominator(4000)
                x = resample_poly(x, up=ratio.numerator, down=ratio.denominator, axis=1)
            streams.append(x)
        n = min(s.shape[1] for s in streams)
        parts.append(np.concatenate([s[:, :n] for s in streams], axis=2).transpose(0, 2, 1).astype(np.float32))
    return np.concatenate(parts)
