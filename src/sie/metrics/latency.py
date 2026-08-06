"""Latency: the algorithmic bound and the wall-clock measurement, kept apart.

These are DIFFERENT NUMBERS and conflating them is the most common overstatement
in neuromorphic papers.

ALGORITHMIC LATENCY is a property of the architecture: how much signal must
arrive before a prediction exists.

    window_ms + (ticks BEYOND the window) * dt,   dt = 1 / base_rate_hz

For this design: 222 ticks x 0.900 ms = 199.8 ms, which IS the 200 ms window --
the network integrates each sample as it arrives. There are no ticks beyond it,
so the algorithmic latency is **200 ms**, not 400.

An earlier version added the window to the ticks that span it and reported
399.8 ms. That formula implicitly assumes buffer-then-replay, which is the
synchronous behaviour this whole design exists to avoid; the formula and the
mechanism could not both be right.

WALL-CLOCK LATENCY is a property of the machine you measured on. A CPU simulation
of Loihi is not fast; it is faithful. Reporting simulation wall-clock as though it
were hardware latency would claim the opposite of the truth, since the simulator is
orders of magnitude SLOWER than the chip it models.

So both are reported, labelled, and never added together.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


@dataclass
class LatencyReport:
    window_ms: float
    n_ticks: int
    tick_ms: float
    algorithmic_ms: float
    wall_clock_ms_per_sample: float | None = None
    wall_clock_device: str | None = None
    n_samples_timed: int = 0

    def summary(self) -> str:
        spanned = self.window_ms / self.tick_ms if self.tick_ms else 0.0
        lines = [
            f"algorithmic latency   {self.algorithmic_ms:8.1f} ms",
            f"  {self.n_ticks} ticks x {self.tick_ms:.3f} ms = "
            f"{self.n_ticks * self.tick_ms:.1f} ms, which IS the {self.window_ms:.0f} ms "
            f"window ({spanned:.0f} ticks span it) -- they are not added.",
        ]
        if self.wall_clock_ms_per_sample is not None:
            lines.append(
                f"wall clock            {self.wall_clock_ms_per_sample:8.1f} ms/sample  "
                f"on {self.wall_clock_device} over {self.n_samples_timed} samples"
            )
            lines.append(
                "  NOT a hardware figure. A CPU simulation of Loihi is faithful, "
                "not fast; the chip is far quicker than its simulator."
            )
        return "\n".join(lines)


def algorithmic_latency(window_ms: float, n_ticks: int, base_rate_hz: float,
                        warmup_ticks: int = 0) -> LatencyReport:
    """The architectural bound, WITHOUT double-counting the window.

    The ticks ARE the window. 222 ticks at 0.900 ms span 199.8 ms, which is the
    200 ms window itself -- the network integrates each sample as it arrives
    rather than buffering the window and then replaying it. Adding the two gives
    ~400 ms and silently assumes buffer-then-replay, which is the synchronous
    behaviour the whole multi-rate design exists to avoid. The formula and the
    mechanism cannot both be right.

    So: latency is the time until the last sample in the window has arrived and
    been integrated, plus any EXTRA integration ticks run after it (there are
    none in the current design), plus the warm-up the readout discards.
    """
    tick_ms = 1000.0 / float(base_rate_hz)
    ticks_spanning_window = float(window_ms) / tick_ms
    extra_ticks = max(0.0, int(n_ticks) - ticks_spanning_window)

    return LatencyReport(
        window_ms=float(window_ms),
        n_ticks=int(n_ticks),
        tick_ms=tick_ms,
        # window fill (== the ticks that carry it) + any integration beyond it
        algorithmic_ms=float(window_ms) + extra_ticks * tick_ms,
    )


@contextmanager
def timed(collector: list):
    started = time.perf_counter()
    yield
    collector.append((time.perf_counter() - started) * 1000.0)


def measure_wall_clock(model, batches, device: str = "cpu", warmup_batches: int = 2) -> dict:
    """Median wall-clock milliseconds per sample. Warm-up batches are discarded.

    Median, not mean: the first timed batches carry allocator and cache effects
    that are not part of the steady-state cost, and a mean lets one outlier
    dominate a small sample.
    """
    import torch

    timings: list[float] = []
    counts: list[int] = []
    # Callers commonly pass a closure to bind extra arguments (arrival masks, for
    # instance). A plain function has no .eval(), and calling it unconditionally
    # turned this into an AttributeError that took the whole energy report down.
    if hasattr(model, "eval"):
        model.eval()
    with torch.no_grad():
        for i, batch in enumerate(batches):
            inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
            size = next(iter(inputs.values())).shape[0] if isinstance(inputs, dict) \
                else inputs.shape[0]
            started = time.perf_counter()
            model(inputs)
            elapsed = (time.perf_counter() - started) * 1000.0
            if i >= warmup_batches:
                timings.append(elapsed)
                counts.append(size)

    if not timings:
        return {"wall_clock_ms_per_sample": None, "n_samples_timed": 0}
    per_sample = np.array(timings) / np.array(counts)
    return {
        "wall_clock_ms_per_sample": float(np.median(per_sample)),
        "wall_clock_p90_ms": float(np.percentile(per_sample, 90)),
        "n_samples_timed": int(sum(counts)),
        "device": device,
        "caveat": "simulation wall clock, NOT hardware latency",
    }
