"""Assemble the pipeline: cache -> windows -> encoders -> clock -> tensors.

One place, because the SNN script, the CNN script, the energy report and the
ablation must all build the SAME data. If each script assembled it separately,
"the SNN and the CNN were compared on the same windows" would be a claim resting
on four copies of the code agreeing.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import cache
from .data.dataset import MultiRateDb8Dataset, multirate_collate
from .data.windows import apply_normaliser, fit_normaliser, make_windows, split_by_repetition
from .encoding.clock import MultiRateClock
from .encoding.delta import DeltaEncoder
from .encoding.rate import PopulationRateEncoder

log = logging.getLogger(__name__)


def load_recordings(cache_dir, subjects, acquisitions):
    recordings = []
    for subject in subjects:
        for acquisition in acquisitions:
            path = cache.cache_path(Path(cache_dir), subject, acquisition)
            if not path.exists():
                log.warning("%s missing -- run 01_decimate_cache.py", path.name)
                continue
            recordings.append(cache.load(path))
    if not recordings:
        raise FileNotFoundError(f"no cached recordings in {cache_dir}")
    return recordings


def build_windows(recordings, data_cfg, *, length_ms=200, stride_ms=20):
    modalities = data_cfg["modalities"]
    inputs = tuple(m for m, spec in modalities.items() if spec.get("role") == "input")
    target = next(m for m, spec in modalities.items() if spec.get("role") == "target")

    windows = []
    for rec in recordings:
        windows += make_windows(rec, length_ms=length_ms, stride_ms=stride_ms,
                                target_key=target, input_keys=inputs)
    return windows, inputs, target


def build_encoders(train_windows, encoder_cfg, data_cfg, input_modalities):
    """Fit one encoder per modality on TRAINING windows only.

    Encoder calibration is a fitted statistic like any other -- theta comes from
    the signal's percentiles and the receptive fields from its range. Fitting them
    on all the data leaks the test distribution into the representation, and it
    does so before any model is involved, where nobody thinks to look.
    """
    modalities = data_cfg["modalities"]
    encoders = {}

    for modality in input_modalities:
        spec = modalities[modality]
        rate = int(spec["native_rate_hz"])
        signal = np.concatenate([w.inputs[modality] for w in train_windows], axis=0)
        n_channels = signal.shape[1]

        kind = spec.get("encoder", "rate")
        if kind == "delta":
            cfg = encoder_cfg.get("delta", {})
            encoder = DeltaEncoder(
                n_channels, rate,
                bipolar=bool(cfg.get("bipolar", True)),
                theta_mode=cfg.get("theta_mode", "percentile"),
                theta_percentile=float(cfg.get("theta_percentile", 90.0)),
                refractory_samples=int(cfg.get("refractory_samples", 0)),
            )
            encoder.fit(signal)
        else:
            cfg = encoder_cfg.get("rate", {})
            # A modality cannot fire faster than it is sampled. The configured
            # ceiling is global (148 Hz), and applying it to the 74 Hz
            # magnetometer lets the phase accumulator accrue debt it can never
            # discharge -- the unit keeps firing after the value has left its
            # receptive field, roughly doubling mag's spike count and inventing
            # spikes the signal does not support.
            configured_max = cfg.get("max_rate_hz")
            max_rate = min(float(configured_max), float(rate)) if configured_max else float(rate)
            if configured_max and max_rate < float(configured_max):
                log.info("  %-5s max_rate_hz capped %g -> %g Hz (its own sample rate)",
                         modality, float(configured_max), max_rate)
            encoder = PopulationRateEncoder(
                n_channels, rate,
                n_fields=int(cfg.get("n_fields", 8)),
                field_sigma_frac=float(cfg.get("field_sigma_frac", 0.15)),
                max_rate_hz=max_rate,
                stochastic=bool(cfg.get("stochastic", False)),
            )
            encoder.fit(signal)
        encoders[modality] = encoder
        log.info("  %-5s %3d ch -> %4d units (%s)", modality, n_channels,
                 encoder.n_units, kind)
    return encoders


def build_clock(data_cfg, encoder_cfg, input_modalities, window_ms):
    rates = {m: int(data_cfg["modalities"][m]["native_rate_hz"]) for m in input_modalities}
    clock_cfg = encoder_cfg.get("clock", {})
    clock = MultiRateClock(
        rates,
        strategy=clock_cfg.get("strategy", "phase_accumulator"),
        base_rate_hz=clock_cfg.get("base_rate_hz"),
    )
    grid = clock.build_grid(window_ms / 1000.0)
    return clock, grid


class TickGridDataset(MultiRateDb8Dataset):
    """Encodes at native rate, then places spikes on the shared tick grid.

    The merge step is where the multi-rate claim becomes concrete: a modality's
    rows are all-zero on ticks where it delivered nothing. Nothing is interpolated
    and no value is held, so the silence is real and the branch can be gated on it.
    """

    def __init__(self, windows, encoders, clock, grid):
        super().__init__(windows, encoders=encoders, clock=clock)
        self.grid = grid

    def __getitem__(self, index):
        window = self.windows[index]
        trains = {}
        for modality, encoder in self.encoders.items():
            encoder.reset()
            trains[modality] = encoder.encode(window.inputs[modality])

        merged = self.clock.merge(trains, self.grid)
        # [n_ticks, n_units] -> [n_units, n_ticks], which is what the branches take.
        inputs = {m: torch.from_numpy(np.ascontiguousarray(v.T, dtype=np.float32))
                  for m, v in merged.items()}
        return (inputs,
                torch.from_numpy(np.ascontiguousarray(window.target, dtype=np.float32)),
                int(window.label))


class CommonRateDataset(MultiRateDb8Dataset):
    """The CNN baseline's view: every stream upsampled to one rate, concatenated.

    This is not a handicap imposed on the CNN. It is what a synchronous
    architecture is forced to do with mismatched sensors, and it is precisely the
    cost the SNN claims to avoid: a 74 Hz magnetometer upsampled to 1111 Hz
    contributes fifteen interpolated samples for every measured one, and every
    convolution pays for all sixteen.
    """

    def __init__(self, windows, clock, target_rate_hz: int):
        super().__init__(windows, encoders=None, clock=clock)
        self.target_rate_hz = int(target_rate_hz)

    def __getitem__(self, index):
        window = self.windows[index]
        resampled = self.clock.resample_common_view(window.inputs, self.target_rate_hz)
        lengths = {v.shape[0] for v in resampled.values()}
        n = min(lengths)
        stacked = np.concatenate([resampled[m][:n] for m in sorted(resampled)], axis=1)
        return (torch.from_numpy(np.ascontiguousarray(stacked.T, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(window.target, dtype=np.float32)),
                int(window.label))


def prepare(data_cfg, encoder_cfg, *, cache_dir, **kwargs):
    """Everything up to the DataLoaders, shared by every downstream script."""
    scope = data_cfg["scope"]
    recordings = load_recordings(cache_dir, scope["subjects"], scope["acquisitions"])
    return _prepare_from(recordings, data_cfg, encoder_cfg, **kwargs)


def _prepare_from(recordings, data_cfg, encoder_cfg, *, length_ms=200, stride_ms=20,
                  test_repetitions=(9, 10), val_repetitions=(8,), max_windows=None,
                  normalise=True):
    windows, input_modalities, target_key = build_windows(
        recordings, data_cfg, length_ms=length_ms, stride_ms=stride_ms)

    if max_windows and len(windows) > max_windows:
        # Deterministic stride-based subsample, not a random one: it keeps the
        # repetition structure intact so the split still means what it says.
        step = len(windows) // max_windows
        windows = windows[::step][:max_windows]
        log.info("subsampled to %d windows for a fast run", len(windows))

    train, test = split_by_repetition(windows, tuple(test_repetitions))
    train, val = split_by_repetition(train, tuple(val_repetitions))
    if not train or not val or not test:
        raise ValueError(
            f"empty split (train {len(train)}, val {len(val)}, test {len(test)}). "
            "Check that the recording actually contains those repetition numbers."
        )
    log.info("split by repetition: train %d, val %d, test %d", len(train), len(val), len(test))

    stats = None
    if normalise:
        stats = fit_normaliser(train)          # TRAIN ONLY
        for subset in (train, val, test):
            apply_normaliser(subset, stats)

    encoders = build_encoders(train, encoder_cfg, data_cfg, input_modalities)
    clock, grid = build_clock(data_cfg, encoder_cfg, input_modalities, length_ms)
    log.info("tick grid:\n%s", grid.summary())

    return {
        "splits": {"train": train, "val": val, "test": test},
        "encoders": encoders,
        "clock": clock,
        "grid": grid,
        "input_modalities": input_modalities,
        "target_key": target_key,
        "normaliser": stats,
    }


def make_loaders(prepared, batch_size=32, mode="snn", target_rate_hz=1111, num_workers=0):
    factory = {
        "snn": lambda w: TickGridDataset(w, prepared["encoders"], prepared["clock"],
                                         prepared["grid"]),
        "cnn": lambda w: CommonRateDataset(w, prepared["clock"], target_rate_hz),
    }[mode]

    loaders = {}
    for split, windows in prepared["splits"].items():
        loaders[split] = DataLoader(
            factory(windows), batch_size=batch_size, shuffle=(split == "train"),
            collate_fn=multirate_collate if mode == "snn" else None,
            num_workers=num_workers, drop_last=(split == "train" and len(windows) > batch_size),
        )
    return loaders



def retime_recordings(recordings, target_rate_hz: int, modalities):
    """Resample input modalities to one common rate. THE ABLATION CONTROL.

    Rewriting ``data.yaml -> native_rate_hz`` alone does nothing: ``make_windows``
    reads ``rec.rates_hz`` off the cached recording, so the arrays keep their real
    rates while the clock expects a different arrival count. The control arm has
    to actually resample the data, which is the whole point -- upsampling the slow
    streams is the cost a synchronous architecture pays, and it cannot be
    simulated by relabelling.
    """
    from fractions import Fraction

    from scipy.signal import resample_poly

    from .data.decimate import DecimatedRecording

    out = []
    for rec in recordings:
        arrays = dict(rec.arrays)
        rates = dict(rec.rates_hz)
        for modality in modalities:
            if modality not in arrays:
                continue
            source = int(rates[modality])
            if source == target_rate_hz:
                continue
            ratio = Fraction(int(target_rate_hz), source).limit_denominator(4000)
            arrays[modality] = resample_poly(
                arrays[modality], up=ratio.numerator, down=ratio.denominator, axis=0
            ).astype("float32")
            rates[modality] = int(target_rate_hz)
        out.append(DecimatedRecording(
            subject=rec.subject, acquisition=rec.acquisition,
            arrays=arrays, rates_hz=rates, duration_s=rec.duration_s))
    return out


def prepare_retimed(data_cfg, encoder_cfg, *, cache_dir, target_rate_hz, **kwargs):
    """``prepare`` with every input modality forced onto one rate."""
    scope = data_cfg["scope"]
    recordings = load_recordings(cache_dir, scope["subjects"], scope["acquisitions"])
    inputs = tuple(m for m, spec in data_cfg["modalities"].items()
                   if spec.get("role") == "input")
    recordings = retime_recordings(recordings, target_rate_hz, inputs)

    local = json.loads(json.dumps(data_cfg))
    for modality in inputs:
        local["modalities"][modality]["native_rate_hz"] = int(target_rate_hz)
    return _prepare_from(recordings, local, encoder_cfg, **kwargs)


def arrival_masks(grid) -> dict:
    return {m: torch.from_numpy(arr.astype(bool)) for m, arr in grid.arrivals.items()}
