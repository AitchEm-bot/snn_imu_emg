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
from .data.decimate import DecimatedRecording
from .data.dataset import MultiRateDb8Dataset, multirate_collate
from .data.windows import (
    apply_normaliser,
    fit_normaliser, fit_normaliser_per_subject,
    apply_normaliser_per_subject,
    make_windows,
    split_by_acquisition,
    split_by_repetition,
    subsample,
)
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


def select_channels(recordings, data_cfg):
    """Keep only the columns each modality's ``channels`` list names.

    For the sensor-count ablation: DB8's IMU is 16 sensors x 3 axes per modality,
    so "use sensors 0, 4, 8, 12" is columns [0,1,2, 12,13,14, 24,25,26, 36,37,38]
    of acc, gyro and mag alike. Absent or null means every column, which is what
    every existing result used. Returns NEW recordings; the cache is untouched.
    """
    modalities = data_cfg.get("modalities", {})
    wanted = {m: spec["channels"] for m, spec in modalities.items()
              if spec.get("channels") is not None}
    if not wanted:
        return recordings
    out = []
    for rec in recordings:
        arrays = dict(rec.arrays)
        for m, cols in wanted.items():
            if m not in arrays:
                continue
            cols = [int(c) for c in cols]
            n = arrays[m].shape[1]
            bad = [c for c in cols if c < 0 or c >= n]
            if bad:
                raise ValueError(f"modality {m!r}: channels {bad} out of range for "
                                 f"{n} columns")
            arrays[m] = np.ascontiguousarray(arrays[m][:, cols])
        out.append(DecimatedRecording(subject=rec.subject, acquisition=rec.acquisition,
                                      arrays=arrays, rates_hz=rec.rates_hz,
                                      duration_s=rec.duration_s))
    return out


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
    """Everything up to the DataLoaders, shared by every downstream script.

    If the clock's ``base_rate_hz`` is BELOW some input's native rate, that input
    is resampled down to the base first. A modality cannot emit faster than the
    tick it lives on, so the alternative is a step < 1 and several arrivals
    collapsing into one tick -- silently. Every existing result used base 1111,
    above every sensor, so this path changes nothing already published; it is
    what lets the base rate be swept (74 / 148 / 1111) while slower modalities
    keep their own gating.
    """
    scope = data_cfg["scope"]
    recordings = load_recordings(cache_dir, scope["subjects"], scope["acquisitions"])
    base = encoder_cfg.get("clock", {}).get("base_rate_hz")
    inputs = tuple(m for m, spec in data_cfg["modalities"].items()
                   if spec.get("role") == "input")
    if base is not None:
        too_fast = tuple(m for m in inputs
                         if int(data_cfg["modalities"][m]["native_rate_hz"]) > int(base))
        if too_fast:
            log.info("base rate %d Hz is below %s -- resampling those down to it; "
                     "slower modalities keep their own arrival gating", int(base), too_fast)
            recordings = retime_recordings(recordings, int(base), too_fast)
            data_cfg = json.loads(json.dumps(data_cfg))
            for m in too_fast:
                data_cfg["modalities"][m]["native_rate_hz"] = int(base)
    return _prepare_from(recordings, data_cfg, encoder_cfg, **kwargs)


def resolve_split_protocol(data_cfg) -> dict:
    """Read the train/val/test protocol out of ``data.yaml``. No defaults.

    This function exists because the split used to be hardcoded here while
    ``data.yaml`` described a different one, and nothing reconciled them: the
    config asked for acquisition 3 to be held out, the code held out repetitions
    9 and 10, and because acquisition 3 contains no repetition above 2, every one
    of its windows landed in TRAINING. The reported score was a within-session
    number wearing the label of a cross-session one.

    So there are deliberately no fallbacks below. A missing key raises rather than
    quietly reinstating some default, because a silent default is exactly how the
    two descriptions drifted apart in the first place.
    """
    scope = data_cfg.get("scope", {})
    splits_cfg = data_cfg.get("splits", {})

    if "test_acquisition" not in scope:
        raise KeyError(
            "configs/data.yaml -> scope.test_acquisition is required: it names the "
            "acquisition(s) held out as the test set."
        )
    if "val_repetitions" not in splits_cfg:
        raise KeyError(
            "configs/data.yaml -> splits.val_repetitions is required: it names the "
            "repetitions held out of training for validation."
        )

    test_acquisition = scope["test_acquisition"]
    if isinstance(test_acquisition, (int, np.integer)):
        test_acquisition = [test_acquisition]

    protocol = {
        "test_acquisitions": tuple(int(a) for a in test_acquisition),
        "val_repetitions": tuple(int(r) for r in splits_cfg["val_repetitions"]),
        # OPTIONAL. Repetitions of the test acquisition reserved for re-fitting the
        # normaliser at test time, and excluded from the test set. Absent or empty
        # means the strict protocol: the model sees the held-out session through
        # A1+A2's statistics and must absorb the sensor shift unaided.
        "calibration_repetitions": tuple(
            int(r) for r in (splits_cfg.get("calibration_repetitions") or ())),
    }

    available = {int(a) for a in scope.get("acquisitions", [])}
    missing = set(protocol["test_acquisitions"]) - available if available else set()
    if missing:
        raise ValueError(
            f"scope.test_acquisition names {sorted(missing)}, which scope.acquisitions "
            f"{sorted(available)} does not load. The test set would be empty."
        )
    return protocol


def _prepare_from(recordings, data_cfg, encoder_cfg, *, length_ms=200, stride_ms=20,
                  max_windows=None, max_val_windows=None, max_test_windows=None,
                  normalise=True):
    recordings = select_channels(recordings, data_cfg)
    windows, input_modalities, target_key = build_windows(
        recordings, data_cfg, length_ms=length_ms, stride_ms=stride_ms)

    protocol = resolve_split_protocol(data_cfg)

    # Session first, then repetition. Test comes off by acquisition so that the
    # train/test boundary is a different recording -- no window can straddle it.
    # Val is then carved out of the remaining sessions by repetition.
    train, test = split_by_acquisition(windows, protocol["test_acquisitions"])
    train, val = split_by_repetition(train, protocol["val_repetitions"])

    # Calibration comes out of the TEST session, and out of the test set. A real
    # device is calibrated when it is put on; the honest way to model that is to
    # spend some of the held-out session on it and score on what is left. Taking
    # the statistics from the whole of A3 and then scoring on the whole of A3
    # would be leakage.
    calibration = []
    if protocol["calibration_repetitions"]:
        test, calibration = split_by_repetition(
            test, protocol["calibration_repetitions"])
        if not calibration:
            raise ValueError(
                f"splits.calibration_repetitions={list(protocol['calibration_repetitions'])} "
                f"matches no window of acquisition(s) "
                f"{list(protocol['test_acquisitions'])}. Available repetitions "
                f"there: {sorted({w.repetition for w in test})}.")

    if not train or not val or not test:
        raise ValueError(
            f"empty split (train {len(train)}, val {len(val)}, test {len(test)}) under "
            f"test_acquisition={list(protocol['test_acquisitions'])}, "
            f"val_repetitions={list(protocol['val_repetitions'])}. Check that the "
            "recordings actually contain those acquisitions and repetition numbers."
        )

    # Budgets are per split. Applied to the pooled list before splitting -- as it
    # used to be -- the test set's size is decided by how large the held-out
    # session happens to be relative to the corpus, not by anything intentional.
    sizes_full = {k: len(v) for k, v in (("train", train), ("val", val),
                                        ("test", test), ("calibration", calibration))}
    train = subsample(train, max_windows)
    val = subsample(val, max_val_windows)
    test = subsample(test, max_test_windows)

    log.info("split: test = acquisition(s) %s, val = repetition(s) %s of the rest",
             list(protocol["test_acquisitions"]), list(protocol["val_repetitions"]))
    log.info("       train %d/%d, val %d/%d, test %d/%d (kept/available)",
             len(train), sizes_full["train"], len(val), sizes_full["val"],
             len(test), sizes_full["test"])

    stats = None
    calibration_stats = None
    norm_cfg = data_cfg.get("normalisation", {})
    per_subject = bool(norm_cfg.get("per_subject", False))
    # Under the calibrated protocol the INPUTS are re-centred on the calibration
    # slice -- a device can do that from sensor data alone. Re-centring the
    # TARGETS too means using glove labels from the test session, which a
    # prosthesis does not have; but the glove is also re-donned between sessions,
    # so some of that label offset is artefact. Both readings are defensible,
    # which is exactly why the choice is a flag that is recorded, not a default
    # that is assumed. True reproduces every calibrated number reported so far.
    calibrate_targets = bool(norm_cfg.get("calibrate_targets", True))

    def _targets_only(st):
        return {k: v for k, v in st.items() if k.startswith("__")}
    if normalise and per_subject:
        # Cross-subject training. One normaliser per person, so nobody's EMG is
        # expressed in somebody else's units. Identical to the pooled path when
        # only one subject is loaded.
        stats = fit_normaliser_per_subject(train)
        for subset in (train, val):
            apply_normaliser_per_subject(subset, stats)
        if calibration:
            calibration_stats = fit_normaliser_per_subject(calibration)
            apply_normaliser_per_subject(calibration, calibration_stats,
                                         normalise_target=calibrate_targets)
            apply_normaliser_per_subject(test, calibration_stats,
                                         normalise_target=calibrate_targets)
            if not calibrate_targets:
                tgt = {s_: _targets_only(v) for s_, v in stats.items()}
                apply_normaliser_per_subject(calibration, tgt)
                apply_normaliser_per_subject(test, tgt)
        else:
            apply_normaliser_per_subject(test, stats)
    elif normalise:
        stats = fit_normaliser(train)          # TRAIN ONLY
        for subset in (train, val):
            apply_normaliser(subset, stats)
        if calibration:
            # The test session is centred on ITS OWN calibration slice, never on
            # the test windows themselves. Train and val keep the training
            # statistics -- only the deployment side is recalibrated, which is
            # what putting the band on actually does.
            calibration_stats = fit_normaliser(calibration)
            apply_normaliser(calibration, calibration_stats,
                             normalise_target=calibrate_targets)
            apply_normaliser(test, calibration_stats,
                             normalise_target=calibrate_targets)
            if not calibrate_targets:
                # Inputs on the session's own statistics; targets stay in the
                # space the model was trained to predict.
                apply_normaliser(calibration, _targets_only(stats))
                apply_normaliser(test, _targets_only(stats))
        else:
            apply_normaliser(test, stats)

    encoders = build_encoders(train, encoder_cfg, data_cfg, input_modalities)
    clock, grid = build_clock(data_cfg, encoder_cfg, input_modalities, length_ms)
    log.info("tick grid:\n%s", grid.summary())

    return {
        "splits": {"train": train, "val": val, "test": test,
                   "calibration": calibration},
        "encoders": encoders,
        "clock": clock,
        "grid": grid,
        "input_modalities": input_modalities,
        "target_key": target_key,
        "normaliser": stats,
        # Travels with the data so every results file can record which protocol
        # produced it. Numbers from different protocols are not comparable and
        # must never be silently tabulated together.
        "normaliser_calibration": calibration_stats,
        "split_protocol": {
            "kind": ("held-out acquisition, recalibrated on a held-out slice of it"
                     if calibration else
                     "held-out acquisition (cross-session), no recalibration"),
            "test_acquisitions": list(protocol["test_acquisitions"]),
            "val_repetitions": list(protocol["val_repetitions"]),
            "calibration_repetitions": list(protocol["calibration_repetitions"]),
            "calibrate_targets": calibrate_targets if calibration else None,
            "channels": {m: list(spec["channels"]) for m, spec in
                         data_cfg.get("modalities", {}).items()
                         if spec.get("channels") is not None} or None,
            "n_windows_available": sizes_full,
            "n_windows_used": {k: len(v) for k, v in
                               (("train", train), ("val", val), ("test", test),
                                ("calibration", calibration))},
            "budgets": {"train": max_windows, "val": max_val_windows,
                        "test": max_test_windows},
            "subjects": sorted({w.subject for w in train}),
            "normalisation": ("per-subject" if per_subject else "pooled"),
        },
    }


def make_loaders(prepared, batch_size=32, mode="snn", target_rate_hz=1111, num_workers=0):
    factory = {
        "snn": lambda w: TickGridDataset(w, prepared["encoders"], prepared["clock"],
                                         prepared["grid"]),
        "cnn": lambda w: CommonRateDataset(w, prepared["clock"], target_rate_hz),
    }[mode]

    loaders = {}
    for split, windows in prepared["splits"].items():
        # "calibration" is empty under the strict protocol, and an empty DataLoader
        # is a trap downstream: run_epoch would concatenate nothing and hand
        # regression_report a zero-row array.
        if not windows:
            continue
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
