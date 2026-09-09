"""Multi-rate windowing and target alignment.

The hard part: one 200 ms window contains a DIFFERENT number of samples per
modality (emg 222, acc/gyro 30, mag 15, glove 20). Windows are therefore defined
in SECONDS and each modality is sliced by its own rate. Anything that assumes a
shared sample index across modalities is a bug.

Causality: the target is the glove vector at the window's RIGHT edge. No
lookahead -- otherwise the reported latency is fiction.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .decimate import DecimatedRecording

log = logging.getLogger(__name__)


@dataclass
class MultiRateWindow:
    """One training example. Per-modality arrays with differing lengths."""
    inputs: dict[str, np.ndarray]   # modality -> [n_samples_m, n_channels_m]
    target: np.ndarray              # [18] glove at right edge
    label: int                      # restimulus, for stratification only
    subject: int                    # which person this came from
    acquisition: int                # which recording session this came from
    repetition: int
    t_start_s: float
    t_end_s: float


def expected_samples(length_s: float, rate_hz: int) -> int:
    return int(round(length_s * rate_hz))


def make_windows(
    rec: DecimatedRecording,
    *,
    length_ms: int = 200,
    stride_ms: int = 20,
    target_key: str = "glove",
    input_keys: tuple[str, ...] = ("emg", "acc", "gyro", "mag"),
    drop_incomplete: bool = True,
) -> list[MultiRateWindow]:
    """Slide a window in seconds; slice each modality at its own rate.

    Per modality m: ``i0 = floor(t_start * rate_m)``,
    ``i1 = i0 + round(length_s * rate_m)``. Every window is asserted to yield the
    expected per-modality sample count -- an off-by-one here shifts one stream
    relative to another and looks exactly like a modelling failure, which is the
    most expensive kind of bug to chase.
    """
    length_s = length_ms / 1000.0
    stride_s = stride_ms / 1000.0

    present = [k for k in input_keys if k in rec.arrays]
    missing = [k for k in input_keys if k not in rec.arrays]
    if missing:
        log.warning("recording lacks %s -- windowing without them", missing)
    if target_key not in rec.arrays:
        raise KeyError(f"no target modality {target_key!r} in recording")

    counts = {m: expected_samples(length_s, rec.rates_hz[m]) for m in present}
    for modality, n in counts.items():
        if n < 1:
            raise ValueError(
                f"{modality} at {rec.rates_hz[modality]} Hz yields {n} samples in a "
                f"{length_ms} ms window -- lengthen the window or drop the modality"
            )

    labels = rec.arrays.get("restimulus")
    repetitions = rec.arrays.get("rerepetition")
    target = rec.arrays[target_key]
    target_rate = rec.rates_hz[target_key]

    windows: list[MultiRateWindow] = []
    n_nonfinite_dropped = 0
    n_windows = int(np.floor((rec.duration_s - length_s) / stride_s)) + 1

    for w in range(max(0, n_windows)):
        t_start = w * stride_s
        t_end = t_start + length_s

        inputs: dict[str, np.ndarray] = {}
        complete = True
        for modality in present:
            rate = rec.rates_hz[modality]
            i0 = int(np.floor(t_start * rate))
            i1 = i0 + counts[modality]
            array = rec.arrays[modality]
            if i1 > array.shape[0]:
                complete = False
                break
            chunk = array[i0:i1]
            # Assert, do not trust. A silent length drift desynchronises the
            # streams and is indistinguishable from the model failing to learn.
            if chunk.shape[0] != counts[modality]:
                raise AssertionError(
                    f"{modality}: expected {counts[modality]} samples, got "
                    f"{chunk.shape[0]} at t={t_start:.3f}s"
                )
            inputs[modality] = np.ascontiguousarray(chunk, dtype=np.float32)

        if not complete:
            if drop_incomplete:
                continue
            break

        # Target at the RIGHT edge. Strictly the last sample at or before t_end.
        target_index = min(int(np.floor(t_end * target_rate)), target.shape[0] - 1)
        if target_index < 0:
            continue

        # Pre-registered non-finite data rule (VALIDATION.md section 2): a
        # window touching a non-finite sample -- in any input modality or in
        # the target actually used (the right-edge sample) -- is DROPPED AND
        # COUNTED, identically for every subject and both models. Never
        # imputed: S5's .mat ships with its final glove sample NaN, and one
        # such value otherwise poisons the normaliser, then every weight.
        if (not np.isfinite(target[target_index]).all()
                or any(not np.isfinite(a).all() for a in inputs.values())):
            n_nonfinite_dropped += 1
            continue

        label = 0
        if labels is not None:
            label_index = min(int(np.floor(t_end * rec.rates_hz.get("restimulus", target_rate))),
                              labels.shape[0] - 1)
            label = int(np.asarray(labels).reshape(labels.shape[0], -1)[label_index, 0])
        repetition = 0
        if repetitions is not None:
            rep_index = min(int(np.floor(t_end * rec.rates_hz.get("rerepetition", target_rate))),
                            repetitions.shape[0] - 1)
            repetition = int(np.asarray(repetitions).reshape(repetitions.shape[0], -1)[rep_index, 0])

        windows.append(MultiRateWindow(
            inputs=inputs,
            target=np.ascontiguousarray(target[target_index], dtype=np.float32),
            label=label,
            # Carried per window, not inferred later. Acquisition identity was
            # previously dropped here, which is what let A3 -- the designated
            # held-out session -- fall silently into the training set: the split
            # could only see repetition numbers, and A3 has none above 2.
            # Subject identity, for the same reason acquisition is carried: a
            # normaliser fitted across pooled subjects z-scores one person's EMG
            # by another's amplitude, and nothing downstream can undo that or
            # even detect it. No default -- a window that forgets who it came
            # from must fail loudly.
            subject=int(rec.subject),
            acquisition=int(rec.acquisition),
            repetition=repetition,
            t_start_s=float(t_start),
            t_end_s=float(t_end),
        ))

    if n_nonfinite_dropped:
        log.warning("S%d_A%d: dropped %d window(s) containing non-finite "
                    "samples (pre-registered rule; counted, never imputed)",
                    rec.subject, rec.acquisition, n_nonfinite_dropped)
    log.info("windowed %d examples (%d ms / %d ms stride): %s",
             len(windows), length_ms, stride_ms,
             ", ".join(f"{m}={n}" for m, n in counts.items()))
    return windows


def fit_normaliser(windows: list[MultiRateWindow], method: str = "zscore") -> dict:
    """Per-channel statistics from TRAINING windows only.

    Fitting on all windows before the split leaks the test distribution into
    training. Nothing crashes when it happens, which is why it is worth being
    explicit that this takes the training list and not the full one.
    """
    if not windows:
        raise ValueError("no windows to fit a normaliser on")

    stats: dict[str, dict[str, np.ndarray]] = {}
    for modality in windows[0].inputs:
        stacked = np.concatenate([w.inputs[modality] for w in windows], axis=0)
        if method == "zscore":
            mean = stacked.mean(axis=0)
            std = stacked.std(axis=0)
            # A dead channel has zero variance; dividing by it produces inf that
            # propagates silently through the encoder.
            std = np.where(std < 1e-8, 1.0, std)
            stats[modality] = {"centre": mean, "scale": std}
        elif method == "minmax":
            low, high = stacked.min(axis=0), stacked.max(axis=0)
            span = np.where((high - low) < 1e-8, 1.0, high - low)
            stats[modality] = {"centre": low, "scale": span}
        else:
            raise ValueError(f"unknown normaliser {method!r}")
        _require_finite_stats(modality, stats[modality])

    targets = np.stack([w.target for w in windows])
    stats["__target__"] = {"centre": targets.mean(axis=0),
                           "scale": np.where(targets.std(axis=0) < 1e-8, 1.0,
                                             targets.std(axis=0))}
    _require_finite_stats("glove target", stats["__target__"])
    stats["__method__"] = method
    return stats


def _require_finite_stats(name: str, spec: dict[str, np.ndarray]) -> None:
    """The zero-variance guards above are NaN-TRANSPARENT (``nan < 1e-8`` is
    False), so a NaN sample anywhere in the fit makes the whole channel's
    statistics NaN, which makes EVERY window of that channel NaN when applied
    -- and, one training step later, every weight in the model (subject 5,
    2026-09). Stop here, at the source, with the channel's name."""
    bad = np.where(~(np.isfinite(spec["centre"]) & np.isfinite(spec["scale"])))[0]
    if bad.size:
        raise ValueError(
            f"normaliser statistics for {name!r} are non-finite in channel(s) "
            f"{bad.tolist()}: the windows this was fitted on contain NaN/inf. "
            f"Diagnose the data before training: "
            f"python scripts/12_diagnose_subject.py --subjects <subject>")


def fit_normaliser_per_subject(windows: list[MultiRateWindow],
                               method: str = "zscore") -> dict[int, dict]:
    """One normaliser per subject, keyed by subject id.

    Surface EMG amplitude is a property of the person as much as the movement:
    skin impedance, subcutaneous fat, muscle mass and electrode contact all scale
    it. Pooling subjects into one z-score therefore expresses subject A's
    contraction in units of subject B's anatomy, and the network cannot recover
    what the division destroyed. IMU offsets carry the same problem via limb
    geometry and sensor placement.

    Used for cross-subject training. Single-subject runs are unaffected: one
    subject in, one normaliser out, identical to the pooled path.
    """
    by_subject: dict[int, list[MultiRateWindow]] = {}
    for window in windows:
        by_subject.setdefault(window.subject, []).append(window)
    return {s: fit_normaliser(w, method) for s, w in sorted(by_subject.items())}


def apply_normaliser_per_subject(windows: list[MultiRateWindow],
                                 stats_by_subject: dict[int, dict],
                                 normalise_target: bool = True) -> None:
    """Apply each subject's own statistics. Raises on an unseen subject.

    An unseen subject at test time means the split put a person in test whose
    statistics were never fitted -- which is a legitimate protocol (cross-subject
    generalisation), but it needs its own calibration path rather than silently
    borrowing someone else's numbers.
    """
    missing = {w.subject for w in windows} - set(stats_by_subject)
    if missing:
        raise KeyError(
            f"no normaliser fitted for subject(s) {sorted(missing)}; fitted: "
            f"{sorted(stats_by_subject)}. A held-out SUBJECT needs an explicit "
            f"calibration path -- it must not borrow another subject's statistics.")
    for window in windows:
        apply_normaliser([window], stats_by_subject[window.subject],
                         normalise_target=normalise_target)


def apply_normaliser(windows: list[MultiRateWindow], stats: dict,
                     normalise_target: bool = True) -> None:
    """In-place normalisation."""
    for window in windows:
        for modality, array in window.inputs.items():
            if modality not in stats:
                continue
            spec = stats[modality]
            window.inputs[modality] = (array - spec["centre"]) / spec["scale"]
        if normalise_target and "__target__" in stats:
            spec = stats["__target__"]
            window.target = (window.target - spec["centre"]) / spec["scale"]


def split_by_repetition(windows: list[MultiRateWindow], test_repetitions: tuple[int, ...]):
    """Split on REPETITION, not at random.

    Consecutive windows overlap by 90% at a 20 ms stride over a 200 ms window, so a
    random split puts near-identical examples on both sides and reports memorisation
    as generalisation. Repetition is the natural held-out unit: it is a different
    performance of the same movement, which is what the model has to generalise to.

    Used for the TRAIN/VAL boundary only. It is not sufficient for train/test --
    see ``split_by_acquisition``. Note that a 200 ms window whose right edge lands
    in the first held-out repetition still contains samples from the last kept one,
    so roughly ``length_ms / stride_ms`` windows straddle each boundary. That is
    tolerable between train and val, which only steers early stopping; it is not
    tolerable between train and test, which is why test is split by session.
    """
    test = [w for w in windows if w.repetition in test_repetitions]
    train = [w for w in windows if w.repetition not in test_repetitions]
    return train, test


def split_by_acquisition(windows: list[MultiRateWindow], test_acquisitions: tuple[int, ...]):
    """Hold out whole RECORDING SESSIONS. This is the train/test boundary.

    Repetition-wise holdout keeps the electrodes exactly where they were: same
    placement, same skin contact, same session. Between DB8 acquisitions the
    armband comes off and goes back on, and the accelerometer and magnetometer
    channel means shift by up to ~2 training sigma because gravity and the ambient
    field land on different sensor axes. Generalising across that is the thing a
    wearable actually has to do, and a within-session score does not measure it.

    Splitting on acquisition also makes train/test window overlap structurally
    impossible: the two sides come from different files, so no window can share a
    sample with one on the other side, whatever the stride.
    """
    test_acquisitions = tuple(test_acquisitions)
    test = [w for w in windows if w.acquisition in test_acquisitions]
    train = [w for w in windows if w.acquisition not in test_acquisitions]
    return train, test


def subsample(windows: list[MultiRateWindow], budget: int | None) -> list[MultiRateWindow]:
    """Deterministic uniform subsample to at most ``budget`` windows.

    Applied per split, never to the pooled list before splitting. Subsampling
    first ties the size of every split to the corpus's internal proportions --
    holding out a 4-minute session out of 42 minutes then left the test set at
    ~400 windows regardless of what the budget was meant to buy.

    Uniform rather than random so the repetition and session structure survives,
    and so a rerun with the same budget sees the same windows.

    The index is ``i * n // budget`` rather than a fixed stride. A stride of
    ``n // budget`` truncated to ``budget`` items only spans the whole list when
    the budget happens to divide it: at n=93,180 a budget of 4,000 (step 23)
    covered 98.7%, but 36,000 (step 2) and 72,000 (step 1) both covered only
    77.3% -- silently dropping the tail of the last acquisition, which is not a
    random 23% but systematically the latest repetitions. Integer scaling always
    spans the full range and stays strictly increasing for any budget < n.
    """
    if not budget or len(windows) <= budget:
        return windows
    n = len(windows)
    return [windows[i * n // budget] for i in range(budget)]
