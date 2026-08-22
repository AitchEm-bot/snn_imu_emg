"""The train/test split is the claim. These tests guard it.

Background, because these tests exist for a specific defect rather than in the
abstract. `configs/data.yaml` asked for acquisition 3 -- DB8's designated
held-out session -- to be the test set. `pipeline._prepare_from` instead
hardcoded a split on repetitions (9, 10). Acquisition 3 contains no repetition
above 2, so it matched neither the test nor the val filter and fell wholly into
TRAINING: the held-out session was trained on, and the reported score was a
within-session number carrying a cross-session label.

Nothing crashed. Nothing looked wrong. The two descriptions of the protocol lived
in different files and quietly disagreed for the life of the project. So the
tests below assert the protocol end to end -- that the config is read, that whole
sessions are held out, and specifically that the old failure mode is caught.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie import pipeline                                 # noqa: E402
from sie.data.decimate import DecimatedRecording         # noqa: E402
from sie.data.windows import (                           # noqa: E402
    make_windows, split_by_acquisition, split_by_repetition, subsample,
)

RATES = {"emg": 1111, "acc": 148, "gyro": 148, "mag": 74, "glove": 100,
         "restimulus": 1111, "rerepetition": 1111}
CHANNELS = {"emg": 16, "acc": 48, "gyro": 48, "mag": 48, "glove": 18}

# DB8's actual shape: A1 and A2 hold ten repetitions, A3 holds two. That
# asymmetry is the whole reason a repetition-wise filter cannot express
# "hold out A3" -- there is no repetition 9 or 10 in it to match on.
REPS_PER_ACQUISITION = {1: 10, 2: 10, 3: 2}
SECONDS_PER_REP = 2.0


def _recording(acquisition: int) -> DecimatedRecording:
    n_reps = REPS_PER_ACQUISITION[acquisition]
    duration = n_reps * SECONDS_PER_REP
    arrays = {}
    for name, rate in RATES.items():
        n = int(duration * rate)
        t = np.arange(n) / rate
        # Offset per acquisition so a window can be traced back to its session
        # even after normalisation.
        signal = np.sin(2 * np.pi * 1.5 * t) + acquisition
        arrays[name] = np.tile(signal[:, None],
                               (1, CHANNELS.get(name, 1))).astype(np.float32)

    n_label = int(duration * RATES["rerepetition"])
    rep_index = np.arange(n_label) // int(SECONDS_PER_REP * RATES["rerepetition"])
    arrays["rerepetition"] = (rep_index + 1).reshape(-1, 1).astype(np.float32)
    arrays["restimulus"] = (rep_index % 5).reshape(-1, 1).astype(np.float32)

    return DecimatedRecording(subject=1, acquisition=acquisition, arrays=arrays,
                              rates_hz=RATES, duration_s=duration)


@pytest.fixture
def recordings():
    return [_recording(a) for a in (1, 2, 3)]


@pytest.fixture
def windows(recordings):
    out = []
    for rec in recordings:
        out += make_windows(rec, length_ms=200, stride_ms=100)
    return out


@pytest.fixture
def data_cfg():
    modalities = {m: {"columns": CHANNELS[m], "native_rate_hz": RATES[m], "role": "input",
                      "encoder": "delta" if m == "emg" else "rate"}
                  for m in ("emg", "acc", "gyro", "mag")}
    modalities["glove"] = {"columns": 18, "native_rate_hz": 100, "role": "target",
                           "encoder": None}
    return {
        "scope": {"subjects": [1], "acquisitions": [1, 2, 3], "test_acquisition": 3},
        "modalities": modalities,
        "splits": {"val_repetitions": [9, 10]},
    }


@pytest.fixture
def encoder_cfg():
    return {"delta": {"theta_percentile": 90.0}, "rate": {"n_fields": 4},
            "clock": {"strategy": "phase_accumulator", "base_rate_hz": 1111}}


# --------------------------------------------------------------------------
# The defect itself
# --------------------------------------------------------------------------

def test_repetition_split_alone_cannot_hold_out_acquisition_3(windows):
    """REGRESSION: this is the bug, reproduced deliberately.

    Filtering on repetitions (9, 10) -- the split the code used to hardcode --
    silently sweeps every acquisition-3 window into training, because A3 numbers
    its repetitions 1 and 2. The assertion is that this WOULD happen, so that the
    reason acquisition-aware splitting exists stays legible.
    """
    train, test = split_by_repetition(windows, (9, 10))

    assert not any(w.acquisition == 3 for w in test), (
        "A3 has no repetition 9 or 10, so a repetition filter cannot select it")
    a3_in_train = [w for w in train if w.acquisition == 3]
    assert a3_in_train, "the whole held-out session lands in training -- the defect"


def test_acquisition_split_holds_out_the_whole_session(windows):
    train, test = split_by_acquisition(windows, (3,))

    assert test, "acquisition 3 must produce a non-empty test set"
    assert {w.acquisition for w in test} == {3}
    assert 3 not in {w.acquisition for w in train}
    assert len(train) + len(test) == len(windows), "no window may be lost or duplicated"


def test_windows_carry_their_acquisition(recordings):
    """Acquisition identity must survive windowing, or no split can use it."""
    for rec in recordings:
        for window in make_windows(rec, length_ms=200, stride_ms=200):
            assert window.acquisition == rec.acquisition


# --------------------------------------------------------------------------
# The protocol comes from the config, and only from the config
# --------------------------------------------------------------------------

def test_prepare_reads_the_protocol_from_the_config(recordings, data_cfg, encoder_cfg):
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    splits = prepared["splits"]

    assert {w.acquisition for w in splits["test"]} == {3}
    assert 3 not in {w.acquisition for w in splits["train"]}
    assert 3 not in {w.acquisition for w in splits["val"]}
    # val comes out of the remaining sessions, by repetition
    assert {w.repetition for w in splits["val"]} <= {9, 10}
    assert not ({w.repetition for w in splits["train"]} & {9, 10})


def test_changing_the_config_changes_the_split(recordings, data_cfg, encoder_cfg):
    """A config key that is read must be able to change the outcome.

    `test_acquisition` sat in data.yaml being read by nothing at all. A test that
    only checks the default value would have passed against that dead key too.
    """
    data_cfg["scope"]["test_acquisition"] = 2
    data_cfg["splits"]["val_repetitions"] = [7]
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)

    assert {w.acquisition for w in prepared["splits"]["test"]} == {2}
    assert {w.repetition for w in prepared["splits"]["val"]} == {7}
    assert prepared["split_protocol"]["test_acquisitions"] == [2]


def test_missing_protocol_keys_raise_rather_than_default(data_cfg):
    """No silent fallbacks. A default is how the config and the code drifted apart."""
    without_acq = {**data_cfg, "scope": {k: v for k, v in data_cfg["scope"].items()
                                         if k != "test_acquisition"}}
    with pytest.raises(KeyError, match="test_acquisition"):
        pipeline.resolve_split_protocol(without_acq)

    without_val = {**data_cfg, "splits": {}}
    with pytest.raises(KeyError, match="val_repetitions"):
        pipeline.resolve_split_protocol(without_val)


def test_test_acquisition_that_is_never_loaded_is_an_error(data_cfg):
    """Naming an acquisition that scope.acquisitions omits yields an empty test
    set, which must be a loud failure and not a silently tiny evaluation."""
    data_cfg["scope"]["test_acquisition"] = 9
    with pytest.raises(ValueError, match="test set would be empty"):
        pipeline.resolve_split_protocol(data_cfg)


def test_scalar_and_list_test_acquisition_agree(data_cfg):
    scalar = pipeline.resolve_split_protocol(data_cfg)
    data_cfg["scope"]["test_acquisition"] = [3]
    assert pipeline.resolve_split_protocol(data_cfg) == scalar


# --------------------------------------------------------------------------
# Budgets
# --------------------------------------------------------------------------

def test_budgets_apply_per_split_not_to_the_pool(recordings, data_cfg, encoder_cfg):
    """Subsampling before the split sized the test set by corpus proportion.

    Held out by session, A3 is a small fraction of the corpus, so a global budget
    left the test set at whatever share of it A3 happened to be -- ~400 windows
    from a budget nominally of 4000. Per-split budgets make the training cost and
    the evaluation size independent knobs.
    """
    budgeted = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100,
                                      max_windows=50, max_val_windows=10)
    unbudgeted = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    splits = budgeted["splits"]

    assert len(splits["train"]) <= 50
    assert len(splits["val"]) <= 10
    # Given no budget of its own, test is the whole held-out session -- and is
    # identical to the unbudgeted run. Capping training must not move it, which is
    # exactly what a pooled pre-split budget did.
    assert len(splits["test"]) == budgeted["split_protocol"]["n_windows_available"]["test"]
    assert len(splits["test"]) == len(unbudgeted["splits"]["test"])
    assert len(unbudgeted["splits"]["train"]) > 50, "fixture must exercise the cap"


def test_subsample_spans_the_whole_split_at_every_budget():
    """REGRESSION: a budget must sample the whole recording, not a prefix of it.

    `windows[::step][:budget]` with `step = n // budget` only spans the full list
    when the budget happens to divide it. On the real training split (n=93,180) a
    budget of 4,000 gave step 23 and covered 98.7% -- fine, and the budget every
    reported run used, which is why this went unnoticed. But 36,000 gave step 2
    and 72,000 gave step 1, and BOTH covered only 77.3%: the tail of the list was
    silently discarded. Windows are ordered by acquisition, so what got dropped
    was not a random 23% but the last repetitions of the final session.

    Both of those budgets were on the table for the full-scale run. The property
    is that coverage does not depend on arithmetic luck.
    """
    n = 93_180
    corpus = list(range(n))

    for budget in (1, 2, 1_000, 4_000, 8_000, 16_000, 36_000, 46_590, 72_000, n - 1):
        picked = subsample(corpus, budget)
        bin_width = n / budget          # one pick per equal-sized bin

        assert len(picked) == budget
        assert len(set(picked)) == budget, f"budget {budget} selected a window twice"
        assert picked == sorted(picked), "order must survive -- splits read it"

        # The tail is what the bug ate, so assert on the tail directly: the last
        # pick must sit within one bin of the end. Systematic sampling takes each
        # bin's left edge, so it never selects the final element -- but it must
        # never leave a gap larger than a bin either, which is exactly what
        # truncating a stride did (21,181 windows unreachable at budget 36,000).
        assert (n - 1) - picked[-1] <= bin_width, (
            f"budget {budget} leaves {(n - 1) - picked[-1]} windows past its last "
            f"pick, {((n - 1) - picked[-1]) / bin_width:.1f} bins' worth -- the "
            f"tail of the split is being discarded")

        gaps = [b - a for a, b in zip(picked, picked[1:])]
        if gaps:
            assert max(gaps) <= bin_width + 1, (
                f"budget {budget} samples unevenly (largest gap {max(gaps)} against "
                f"a {bin_width:.1f} bin), so some stretch is under-represented")


def test_subsample_is_deterministic_and_within_budget(windows):
    first = subsample(windows, 25)
    assert len(first) == 25
    assert [id(w) for w in first] == [id(w) for w in subsample(windows, 25)]
    # A budget larger than the input returns the input untouched, not an error.
    assert subsample(windows[:5], 25) == windows[:5]
    assert subsample(windows[:5], None) == windows[:5]


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------

def test_prepared_data_carries_its_protocol(recordings, data_cfg, encoder_cfg):
    """Every results file stamps this. Numbers from two protocols must never be
    tabulated together, and that is only checkable if the data says which it is."""
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    protocol = prepared["split_protocol"]

    assert protocol["test_acquisitions"] == [3]
    assert protocol["val_repetitions"] == [9, 10]
    assert "cross-session" in protocol["kind"]
    for split in ("train", "val", "test"):
        assert protocol["n_windows_used"][split] == len(prepared["splits"][split])


def test_no_test_window_shares_a_session_with_training(recordings, data_cfg, encoder_cfg):
    """The property the whole change exists to establish.

    Because train and test now come from different files, no test window can
    share a sample with a training window whatever the stride -- overlap is
    structurally impossible rather than merely improbable.
    """
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=20)
    train_sessions = {w.acquisition for w in prepared["splits"]["train"]}
    test_sessions = {w.acquisition for w in prepared["splits"]["test"]}
    assert not (train_sessions & test_sessions)


# --------------------------------------------------------------------------
# Test-time recalibration
# --------------------------------------------------------------------------

def test_calibration_is_off_by_default(recordings, data_cfg, encoder_cfg):
    """The strict protocol stays the default. Recalibration changes what the
    reported accuracy means -- on S1 it moves test R2 from ~0.08 to ~0.66 -- so it
    must be switched on deliberately and never drift in as a default."""
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)

    assert prepared["splits"]["calibration"] == []
    assert prepared["normaliser_calibration"] is None
    assert prepared["split_protocol"]["calibration_repetitions"] == []
    assert "no recalibration" in prepared["split_protocol"]["kind"]


def test_calibration_comes_out_of_the_test_session_and_out_of_the_test_set(
        recordings, data_cfg, encoder_cfg):
    """Both halves matter. Calibrating on the test session is the point; scoring
    on the windows you calibrated with is leakage."""
    strict = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    data_cfg["splits"]["calibration_repetitions"] = [1]
    cal = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)

    calibration, test = cal["splits"]["calibration"], cal["splits"]["test"]
    assert calibration, "acquisition 3 repetition 1 must yield calibration windows"

    # Drawn from the held-out session, not from training.
    assert {w.acquisition for w in calibration} == {3}
    assert {w.repetition for w in calibration} == {1}
    # And scored on what is left of it.
    assert {w.acquisition for w in test} == {3}
    assert 1 not in {w.repetition for w in test}
    assert len(calibration) + len(test) == len(strict["splits"]["test"])

    # Training is untouched -- only the deployment side is recalibrated.
    assert len(cal["splits"]["train"]) == len(strict["splits"]["train"])
    assert cal["splits"]["calibration"] is not cal["splits"]["test"]


def test_test_is_centred_on_the_calibration_slice_not_on_training(
        recordings, data_cfg, encoder_cfg):
    """The property the whole protocol exists for. Under the strict protocol the
    held-out session arrives off-centre; recalibrated, it arrives centred -- and
    the statistics used are the calibration slice's, never the test windows' own.
    """
    strict = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    data_cfg["splits"]["calibration_repetitions"] = [1]
    cal = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)

    assert cal["normaliser_calibration"] is not None
    assert cal["normaliser_calibration"] is not cal["normaliser"]

    def centre(prepared, split="test"):
        stacked = np.concatenate([w.inputs["acc"] for w in prepared["splits"][split]])
        return float(np.abs(stacked.mean()))

    # Synthetic acquisitions are offset by construction, so strict leaves the test
    # session visibly off-centre and recalibration pulls it back towards zero.
    assert centre(cal) < centre(strict), (
        "recalibration must reduce the offset the held-out session arrives with")


def test_calibration_repetition_that_does_not_exist_is_an_error(
        recordings, data_cfg, encoder_cfg):
    """A3 holds repetitions 1 and 2. Asking for 7 must fail loudly rather than
    silently falling back to the strict protocol under a calibrated label."""
    data_cfg["splits"]["calibration_repetitions"] = [7]
    with pytest.raises(ValueError, match="calibration_repetitions"):
        pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)


def test_protocol_records_which_variant_produced_the_numbers(
        recordings, data_cfg, encoder_cfg):
    data_cfg["splits"]["calibration_repetitions"] = [1]
    protocol = pipeline._prepare_from(recordings, data_cfg, encoder_cfg,
                                      stride_ms=100)["split_protocol"]

    assert protocol["calibration_repetitions"] == [1]
    assert "recalibrated" in protocol["kind"]
    assert protocol["n_windows_used"]["calibration"] > 0


# --------------------------------------------------------------------------
# Channel selection (sensor-count ablation) and target recalibration
# --------------------------------------------------------------------------

def test_channel_selection_keeps_only_the_named_columns(recordings, data_cfg, encoder_cfg):
    """DB8's IMU is 16 sensors x 3 axes. "Two sensors" is six columns, the same
    six in acc, gyro and mag. The cache must not be touched."""
    data_cfg["modalities"]["acc"]["channels"] = [0, 1, 2, 24, 25, 26]
    data_cfg["modalities"]["gyro"]["channels"] = [0, 1, 2, 24, 25, 26]
    before = recordings[0].arrays["acc"].shape[1]

    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    w = prepared["splits"]["train"][0]

    assert w.inputs["acc"].shape[1] == 6
    assert w.inputs["gyro"].shape[1] == 6
    assert w.inputs["mag"].shape[1] == 48, "mag was not restricted and must stay whole"
    assert recordings[0].arrays["acc"].shape[1] == before, "source recording mutated"
    assert prepared["split_protocol"]["channels"] == {
        "acc": [0, 1, 2, 24, 25, 26], "gyro": [0, 1, 2, 24, 25, 26]}


def test_channel_selection_out_of_range_is_an_error(recordings, data_cfg, encoder_cfg):
    data_cfg["modalities"]["mag"]["channels"] = [0, 99]
    with pytest.raises(ValueError, match="out of range"):
        pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)


def test_no_channel_key_means_every_column(recordings, data_cfg, encoder_cfg):
    """Every existing result used all columns; absence must mean exactly that."""
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    assert prepared["splits"]["train"][0].inputs["acc"].shape[1] == 48
    assert prepared["split_protocol"]["channels"] is None


def test_calibrate_targets_false_keeps_targets_in_training_space(
        recordings, data_cfg, encoder_cfg):
    """Inputs re-centred on the calibration slice; targets left in the space the
    model was trained to predict. The split between the two is the whole point
    of the flag, so assert both halves."""
    data_cfg["splits"]["calibration_repetitions"] = [1]

    both = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    data_cfg["normalisation"] = {"method": "zscore", "calibrate_targets": False}
    inputs_only = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)

    # Inputs: identical under the two settings (both calibrate inputs).
    a = np.concatenate([w.inputs["acc"] for w in both["splits"]["test"]])
    b = np.concatenate([w.inputs["acc"] for w in inputs_only["splits"]["test"]])
    np.testing.assert_allclose(a, b, rtol=1e-6)

    # Targets: differ, and under inputs-only they match what the TRAINING
    # normaliser would produce on the same raw targets.
    t_both = np.stack([w.target for w in both["splits"]["test"]])
    t_inputs_only = np.stack([w.target for w in inputs_only["splits"]["test"]])
    assert not np.allclose(t_both, t_inputs_only), "flag had no effect on targets"

    train_stats = inputs_only["normaliser"]["__target__"]
    raw = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100,
                                 normalise=False)
    t_raw = np.stack([w.target for w in raw["splits"]["test"]])
    expected = (t_raw - train_stats["centre"]) / train_stats["scale"]
    np.testing.assert_allclose(t_inputs_only, expected, rtol=1e-5, atol=1e-6)

    assert both["split_protocol"]["calibrate_targets"] is True
    assert inputs_only["split_protocol"]["calibrate_targets"] is False


def test_calibrate_targets_is_recorded_as_none_under_strict(recordings, data_cfg, encoder_cfg):
    """Under the strict protocol there is no calibration, so the flag is moot
    and must not masquerade as a setting that applied."""
    prepared = pipeline._prepare_from(recordings, data_cfg, encoder_cfg, stride_ms=100)
    assert prepared["split_protocol"]["calibrate_targets"] is None
