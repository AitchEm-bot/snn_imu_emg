"""scripts/10 must turn a run_uni.sh results tree into the factor table, under
the pre-registered rules, without ever having seen real data.

The tree here is synthetic and tiny, but its FILE NAMES and JSON SHAPES are the
ones run_uni.sh writes and scripts/06, 07 and 09 emit. If a stage renames an
output, this is where it shows up -- before the university slot, not after.

Rules exercised: median metric; seeds averaged within subject first; inputs-only
headline; gate 0.02 with the bracket rule; amputees apart; mismatches withheld
with exit status 1; stages that have not run reported as such.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "10_aggregate_subjects.py"

SPLIT = {"test_acquisitions": [3], "val_repetitions": [9, 10]}


def _entry(label, snn, cnn, calib=(1,), calibrate_targets=True, strict_off=-0.4):
    off = 0.0 if label == "calibrated" else strict_off
    sp = {**SPLIT,
          "calibration_repetitions": list(calib) if label == "calibrated" else [],
          "calibrate_targets": calibrate_targets if label == "calibrated" else None}
    return {"split_protocol": sp,
            "cnn": {w: {"mean_active": v + off - 0.05, "median_per_dof": v + off}
                    for w, v in cnn.items()},
            "snn": ({"mean_active": snn + off - 0.05, "median_per_dof": snn + off}
                    if snn is not None else None)}


def proto_payload(snn, cnn, **kw):
    return {"protocols": {"strict": _entry("strict", snn, cnn, **kw),
                          "calibrated": _entry("calibrated", snn, cnn, **kw)},
            "calibrate_targets": kw.get("calibrate_targets", True)}


def _w(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def build_tree(root: Path):
    # --- stage 2 / 2b: two subjects (1 able-bodied, 11 amputee), two seeds ------
    per_seed = {  # subject -> seed -> (snn, {width: cnn})
        1: {1: (0.64, {"0.06": 0.64, "0.25": 0.74, "0.5": 0.78}),
            2: (0.66, {"0.06": 0.66, "0.25": 0.76, "0.5": 0.78})},
        11: {1: (0.50, {"0.06": 0.40, "0.25": 0.60, "0.5": 0.62}),
             2: (0.50, {"0.06": 0.40, "0.25": 0.60, "0.5": 0.62})},
    }
    for s, seeds in per_seed.items():
        for sd, (snn, cnn) in seeds.items():
            _w(root / f"protocol_s{s}.seed{sd}.io.json",
               proto_payload(snn, cnn, calibrate_targets=False))
            _w(root / f"protocol_s{s}.seed{sd}.both.json",
               proto_payload(snn + 0.05, {w: v + 0.05 for w, v in cnn.items()}))
            _w(root / f"s{s}" / f"snn_s{sd}" / "snn_training.json",
               {"best_val_r2": 0.85, "test": {"mean_r2_active_dofs": 0.1}})
            _w(root / f"s{s}" / f"cnn_s{sd}" / "cnn_training.json",
               {w: {"best_val_r2": 0.80 + 0.01 * i} for i, w in enumerate(cnn)}
               | {"__split_protocol__": SPLIT})
            # --- stage 3: energy (scripts/06 shape) -------------------------------
            _w(root / f"energy_s{s}.seed{sd}.json",
               {"snn": {"energy_pj_per_prediction_45nm": 1_000_000.0,
                        "total_synops_per_prediction": 1_000_000.0,
                        "counted_whole_test_set": True},
                "comparisons": [{"cnn_width": "0.06", "cnn_energy_pj_45nm": 1_800_000.0},
                                {"cnn_width": "0.25", "cnn_energy_pj_45nm": 8_000_000.0},
                                {"cnn_width": "0.5", "cnn_energy_pj_45nm": 20_000_000.0}]})
    # --- stage 4b: sensor arms, subject 1 only, CNN only ------------------------
    _w(root / "s1" / "imu_only" / "protocol.io.json",
       proto_payload(None, {"0.06": 0.63, "0.25": 0.73}, calibrate_targets=False))
    _w(root / "s1" / "emg_only" / "protocol.io.json",
       proto_payload(None, {"0.06": 0.45}, calibrate_targets=False))
    # --- stage 5 / 5b: C1 arms (scripts/07 + 09 shapes), subject 1, seed 1 -----
    per_dof_multi = [0.9, 0.8, 0.7, 0.6, 0.5]          # median 0.7
    per_dof_down = [0.8, 0.7, 0.6, 0.5, 0.4]           # median 0.6
    _w(root / "c1" / "s1_phase_accumulator_1.json",
       {"phase_accumulator": {"test_mean_r2": 0.66, "test_r2_per_dof": per_dof_multi,
                              "total_synops_per_prediction": 1_000_000.0,
                              "neuron_updates_per_prediction": 100_000.0,
                              "base_rate_hz": 1111}})
    _w(root / "c1" / "s1_downsample_common_1.json",
       {"downsample_common": {"test_mean_r2": 0.56, "test_r2_per_dof": per_dof_down,
                              "total_synops_per_prediction": 400_000.0,
                              "neuron_updates_per_prediction": 10_000.0,
                              "base_rate_hz": 74}})
    _w(root / "c1" / "s1_phase_accumulator_1.io.json",
       proto_payload(0.65, {}, calibrate_targets=False))
    _w(root / "c1" / "s1_downsample_common_1.io.json",
       proto_payload(0.57, {}, calibrate_targets=False))
    # --- stage 6b: LOSO scored on the held-out subject -------------------------
    _w(root / "pretrain_hold1" / "protocol.io.json",
       proto_payload(0.55, {}, calibrate_targets=False))


def run(root: Path):
    out = root / "summary.json"
    proc = subprocess.run([sys.executable, str(SCRIPT), "--results", str(root),
                           "--out", str(out)], capture_output=True, text=True)
    summary = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return proc, summary


@pytest.fixture()
def tree(tmp_path):
    build_tree(tmp_path)
    return tmp_path


def test_factor_table_is_produced_under_the_rules(tree):
    proc, s = run(tree)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert s["research_question"].startswith("Which design factors govern")
    assert s["metric"] == "median_per_dof" and s["headline_variant"] == "io"
    # V7 (EMG-only) has its own subtree and is absent from this tree on purpose
    assert s["not_run"] == ["architecture_emg", "capacity"]
    f = s["factors"]

    # FACTOR 1 -- seeds averaged within subject, groups never pooled
    io = f["protocol"]["variants"]["io"]
    assert io["mismatches"] == []
    snn = io["rows"]["snn"]
    assert snn["calibrated"]["able-bodied"]["mean"] == pytest.approx(0.65)
    assert snn["calibrated"]["able-bodied"]["n"] == 1
    assert snn["calibrated"]["amputee"]["mean"] == pytest.approx(0.50)
    assert snn["strict"]["able-bodied"]["mean"] == pytest.approx(0.25)
    assert snn["within_session_val"]["able-bodied"]["mean"] == pytest.approx(0.85)
    assert "cnn_x0.06" in io["rows"]

    # FACTOR 2 -- matched pair inside the gate for S1, bracket for S11
    a = f["architecture"]
    assert a["gate"] == 0.02
    s1 = a["subjects"]["1"]
    assert s1["verdict"]["matched"] is True
    assert s1["verdict"]["width"] == "0.06"
    assert s1["verdict"]["ratio"] == pytest.approx(1.8)
    assert s1["ceiling_gap"] == pytest.approx(0.13)
    s11 = a["subjects"]["11"]
    assert s11["verdict"]["matched"] is False
    assert s11["verdict"]["bracket"]["below"]["width"] == "0.06"
    assert s11["verdict"]["bracket"]["above"]["width"] == "0.25"
    assert a["groups"]["able-bodied"]["n_matched"] == 1
    assert a["groups"]["amputee"]["n_bracketed"] == 1
    assert a["groups"]["amputee"]["ratio_median"] is None      # no ratio without a match
    assert "11" not in a["groups"]["able-bodied"]["subjects"]

    # FACTOR 3 -- arm minus the seed-averaged full-sensor CNN at the same width
    sens = f["sensors"]["variants"]["io"]
    assert sens["imu_only"]["0.06"]["delta"]["able-bodied"]["mean"] == pytest.approx(-0.02)
    assert sens["imu_only"]["0.25"]["delta"]["able-bodied"]["mean"] == pytest.approx(-0.02)
    assert sens["emg_only"]["0.06"]["delta"]["able-bodied"]["mean"] == pytest.approx(-0.20)
    assert "amputee" not in sens["emg_only"]["0.06"]["delta"]  # S11 arm never ran

    # FACTOR 4 -- io headline, both alongside, energy from the 45 nm constants
    enc = f["encoding"]
    assert enc["reference_arm"] == "phase_accumulator"
    down = enc["arms"]["downsample_common"]
    assert down["io"]["able-bodied"]["mean"] == pytest.approx(0.57)
    assert down["both"]["able-bodied"]["mean"] == pytest.approx(0.6)         # median of per-DOF
    assert down["delta_vs_multirate_io"]["able-bodied"]["mean"] == pytest.approx(-0.08)
    assert down["delta_vs_multirate_both"]["able-bodied"]["mean"] == pytest.approx(-0.1)
    e_multi = 1_000_000 * 0.9 + 100_000 * 0.9
    e_down = 400_000 * 0.9 + 10_000 * 0.9
    assert down["delta_vs_multirate_energy_pj"]["able-bodied"]["mean"] == pytest.approx(e_down - e_multi)

    # FACTOR 5 -- LOSO zero-shot minus the subject's own seed-averaged SNN
    td = f["training_data"]["variants"]["io"]
    assert td["delta"]["able-bodied"]["mean"] == pytest.approx(0.55 - 0.65)
    assert td["per_subject"]["1"]["own"] == pytest.approx(0.65)

    # the printed table names every factor
    for needle in ("FACTOR 1", "FACTOR 2", "FACTOR 3", "FACTOR 4", "FACTOR 5",
                   "MATCHED at x0.06", "BRACKET", "never hardware-measured"):
        assert needle in proc.stdout, needle


def test_mismatched_protocols_are_withheld_with_exit_1(tree):
    # Subject 1, seed 2 scored with a different calibration slice: not averageable.
    _w(tree / "protocol_s1.seed2.io.json",
       proto_payload(0.66, {"0.06": 0.66}, calib=(2,), calibrate_targets=False))
    proc, s = run(tree)
    assert proc.returncode == 1
    assert s["mismatches"]
    assert s["factors"]["protocol"]["variants"]["io"]["mismatches"]
    assert "withheld" in proc.stdout


def test_unrun_stages_are_reported_not_invented(tmp_path):
    _w(tmp_path / "protocol_s1.seed1.io.json",
       proto_payload(0.6, {"0.06": 0.6}, calibrate_targets=False))
    proc, s = run(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert set(s["not_run"]) == {"architecture", "sensors", "encoding",
                                 "training_data", "architecture_emg", "capacity"}
    assert proc.stdout.count("not run") == 6


def test_empty_results_dir_fails_loudly(tmp_path):
    proc, s = run(tmp_path)
    assert proc.returncode == 1 and s is None


def build_emg_subtree(root: Path):
    """V7's emg_only/ subtree: the baseline+energy layout again, EMG-only.

    S1's EMG-only SNN is made BETTER than its full-sensor SNN and matched to a
    more expensive CNN, so H1 (ratio grows on sparse input) and H3 (per-subject
    accuracy delta) both have a definite expected value.
    """
    e = root / "emg_only"
    per_seed = {   # S1 SNN 0.70 (vs 0.65 full); matches CNN x0.25 -> 8.0x
        1: {1: (0.70, {"0.06": 0.50, "0.25": 0.70}),
            2: (0.70, {"0.06": 0.50, "0.25": 0.70})},
    }
    for s, seeds in per_seed.items():
        for sd, (snn, cnn) in seeds.items():
            _w(e / f"protocol_s{s}.seed{sd}.io.json",
               proto_payload(snn, cnn, calibrate_targets=False))
            _w(e / f"protocol_s{s}.seed{sd}.both.json", proto_payload(snn, cnn))
            _w(e / f"energy_s{s}.seed{sd}.json",
               {"snn": {"energy_pj_per_prediction_45nm": 500_000.0,
                        "total_synops_per_prediction": 500_000.0,
                        "counted_whole_test_set": True},
                "comparisons": [{"cnn_width": "0.06", "cnn_energy_pj_45nm": 1_800_000.0},
                                {"cnn_width": "0.25", "cnn_energy_pj_45nm": 4_000_000.0}]})


def test_v7_emg_only_reuses_the_matched_pair_rule_and_tests_h1(tree):
    """The EMG-only subtree must produce a matched pair under the same gate,
    compare its ratio against the full-sensor one (H1), and report the SNN's
    own accuracy change (H3) -- without leaking into V1-V6."""
    build_emg_subtree(tree)
    proc, s = run(tree)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "architecture_emg" not in s["not_run"]
    f = s["factors"]["architecture_emg"]

    # same machinery: matched at x0.25, ratio 4.0M/0.5M = 8.0x
    v = f["subjects"]["1"]["verdict"]
    assert v["matched"] is True and v["width"] == "0.25"
    assert v["ratio"] == pytest.approx(8.0)

    # H1: EMG-only ratio (8.0x) exceeds the full-sensor ratio (1.8x)
    cmp_ = f["h1_ratio_comparison"]["able-bodied"]
    assert cmp_["emg_only_ratio_median"] == pytest.approx(8.0)
    assert cmp_["full_sensor_ratio_median"] == pytest.approx(1.8)
    assert "H1 SUPPORTED" in proc.stdout

    # H3: EMG-only SNN 0.70 minus the full-sensor SNN 0.65
    assert f["snn_emg_vs_full"]["delta"]["able-bodied"]["mean"] == pytest.approx(0.05)

    # and V1-V6 are untouched by the new subtree
    assert s["factors"]["architecture"]["subjects"]["1"]["verdict"]["ratio"] == pytest.approx(1.8)
    assert s["factors"]["protocol"]["variants"]["io"]["subjects"] == [1, 11]


def test_v7_absent_is_reported_not_invented(tree):
    proc, s = run(tree)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "architecture_emg" in s["not_run"]
    assert "FACTOR 6" in proc.stdout



def build_capacity_subtree(root: Path):
    """V8's capacity/ subtree: one arm per swept SNN width plus the CNN at x1.0,
    each laid out like baseline+energy so the same loaders apply."""
    for w, snn in (("0.06", 0.55), ("0.5", 0.63)):
        a = root / "capacity" / f"snn_w{w}"
        for sd in (1, 2):
            _w(a / f"protocol_s1.seed{sd}.io.json",
               proto_payload(snn, {}, calibrate_targets=False))
            _w(a / f"energy_s1.seed{sd}.json",
               {"snn": {"energy_pj_per_prediction_45nm": 300_000.0 if w == "0.06" else 700_000.0,
                        "total_synops_per_prediction": 1.0, "counted_whole_test_set": True},
                "comparisons": []})
    a = root / "capacity" / "cnn_w1.0"
    for sd in (1, 2):
        _w(a / f"protocol_s1.seed{sd}.io.json",
           proto_payload(None, {"1": 0.82}, calibrate_targets=False))
        _w(a / f"energy_s1.seed{sd}.json",
           {"snn": {"energy_pj_per_prediction_45nm": 1_000_000.0,
                    "total_synops_per_prediction": 1.0, "counted_whole_test_set": True},
            "comparisons": [{"cnn_width": "1", "cnn_energy_pj_45nm": 70_000_000.0}]})


def test_v8_capacity_builds_both_frontiers(tree):
    """Seven points per architecture: the swept arms plus the campaign's own
    x1.0 SNN and x0.06-x0.5 CNNs, reused rather than re-run."""
    build_capacity_subtree(tree)
    proc, s = run(tree)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "capacity" not in s["not_run"]
    f = s["factors"]["capacity"]

    snn, cnn = f["snn_frontier"], f["cnn_frontier"]
    # swept arms plus x1.0 carried over from stage 2
    assert set(snn) == {"0.06", "0.5", "1.0"}
    assert snn["1.0"]["source"].startswith("stage 2")
    assert snn["0.06"]["accuracy"]["able-bodied"]["mean"] == pytest.approx(0.55)
    assert snn["0.06"]["energy_pj"]["able-bodied"]["mean"] == pytest.approx(300_000.0)
    # the CNN gains x1.0 on top of the campaign's widths
    assert "1.0" in cnn and set(cnn) >= {"0.06", "0.25", "0.5", "1.0"}
    assert cnn["1.0"]["accuracy"]["able-bodied"]["mean"] == pytest.approx(0.82)
    assert cnn["0.06"]["source"].startswith("stage 2")
    assert "FACTOR 7" in proc.stdout and "frontier" in proc.stdout


def test_v8_absent_is_not_faked_from_the_campaign_alone(tree):
    """Without the capacity stage there is still ONE SNN point and six CNN
    widths in the tree -- that is V2 restated, not a frontier, and must report
    as not run."""
    proc, s = run(tree)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "capacity" in s["not_run"]


def test_non_finite_values_are_dropped_counted_and_fail_the_run(tree):
    """statistics.median silently mis-sorts a list containing NaN -- a poisoned
    subject would corrupt the OTHER subjects' aggregate with no NaN visible in
    the output. Non-finite values must be dropped, counted, surfaced in
    summary.json, and turn the exit status non-zero (subject 5, 2026-09)."""
    poisoned = proto_payload(float("nan"), {"0.06": 0.64}, calibrate_targets=False)
    _w(tree / "protocol_s1.seed1.io.json", poisoned)   # overwrite seed 1's snn
    proc, s = run(tree)
    assert proc.returncode == 1
    assert s["non_finite_dropped"] > 0
    assert "non-finite" in proc.stdout
    # the clean seed still carries subject 1: its snn calibrated mean is seed 2's
    snn = s["factors"]["protocol"]["variants"]["io"]["rows"]["snn"]
    assert snn["calibrated"]["able-bodied"]["mean"] == pytest.approx(0.66)
