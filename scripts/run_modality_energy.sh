#!/usr/bin/env bash
# Energy for the three modality arms, at calibrated accuracy.
#
# Staging note: scripts/06 reads accuracy from snn_training.json and
# cnn_training.json, and those files hold the STRICT score, because that is what
# scripts/03 and 04 evaluate at training time. The fairness gate has to compare
# the numbers we intend to quote, so each arm is staged into its own directory
# with the CALIBRATED scores substituted in from the protocol comparison. The
# WEIGHTS are untouched -- only the recorded accuracy is swapped.
set -u

ROOT="C:/Users/MIS/Desktop/Coding/Research_Projects/snn_imu_emg"
PY="C:/Users/MIS/Desktop/Coding/Research_Projects/.venv311/Scripts/python.exe"
OUT="$ROOT/results/probe"
LOGS="$ROOT/results/logs/probe"
mkdir -p "$LOGS"

"$PY" - <<'STAGE'
import json, shutil, pathlib
P = pathlib.Path("results/probe")

ARMS = {
    "emg_only": (P/"modality_emg_only.json", P/"emg_only_snn",  P/"emg_only_cnn"),
    "imu_only": (P/"modality_imu_only.json", P/"imu_only_snn",  P/"imu_only_cnn"),
}
for arm, (cmp_json, snn_dir, cnn_dir) in ARMS.items():
    cal = json.load(open(cmp_json))["protocols"]["calibrated"]
    stage = P / f"energy_{arm}"
    (stage / "models").mkdir(parents=True, exist_ok=True)

    snn = json.load(open(snn_dir / "snn_training.json"))
    snn["test"]["mean_r2_active_dofs"] = cal["snn"]["mean_active"]
    snn["split_protocol"] = cal["split_protocol"]
    snn["__note__"] = "accuracy replaced with the calibrated score; weights unchanged"
    json.dump(snn, open(stage / "snn_training.json", "w"), indent=2)

    cnn = json.load(open(cnn_dir / "cnn_training.json"))
    for k in list(cnn):
        if k.startswith("__"):
            continue
        if k in cal["cnn"]:
            cnn[k].setdefault("test", {})["mean_r2_active_dofs"] = cal["cnn"][k]["mean_active"]
        else:
            cnn.pop(k)
    cnn["__split_protocol__"] = cal["split_protocol"]
    json.dump(cnn, open(stage / "cnn_training.json", "w"), indent=2)

    shutil.copy(snn_dir / "models" / "snn.pt", stage / "models" / "snn.pt")
    for pt in (cnn_dir / "models").glob("cnn_x*.pt"):
        shutil.copy(pt, stage / "models" / pt.name)
    print("staged", arm, sorted(p.name for p in (stage / "models").iterdir()))
STAGE

for pair in "emg_only:data_emg_only.yaml" "imu_only:data_imu_only.yaml"; do
  arm="${pair%%:*}"; cfg="${pair##*:}"
  (
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    "$PY" "$ROOT/scripts/06_energy_latency_report.py" \
      --data-config "$ROOT/configs/$cfg" \
      --results "$OUT/energy_$arm" \
      --max-windows 4000 --max-val-windows 500 \
      --calibration-repetitions 1 \
      --timing-batches 8 --timing-warmup 2 \
      > "$LOGS/energy_$arm.log" 2>&1
    echo "done energy $arm rc=$?"
  ) &
  sleep 5
done

wait
echo "MODALITY ENERGY COMPLETE"
