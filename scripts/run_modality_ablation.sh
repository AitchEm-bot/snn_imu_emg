#!/usr/bin/env bash
# WHICH SENSORS DOES FINGER-ANGLE PREDICTION ACTUALLY NEED?
#
# Measured on the full model: the IMU holds 1,152 of 1,184 input units (97.3%)
# and 87% of the encoder SynOps, and the encoder is 76% of total energy -- so
# roughly two thirds of everything this network spends goes into accelerometer,
# gyroscope and magnetometer. EMG, which is what muscles emit when fingers move,
# holds 32 units and 12.8%.
#
# That split was never chosen. It falls out of the population encoder giving each
# IMU channel 8 units (n_fields) while the delta encoder gives each EMG channel 2.
# The architecture amplifies the IMU 8x before any learning happens.
#
# Three arms, same clock (1111 Hz, 222 ticks), same budgets, same seed:
#   full      already measured -- SNN 0.5544 calibrated
#   emg_only  IMU deleted. If accuracy holds, ~66% of the energy and 144 of 160
#             sensor channels go away in one change.
#   imu_only  EMG deleted. Bounds what the IMU contributes on its own.
#
# Either outcome is a result. Accuracy holding means a drastically simpler and
# cheaper device; accuracy collapsing means the IMU is load-bearing and has
# earned its budget.
#
# Energy for imu_only is an UPPER BOUND: it pays for a 1111 Hz tick grid none of
# its sensors needs. The clock is held fixed so that ACCURACY stays comparable,
# which is the primary question here.
#
# Writes to results/probe/ only.
set -u

ROOT="C:/Users/MIS/Desktop/Coding/Research_Projects/snn_imu_emg"
PY="C:/Users/MIS/Desktop/Coding/Research_Projects/.venv311/Scripts/python.exe"
OUT="$ROOT/results/probe"
LOGS="$ROOT/results/logs/probe"
mkdir -p "$OUT" "$LOGS"

WIDTHS="0.06 0.12 0.25 0.5 1"

run_arm () {
  arm="$1"; cfg="$2"
  (
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    "$PY" "$ROOT/scripts/03_train_snn.py" \
      --data-config "$ROOT/configs/$cfg" \
      --out "$OUT/${arm}_snn" \
      --max-windows 4000 --max-val-windows 500 \
      --epochs 60 --seed 20260801 --device cpu \
      > "$LOGS/${arm}_snn.log" 2>&1
    echo "done ${arm}_snn rc=$?"
  ) &

  (
    export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
    "$PY" "$ROOT/scripts/04_train_cnn.py" \
      --data-config "$ROOT/configs/$cfg" \
      --out "$OUT/${arm}_cnn" \
      --max-windows 4000 --max-val-windows 500 --epochs 12 \
      --width-sweep $WIDTHS \
      > "$LOGS/${arm}_cnn.log" 2>&1
    echo "done ${arm}_cnn rc=$?"
  ) &
}

run_arm emg_only data_emg_only.yaml
sleep 5
run_arm imu_only data_imu_only.yaml

wait
echo "--- training done, scoring both protocols ---"

# Score each arm under strict AND calibrated, reusing the weights just trained.
for pair in "emg_only:data_emg_only.yaml" "imu_only:data_imu_only.yaml"; do
  arm="${pair%%:*}"; cfg="${pair##*:}"
  (
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
    "$PY" "$ROOT/scripts/09_protocol_comparison.py" \
      --data-config "$ROOT/configs/$cfg" \
      --cnn-models "$OUT/${arm}_cnn/models" \
      --snn-checkpoint "$OUT/${arm}_snn/models/snn.pt" \
      --max-windows 4000 \
      --out "$OUT/modality_${arm}.json" \
      > "$LOGS/modality_${arm}_compare.log" 2>&1
    echo "done compare ${arm} rc=$?"
  ) &
done

wait
echo "MODALITY ABLATION COMPLETE"
