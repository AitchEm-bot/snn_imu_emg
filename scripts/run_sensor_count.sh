#!/usr/bin/env bash
# EXPERIMENT 13 -- HOW FEW IMUs ARE ENOUGH?
#
# The modality ablation (EXPERIMENTS.md #10) found the IMU carries the signal
# and EMG adds ~0.02 R2. But DB8's IMU is SIXTEEN Delsys units on the forearm,
# which is not "simple sensors". The consumer-relevant number is how many you
# actually need. CNN only -- it is fast, and it is the architecture #10 was
# measured on. IMU-only input, same clock, budgets and seed as #10.
#
# Sensor subsets are PRE-DECLARED (every 2nd / 4th / 8th / 16th by index), not
# chosen on any result. k=16 is the existing imu_only arm.
. "$(dirname "$0")/_env.sh"

OUT="$ROOT/results/probe"
LOGS="$ROOT/results/logs/probe"
mkdir -p "$OUT" "$LOGS"
WIDTHS="0.06 0.12 0.25 0.5"

: > "$OUT/_queues_sensor.txt"
for K in 8 4 2 1; do
  echo "export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; \"$PY\" \"$ROOT/scripts/04_train_cnn.py\" \
--data-config \"$ROOT/configs/data_imu_k$K.yaml\" --out \"$OUT/imu_k${K}_cnn\" \
--max-windows 4000 --max-val-windows 500 --epochs 12 --width-sweep $WIDTHS \
> \"$LOGS/imu_k${K}_cnn.log\" 2>&1" >> "$OUT/_queues_sensor.txt"
done
JOBS=4 run_queue "$OUT/_queues_sensor.txt" "train"

: > "$OUT/_queues_sensor2.txt"
for K in 8 4 2 1; do
  echo "export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; \"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" \
--data-config \"$ROOT/configs/data_imu_k$K.yaml\" --cnn-models \"$OUT/imu_k${K}_cnn/models\" \
--snn-checkpoint \"$OUT/__none__/snn.pt\" --max-windows 4000 \
--out \"$OUT/sensor_count_k$K.json\" > \"$LOGS/imu_k${K}_compare.log\" 2>&1" >> "$OUT/_queues_sensor2.txt"
done
JOBS=4 run_queue "$OUT/_queues_sensor2.txt" "score"
echo "SENSOR-COUNT ABLATION COMPLETE"
