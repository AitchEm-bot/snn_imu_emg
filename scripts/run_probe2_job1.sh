#!/usr/bin/env bash
# JOB 1 only -- relaunch after the syntax break in scripts/04 killed the first
# attempt. Job 2 (the calibrated learning curve) survived, since it runs through
# scripts/09, which was not patched.
#
# IS THERE AN ACCURACY-MATCHED CNN AT ALL? Under calibration the SNN scores
# 0.5544 and the smallest CNN in the existing sweep (x0.15, 15,239 params)
# scores 0.6425 -- a gap of 0.0881 against a fairness gate of 0.02. No matched
# pair means no energy ratio may be quoted, so C2 rests entirely on whether a
# CNN weak enough exists. CNN accuracy is flat from x0.15 to x2, so the match,
# if there is one, is well below x0.15. If nothing here matches, C2 is dead on
# this dataset and no amount of university compute revives it.
set -u

ROOT="C:/Users/MIS/Desktop/Coding/Research_Projects/snn_imu_emg"
PY="C:/Users/MIS/Desktop/Coding/Research_Projects/.venv311/Scripts/python.exe"
OUT="$ROOT/results/probe"
LOGS="$ROOT/results/logs/probe"
mkdir -p "$OUT" "$LOGS"

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

"$PY" "$ROOT/scripts/04_train_cnn.py" \
  --out "$OUT/cnn_small" \
  --max-windows 4000 --max-val-windows 500 --epochs 12 \
  --width-sweep 0.04 0.06 0.08 0.10 0.12 \
  > "$LOGS/cnn_small_train.log" 2>&1
rc=$?
echo "train rc=$rc"
[ $rc -ne 0 ] && exit $rc

"$PY" "$ROOT/scripts/09_protocol_comparison.py" \
  --cnn-models "$OUT/cnn_small/models" \
  --snn-checkpoint "$OUT/lc_snn_4000/models/snn.pt" \
  --max-windows 4000 \
  --out "$OUT/protocol_comparison_small.json" \
  > "$LOGS/cnn_small_compare.log" 2>&1
echo "compare rc=$?"
echo "JOB 1 COMPLETE"
