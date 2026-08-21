#!/usr/bin/env bash
# The two questions left open after the first probe.
#
# JOB 1 -- IS THERE AN ACCURACY-MATCHED CNN AT ALL?
#   Under calibration the SNN scores 0.5544 and the SMALLEST CNN in the existing
#   sweep (x0.15, 15,239 params) scores 0.6425. The gap is 0.0881 against a
#   fairness gate of 0.02, so C2 currently has no matched pair and cannot be
#   quoted. cnn_baseline.yaml -> capacity_matching prescribes the remedy: sweep
#   width_multiplier until matched operating points exist on both sides. CNN
#   accuracy is flat from x0.15 to x2 (0.64-0.69 across an 80x parameter range),
#   so the match, if it exists, is well below x0.15. This looks for the cliff.
#
#   If nothing down here matches, C2 is dead on this dataset and no amount of
#   university compute revives it. That is a real possible outcome of this run.
#
# JOB 2 -- DOES TRAINING DATA HELP ONCE THE INPUTS ARE CENTRED?
#   The learning curve was run under the STRICT protocol, which we now know has
#   the model extrapolating off-distribution -- its test scores swing -0.15 to
#   +0.17 with no relation to training size. That curve cannot answer whether
#   window count matters, because it was measuring misalignment rather than
#   learning. Re-scores the five existing checkpoints under calibration. No
#   retraining: training normalises with A1+A2 either way, so the weights stand.
#
# Writes to results/probe/ only.
set -u

ROOT="C:/Users/MIS/Desktop/Coding/Research_Projects/snn_imu_emg"
PY="C:/Users/MIS/Desktop/Coding/Research_Projects/.venv311/Scripts/python.exe"
OUT="$ROOT/results/probe"
LOGS="$ROOT/results/logs/probe"
mkdir -p "$OUT" "$LOGS"

# ---------------------------------------------------------------- JOB 1
# Train first (protocol-independent: training uses A1+A2 statistics either way),
# then score under both protocols with scripts/09.
(
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  "$PY" "$ROOT/scripts/04_train_cnn.py" \
    --out "$OUT/cnn_small" \
    --max-windows 4000 --max-val-windows 500 --epochs 12 \
    --width-sweep 0.04 0.06 0.08 0.10 0.12 \
    > "$LOGS/cnn_small_train.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    "$PY" "$ROOT/scripts/09_protocol_comparison.py" \
      --cnn-models "$OUT/cnn_small/models" \
      --snn-checkpoint "$OUT/lc_snn_4000/models/snn.pt" \
      --max-windows 4000 \
      --out "$OUT/protocol_comparison_small.json" \
      > "$LOGS/cnn_small_compare.log" 2>&1
    rc=$?
  fi
  echo "done job1 cnn_small rc=$rc"
) &

# ---------------------------------------------------------------- JOB 2
# One process per budget. --cnn-models points at a path with no checkpoints, so
# only the SNN is scored; --max-windows must match what each model trained at,
# because it sets the train subsample and therefore the encoder calibration.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for W in 1000 2000 4000 8000 16000; do
  (
    "$PY" "$ROOT/scripts/09_protocol_comparison.py" \
      --cnn-models "$OUT/__no_cnn_here__" \
      --snn-checkpoint "$OUT/lc_snn_$W/models/snn.pt" \
      --max-windows "$W" \
      --out "$OUT/lc_calibrated_$W.json" \
      > "$LOGS/lc_calibrated_$W.log" 2>&1
    echo "done job2 lc_calibrated_$W rc=$?"
  ) &
  sleep 5
done

wait
echo "BOTH PROBE-2 JOBS COMPLETE"
