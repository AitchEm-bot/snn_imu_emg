#!/usr/bin/env bash
# Two questions the project has never answered, run together.
#
# A) LEARNING CURVE. Nobody has shown accuracy plateaus at the 4,000-window
#    budget every reported run used, so the budget is undefended and every
#    full-scale plan silently assumes an answer to it. Five budgets, identical
#    in every other respect: same seed, same 500-window val, same whole-A3 test,
#    same 60-epoch ceiling with patience 10 so each budget trains to its own
#    convergence rather than a fixed epoch count.
#
# B) CROSS-SESSION PROBE. The CNN width sweep re-run under the fixed split, at
#    the exact recipe the committed numbers used (--epochs 12 --max-windows
#    4000). The only thing that differs is the split, so the delta against
#    RESULTS.md section 2 estimates what holding out a whole session costs.
#    NOT a controlled A/B -- the old protocol was deleted, so the baseline is a
#    recorded number rather than a re-measured one.
#
# Writes to results/probe/ only. Nothing committed is touched.
set -u

ROOT="C:/Users/MIS/Desktop/Coding/Research_Projects/snn_imu_emg"
PY="C:/Users/MIS/Desktop/Coding/Research_Projects/.venv311/Scripts/python.exe"
OUT="$ROOT/results/probe"
LOGS="$ROOT/results/logs/probe"
mkdir -p "$OUT" "$LOGS"

# SNN runs are a 222-tick Python loop -- kernel-launch bound, throughput flat in
# thread count. One thread each, parallelism across processes.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for W in 1000 2000 4000 8000 16000; do
  (
    "$PY" "$ROOT/scripts/03_train_snn.py" \
      --out "$OUT/lc_snn_$W" \
      --max-windows "$W" --max-val-windows 500 \
      --epochs 60 --seed 20260801 --device cpu \
      > "$LOGS/lc_snn_$W.log" 2>&1
    echo "done lc_snn_$W rc=$?"
  ) &
  sleep 5
done

# The CNN is BLAS-bound, so it does take threads. Four, leaving headroom.
(
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" "$ROOT/scripts/04_train_cnn.py" \
    --out "$OUT/cnn_xsession" \
    --max-windows 4000 --max-val-windows 500 --epochs 12 \
    --width-sweep 0.15 0.18 0.20 0.25 0.35 0.5 1 2 \
    > "$LOGS/cnn_xsession.log" 2>&1
  echo "done cnn_xsession rc=$?"
) &

wait
echo "ALL PROBE RUNS COMPLETE"
