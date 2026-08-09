#!/usr/bin/env bash
# Full-budget C1 ablation: 3 arms x 3 seeds, 4,000 windows, 60 epochs (patience 10).
#
# ONE SINGLE-THREADED PROCESS PER RUN, NINE IN PARALLEL. The SNN forward pass is a
# 222-tick Python loop over ~9 small layers, so it is bound by per-op dispatch, not
# by arithmetic: measured on this machine it runs at 56 windows/s on ONE cpu thread,
# 50 on sixteen, and 34 on the RTX 4060 (CUDA loses because ~2,000 sequential tiny
# kernels per forward are launch-bound). Throughput is therefore flat in thread
# count and linear in process count, which is why nine seeds cost the same wall
# clock as three.
#
# Budget matches the headline runs (--max-windows 4000) so the ablation is
# comparable to the SNN in RESULTS.md and shares its encoder calibration.
set -u

ROOT="C:/Users/MIS/Desktop/Coding/Research_Projects/snn_imu_emg"
PY="C:/Users/MIS/Desktop/Coding/Research_Projects/.venv311/Scripts/python.exe"
OUT="$ROOT/results/ablation"
LOGS="$ROOT/results/logs/ablation"
mkdir -p "$OUT" "$LOGS"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 20260801 is snn.yaml's seed -- the phase_accumulator run under it is the closest
# reproduction of the headline recipe and doubles as a harness consistency check.
SEEDS="20260801 20260802 20260803"
ARMS="resample_common phase_accumulator downsample_common"   # slowest launched first

delay=0
for arm in $ARMS; do
  for seed in $SEEDS; do
    (
      sleep "$delay"
      "$PY" "$ROOT/scripts/07_ablation_rates.py" \
        --arms "$arm" --max-windows 4000 --epochs 60 --seed "$seed" --device cpu \
        --out "$OUT/${arm}_seed${seed}.json" \
        > "$LOGS/${arm}_seed${seed}.log" 2>&1
      echo "done ${arm} seed ${seed} rc=$?"
    ) &
    delay=$((delay + 20))
  done
done

wait
echo "ALL 9 ABLATION RUNS COMPLETE"
ls -la "$OUT"
