#!/usr/bin/env bash
# EXPERIMENT 14 -- THE SWEEP THE SNN NEVER GOT. Reduced grid, laptop, overnight.
#
# The CNN was swept across 13 widths; the SNN was run at one size, one encoder
# configuration, one clock, for the whole project (RESULTS.md A.8). Until that is
# fixed the honest sentence is "an untuned SNN lost to a tuned CNN", which is not
# a publishable negative. Tuning it EQUALLY is what makes the result honest in
# either direction; tuning until it wins and stopping would not be.
#
# Grid, declared before any of it ran:
#   n_fields   {2, 3, 4, 8}      IMU receptive fields -- sets ~87% of encoder SynOps
#   base_rate  {74, 148, 1111}   tick grid; inputs faster than it are resampled
#                                down, slower ones keep their own gating
#   seeds      {20260801..03}    3, as the C1 ablation had
#   theta_percentile held at 90 (the threshold sweep goes to the university run)
# = 36 runs. Budgets identical to everything in RESULTS.md A: 4,000 train / 500
# val / held-out acquisition test, calibration rep 1, scored on rep 2.
#
# Each run: train (resumable), test R2 under calibrated-both, SynOps over the
# calibrated test set, save the model. Then scripts/09 scores every model under
# strict and calibrated-INPUTS-ONLY -- the glove-less protocol -- so the table
# can be read on the median, which A.11 says is the honest summary.
#
# ~10 h on 14 workers; the 74 Hz arms are ~10x cheaper than the 1111 Hz ones.
. "$(dirname "$0")/_env.sh"

OUT="$ROOT/results/probe/snn_sweep"
LOGS="$ROOT/results/logs/probe/snn_sweep"
mkdir -p "$OUT" "$LOGS"

N_FIELDS="${SIE_N_FIELDS:-2 3 4 8}"
BASE_RATES="${SIE_BASE_RATES:-1111 148 74}"     # slowest launched first
SEEDS="${SIE_SEEDS:-20260801 20260802 20260803}"
EPOCHS="${SIE_EPOCHS:-60}"

: > "$OUT/_queue_train.txt"
for R in $BASE_RATES; do
  for F in $N_FIELDS; do
    for S in $SEEDS; do
      tag="f${F}_r${R}_s${S}"
      [ -f "$OUT/$tag.json" ] && continue
      echo "\"$PY\" \"$ROOT/scripts/07_ablation_rates.py\" --arms phase_accumulator \
--n-fields $F --base-rate $R --max-windows 4000 --max-val-windows 500 \
--calibration-repetitions 1 --epochs $EPOCHS --seed $S --device cpu --save-model \
--out \"$OUT/$tag.json\" > \"$LOGS/$tag.log\" 2>&1" >> "$OUT/_queue_train.txt"
    done
  done
done
run_queue "$OUT/_queue_train.txt" "sweep-train"

: > "$OUT/_queue_score.txt"
for R in $BASE_RATES; do
  for F in $N_FIELDS; do
    for S in $SEEDS; do
      tag="f${F}_r${R}_s${S}"
      [ -f "$OUT/$tag.inputsonly.json" ] && continue
      [ -f "$OUT/$tag.phase_accumulator.s$S.pt" ] || { echo "no model for $tag"; continue; }
      echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" \
--encoder-config \"$OUT/$tag.phase_accumulator.s$S.encoders.yaml\" \
--cnn-models \"$OUT/__none__\" --snn-checkpoint \"$OUT/$tag.phase_accumulator.s$S.pt\" \
--max-windows 4000 --no-calibrate-targets --out \"$OUT/$tag.inputsonly.json\" \
> \"$LOGS/$tag.score.log\" 2>&1" >> "$OUT/_queue_score.txt"
    done
  done
done
JOBS=$(( JOBS / 2 > 0 ? JOBS / 2 : 1 )) run_queue "$OUT/_queue_score.txt" "sweep-score"
echo "SNN SWEEP COMPLETE -- aggregate with scripts/12_aggregate_snn_sweep.py"
