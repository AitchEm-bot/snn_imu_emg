#!/usr/bin/env bash
# THE UNIVERSITY RUN -- the VALIDATION.md campaign. One command, resumable.
#
#     ./scripts/run_uni.sh                  # everything (~45 h on 16 cores)
#     ./scripts/run_uni.sh --stage data     # one stage
#     ./scripts/run_uni.sh --dry-run        # print the plan, run nothing
#
# Stages map to VALIDATION.md section 3; the pre-registered rules live in its
# section 2 and are wired in here: median-vs-mean is a REPORTING rule (scripts/10),
# the f4@1111 SNN config is configs/encoders_f4.yaml, seeds are 3 per model,
# budgets 8,000/500/whole-test, calibration rep 1 scored on rep 2, and both
# scoring variants (calibrated-both and calibrated-inputs-only) are produced per
# run so the glove-less headline never has to be recomputed.
#
# WHAT THIS DELIBERATELY DOES NOT RUN, with the measurements that retired it:
# 36k/72k window budgets (16x data moved calibrated accuracy <=0.08, optimum
# 8,000 -- RESULTS.md A.4) and n_fields 8 (f4 matches it at 2/3 energy -- A.15).
#
# RESUMABLE: every trainer checkpoints per epoch; finished stages skip on their
# output files. Re-run the same command after any interruption.
. "$(dirname "$0")/_env.sh"

SUBJECTS="${SIE_SUBJECTS:-1 2 3 4 5 6 7 8 9 10 11 12}"
C1_SUBJECTS="${SIE_C1_SUBJECTS:-1 2 11 12}"     # V5: two able-bodied, two amputees
SEEDS="${SIE_SEEDS:-20260801 20260802 20260803}"
WINDOWS="${SIE_WINDOWS:-8000}"
VAL_WINDOWS=500
EPOCHS="${SIE_EPOCHS:-60}"
CNN_EPOCHS="${SIE_CNN_EPOCHS:-12}"
# Widths include the 0.10-0.15 gap A.14 exposed (no CNN sat at the SNN's
# accuracy) plus the ceiling references.
CNN_WIDTHS="${SIE_CNN_WIDTHS:-0.06 0.1 0.125 0.15 0.25 0.5}"
ENC="$ROOT/configs/encoders_f4.yaml"            # A.15: f4@1111, never n_fields 8

OUT="$ROOT/results/uni"
LOGS="$ROOT/results/logs/uni"
QUEUES="$OUT/_queues"
mkdir -p "$OUT" "$LOGS" "$QUEUES"

STAGE="all"; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

want () { [ "$STAGE" = "all" ] || [ "$STAGE" = "$1" ]; }
maybe () { if [ "$DRY" = "1" ]; then echo "DRY: $*"; else eval "$@"; fi; }

echo "=============================================================="
echo " snn_imu_emg -- validation campaign (VALIDATION.md)"
echo "=============================================================="
if want data; then preflight 1; else preflight 0; fi
echo "subjects   $SUBJECTS   (C1 controls on: $C1_SUBJECTS)"
echo "seeds      $SEEDS"
echo "windows    $WINDOWS train / $VAL_WINDOWS val / whole held-out session test"
echo "encoder    $(basename "$ENC")   widths: $CNN_WIDTHS"
echo "stage      $STAGE"
echo "=============================================================="

# ---------------------------------------------------------------- 1. DATA
if want data; then
  echo; echo "### STAGE 1: download + decimate (V1-V6 all need it)"
  maybe "\"$PY\" \"$ROOT/scripts/00_download_db8.py\" --subjects $SUBJECTS \
        2>&1 | tee \"$LOGS/download.log\""
  maybe "\"$PY\" \"$ROOT/scripts/01_decimate_cache.py\" --subjects $SUBJECTS \
        2>&1 | tee \"$LOGS/decimate.log\""
fi

# ------------------------------------------------- 2. PER-SUBJECT BASELINES
# V1 (protocol levels), V2 (matched-pair energy), V3 (ceiling). 3 seeds per
# model per subject; every verdict in VALIDATION.md section 2 rests on these.
if want baseline; then
  echo; echo "### STAGE 2: baselines -- SNN f4@1111 + CNN, 3 seeds each, per subject"
  : > "$QUEUES/baseline.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      d="$OUT/s$S"
      [ -f "$d/snn_s$SD/snn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/03_train_snn.py\" \
--subjects $S --seed $SD --encoder-config \"$ENC\" --out \"$d/snn_s$SD\" \
--max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs $EPOCHS --device cpu \
> \"$LOGS/s${S}_snn_$SD.log\" 2>&1" >> "$QUEUES/baseline.txt"
      [ -f "$d/cnn_s$SD/cnn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/04_train_cnn.py\" \
--subjects $S --seed $SD --encoder-config \"$ENC\" --out \"$d/cnn_s$SD\" \
--max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs $CNN_EPOCHS \
--width-sweep $CNN_WIDTHS > \"$LOGS/s${S}_cnn_$SD.log\" 2>&1" >> "$QUEUES/baseline.txt"
    done
  done
  maybe "run_queue \"$QUEUES/baseline.txt\" baseline"

  echo; echo "### STAGE 2b: score both calibration variants, per subject x seed"
  : > "$QUEUES/protocol.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      d="$OUT/s$S"
      # calibrated-both (continuity) and calibrated-inputs-only (the headline,
      # VALIDATION.md section 2 rule 2). scripts/09 emits strict alongside each.
      [ -f "$OUT/protocol_s$S.seed$SD.both.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \
\"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --subjects $S --encoder-config \"$ENC\" \
--cnn-models \"$d/cnn_s$SD/models\" --snn-checkpoint \"$d/snn_s$SD/models/snn.pt\" \
--max-windows $WINDOWS --out \"$OUT/protocol_s$S.seed$SD.both.json\" \
> \"$LOGS/s${S}_proto_${SD}_both.log\" 2>&1" >> "$QUEUES/protocol.txt"
      [ -f "$OUT/protocol_s$S.seed$SD.io.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \
\"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --subjects $S --encoder-config \"$ENC\" \
--no-calibrate-targets --cnn-models \"$d/cnn_s$SD/models\" --snn-checkpoint \"$d/snn_s$SD/models/snn.pt\" \
--max-windows $WINDOWS --out \"$OUT/protocol_s$S.seed$SD.io.json\" \
> \"$LOGS/s${S}_proto_${SD}_io.log\" 2>&1" >> "$QUEUES/protocol.txt"
    done
  done
  maybe "run_queue \"$QUEUES/protocol.txt\" protocol"
fi

# ----------------------------------------------------- 3. MODALITY / SENSORS
# V4. CNN only (fast, and the architecture the n=1 finding was measured on).
# EMG-only, IMU-only, and the 8-IMU subset; one seed (the finding is a 0.2-R2
# effect, not a 0.02 one), amputees reported separately by scripts/10.
if want modality; then
  echo; echo "### STAGE 3: modality + sensor-count per subject (V4)"
  : > "$QUEUES/modality.txt"
  for S in $SUBJECTS; do
    for pair in "emg_only:data_emg_only.yaml" "imu_only:data_imu_only.yaml" "imu_k8:data_imu_k8.yaml"; do
      arm="${pair%%:*}"; cfg="${pair##*:}"
      d="$OUT/s$S/$arm"
      [ -f "$d/cnn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/04_train_cnn.py\" \
--data-config \"$ROOT/configs/$cfg\" --subjects $S --seed 20260801 --encoder-config \"$ENC\" \
--out \"$d\" --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs $CNN_EPOCHS \
--width-sweep 0.06 0.25 0.5 > \"$LOGS/s${S}_${arm}.log\" 2>&1" >> "$QUEUES/modality.txt"
    done
  done
  maybe "run_queue \"$QUEUES/modality.txt\" modality"
fi

# --------------------------------------------- 4. C1 CONTROLS, CROSS-SESSION
# V5. The original 3-arm rate ablation was run within-session and found 74 Hz
# matching 1111; the sweep (A.15) found 74 Hz costing ~0.08 CROSS-session. The
# controls have never been run under the honest protocol; section 5 of
# RESULTS.md stays unquotable until they are.
if want c1; then
  echo; echo "### STAGE 4: C1 controls cross-session (V5) -- subjects $C1_SUBJECTS"
  : > "$QUEUES/c1.txt"
  for S in $C1_SUBJECTS; do
    for ARM in downsample_common phase_accumulator resample_common; do
      for SD in $SEEDS; do
        o="$OUT/c1/s${S}_${ARM}_$SD"
        [ -f "$o.json" ] || echo "\"$PY\" \"$ROOT/scripts/07_ablation_rates.py\" \
--arms $ARM --subjects $S --seed $SD --encoder-config \"$ENC\" --n-fields 4 \
--max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --calibration-repetitions 1 \
--epochs $EPOCHS --device cpu --save-model --out \"$o.json\" \
> \"$LOGS/c1_s${S}_${ARM}_$SD.log\" 2>&1" >> "$QUEUES/c1.txt"
      done
    done
  done
  maybe "run_queue \"$QUEUES/c1.txt\" c1"
fi

# ------------------------------------------- 5. CROSS-SUBJECT PRETRAINING
# V6: the accuracy bet. REQUIRES normalisation.per_subject: true (RUNBOOK.md).
if want pretrain; then
  echo; echo "### STAGE 5: leave-one-subject-out pretraining (V6)"
  : > "$QUEUES/pretrain.txt"
  for HELD in $SUBJECTS; do
    rest="$(echo $SUBJECTS | tr ' ' '\n' | grep -vx "$HELD" | tr '\n' ' ')"
    d="$OUT/pretrain_hold$HELD"
    [ -f "$d/snn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/03_train_snn.py\" \
--subjects $rest --seed 20260801 --encoder-config \"$ENC\" --out \"$d\" \
--max-windows $((WINDOWS * 4)) --max-val-windows $VAL_WINDOWS --epochs $EPOCHS \
--device cpu > \"$LOGS/pretrain_hold$HELD.log\" 2>&1" >> "$QUEUES/pretrain.txt"
  done
  echo "  NOTE: set normalisation.per_subject: true in configs/data.yaml first."
  maybe "run_queue \"$QUEUES/pretrain.txt\" pretrain"
fi

# ------------------------------------------------------------- 6. COLLECT
if want collect; then
  echo; echo "### STAGE 6: aggregate (refuses mismatched protocols; amputees broken out)"
  maybe "\"$PY\" \"$ROOT/scripts/10_aggregate_subjects.py\" --results \"$OUT\" \
        --out \"$OUT/summary.json\" 2>&1 | tee \"$LOGS/aggregate.log\""
fi

echo; echo "=============================================================="
echo " DONE. Results in $OUT, logs in $LOGS, table in $OUT/summary.json"
echo " Priority if time ran out was the stage order (VALIDATION.md section 3)."
echo "=============================================================="
