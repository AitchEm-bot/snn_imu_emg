#!/usr/bin/env bash
# THE UNIVERSITY RUN. One command, resumable, ~33 h on 16 cores.
#
#     ./scripts/run_uni.sh                  # everything
#     ./scripts/run_uni.sh --stage data     # just download + decimate
#     ./scripts/run_uni.sh --dry-run        # print the plan, run nothing
#
# WHAT THIS DELIBERATELY DOES NOT DO, and why -- all measured on subject 1 and
# written up in RESULTS.md section A:
#
#   * No 36,000 or 72,000 window budgets. A 16x increase in training data moves
#     calibrated cross-session accuracy by <=0.08 R2, and the optimum is 8,000 --
#     which is independently the largest budget whose 200 ms windows do not
#     overlap at 20 ms stride. Bigger budgets buy near-duplicate windows.
#   * No 3-arm rate ablation. C1 is answered and negative: multi-rate sits on its
#     controls' accuracy-energy line to within 0.08 seed SD, and 74 Hz decimation
#     matches it at 2.51x less energy.
#
#   The hours go instead to the two things one subject cannot settle: whether
#   these findings hold across PEOPLE, and whether cross-subject pretraining
#   raises accuracy, which is the binding constraint at R2 ~0.69.
#
# RESUMABILITY. Every training script checkpoints each epoch and resumes from
# disk. Re-running this script after a crash, a reboot or a reclaimed machine
# continues where it stopped. Stages already complete are skipped on their output
# files. Nothing here needs babysitting.
. "$(dirname "$0")/_env.sh"

SUBJECTS="${SIE_SUBJECTS:-1 2 3 4 5 6 7 8 9 10 11 12}"
WINDOWS="${SIE_WINDOWS:-8000}"          # the measured optimum, RESULTS.md A.4
VAL_WINDOWS=500
EPOCHS="${SIE_EPOCHS:-60}"
CNN_WIDTHS="${SIE_CNN_WIDTHS:-0.06 0.12 0.25 0.5 1}"
SEED=20260801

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
echo " snn_imu_emg -- university run"
echo "=============================================================="
if want data; then preflight 1; else preflight 0; fi
echo "subjects   $SUBJECTS"
echo "windows    $WINDOWS train / $VAL_WINDOWS val / whole held-out session test"
echo "stage      $STAGE"
echo "=============================================================="

# ---------------------------------------------------------------- 1. DATA
# ~36 GB of raw .mat over HTTP, evicted after decimation to ~4 GB of cache.
# Resumable: the downloader uses Range requests and skips complete files.
if want data; then
  echo; echo "### STAGE 1: download + decimate"
  maybe "\"$PY\" \"$ROOT/scripts/00_download_db8.py\" --subjects $SUBJECTS \
        2>&1 | tee \"$LOGS/download.log\""
  maybe "\"$PY\" \"$ROOT/scripts/01_decimate_cache.py\" --subjects $SUBJECTS \
        2>&1 | tee \"$LOGS/decimate.log\""
fi

# ------------------------------------------------- 2. PER-SUBJECT BASELINES
# The standard DB8 protocol: one model per person. This is the n=12 evidence
# base that every claim in the paper needs, and it is what turns "we saw this on
# one forearm" into a result. Subjects 11 and 12 are transradial amputees -- if
# the EMG-is-redundant finding inverts for them, that is the paper.
if want baseline; then
  echo; echo "### STAGE 2: per-subject baselines (SNN + CNN, both protocols)"
  : > "$QUEUES/baseline.txt"
  for S in $SUBJECTS; do
    d="$OUT/s$S"
    [ -f "$d/snn/snn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/03_train_snn.py\" \
--subjects $S --out \"$d/snn\" --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS \
--epochs $EPOCHS --seed $SEED --device cpu > \"$LOGS/s${S}_snn.log\" 2>&1" >> "$QUEUES/baseline.txt"
    [ -f "$d/cnn/cnn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/04_train_cnn.py\" \
--subjects $S --out \"$d/cnn\" --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS \
--epochs 12 --width-sweep $CNN_WIDTHS > \"$LOGS/s${S}_cnn.log\" 2>&1" >> "$QUEUES/baseline.txt"
  done
  maybe "run_queue \"$QUEUES/baseline.txt\" baseline"

  echo; echo "### STAGE 2b: score both protocols per subject"
  : > "$QUEUES/protocol.txt"
  for S in $SUBJECTS; do
    d="$OUT/s$S"
    [ -f "$OUT/protocol_s$S.json" ] || echo "\"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" \
--subjects $S --cnn-models \"$d/cnn/models\" --snn-checkpoint \"$d/snn/models/snn.pt\" \
--max-windows $WINDOWS --out \"$OUT/protocol_s$S.json\" \
> \"$LOGS/s${S}_protocol.log\" 2>&1" >> "$QUEUES/protocol.txt"
  done
  maybe "run_queue \"$QUEUES/protocol.txt\" protocol"
fi

# ----------------------------------------------------- 3. MODALITY ABLATION
# Does "the IMU carries the signal, EMG adds ~0.02 R2" hold across people, and
# does it hold for the two amputees? Measured on subject 1 only so far. CNN
# alone here: it is fast, and it is the architecture the finding was measured on.
if want modality; then
  echo; echo "### STAGE 3: modality ablation across subjects"
  : > "$QUEUES/modality.txt"
  for S in $SUBJECTS; do
    for ARM in emg_only imu_only; do
      d="$OUT/s$S/$ARM"
      [ -f "$d/cnn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/04_train_cnn.py\" \
--data-config \"$ROOT/configs/data_${ARM}.yaml\" --subjects $S --out \"$d\" \
--max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs 12 \
--width-sweep $CNN_WIDTHS > \"$LOGS/s${S}_${ARM}.log\" 2>&1" >> "$QUEUES/modality.txt"
    done
  done
  maybe "run_queue \"$QUEUES/modality.txt\" modality"
fi

# ------------------------------------------- 4. CROSS-SUBJECT PRETRAINING
# The main accuracy bet, and the thing one subject cannot do at all. Accuracy is
# the binding constraint -- R2 0.69 is not a usable hand, and neither more data
# (<=0.08) nor more capacity (flat over 113x parameters) moves it. Training
# across people is the largest untried lever.
#
# REQUIRES normalisation.per_subject -- pooling subjects into one z-score
# expresses one person's EMG in another's units. Verified identical to the pooled
# path on a single subject, so nothing already published changes meaning.
if want pretrain; then
  echo; echo "### STAGE 4: cross-subject pretraining"
  : > "$QUEUES/pretrain.txt"
  for HELD in $SUBJECTS; do
    rest="$(echo $SUBJECTS | tr ' ' '\n' | grep -vx "$HELD" | tr '\n' ' ')"
    d="$OUT/pretrain_hold$HELD"
    [ -f "$d/snn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/03_train_snn.py\" \
--subjects $rest --out \"$d\" --max-windows $((WINDOWS * 4)) --max-val-windows $VAL_WINDOWS \
--epochs $EPOCHS --seed $SEED --device cpu > \"$LOGS/pretrain_hold$HELD.log\" 2>&1" >> "$QUEUES/pretrain.txt"
  done
  echo "  NOTE: set normalisation.per_subject: true in configs/data.yaml first."
  maybe "run_queue \"$QUEUES/pretrain.txt\" pretrain"
fi

# ------------------------------------------------------------- 5. COLLECT
if want collect; then
  echo; echo "### STAGE 5: aggregate"
  maybe "\"$PY\" \"$ROOT/scripts/10_aggregate_subjects.py\" --results \"$OUT\" \
        --out \"$OUT/summary.json\" 2>&1 | tee \"$LOGS/aggregate.log\""
fi

echo; echo "=============================================================="
echo " DONE. Results in $OUT, logs in $LOGS"
echo " Aggregate table: $OUT/summary.json"
echo "=============================================================="
