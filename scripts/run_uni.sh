#!/usr/bin/env bash
# THE UNIVERSITY RUN -- the VALIDATION.md campaign. One command, resumable.
#
#     ./scripts/run_uni.sh                  # everything (~46 h on 16 cores)
#     ./scripts/run_uni.sh --stage energy   # one stage
#     ./scripts/run_uni.sh --dry-run        # print the plan, run nothing
#     docker compose up -d                  # the same, inside the image (RUNBOOK.md)
#
# THE RESEARCH QUESTION (VALIDATION.md section 0):
#
#   Which design factors govern the accuracy and estimated energy cost of
#   EMG+IMU finger-kinematics regression when it must generalise across
#   sessions -- and does a spiking architecture change the trade-off between
#   them?
#
# Every stage varies ONE factor and reads accuracy and energy; scripts/10 turns
# the outputs into the factor table that answers it.
#
#   stage     factor                             claim   writes (under results/uni)
#   data      --                                 all     data/interim cache
#   baseline  evaluation protocol & calibration  V1      protocol_s<S>.seed<SD>.{io,both}.json
#   energy    architecture: SNN vs CNN           V2 V3   energy_s<S>.seed<SD>.json
#   modality  sensor set                         V4      s<S>/<arm>/protocol.{io,both}.json
#   c1        temporal encoding / clock          V5      c1/s<S>_<arm>_<SD>.{json,io.json}
#   pretrain  training data (cross-subject)      V6      pretrain_hold<S>/protocol.{io,both}.json
#   emg       architecture x sensor set          V7      emg_only/{protocol,energy}_s<S>.seed<SD>*.json
#   capacity  capacity frontier, both models     V8      capacity/{snn_w*,cnn_w1.0}/...
#   collect   the factor table + figures         all     summary.json, figures/
#
# The pre-registered rules (VALIDATION.md section 2) are wired in here rather
# than remembered: median-vs-mean is a REPORTING rule (scripts/10), the SNN
# config is configs/encoders_f4.yaml, seeds are 3 per model, budgets are
# 8,000/500/whole-test, calibration is rep 1 scored on rep 2, and both scoring
# variants (calibrated-both, calibrated-inputs-only) are produced for every
# model so the glove-less headline never has to be recomputed.
#
# WHAT THIS DELIBERATELY DOES NOT RUN, with the measurements that retired it:
# 36k/72k window budgets (16x data moved calibrated accuracy <=0.08, optimum
# 8,000 -- RESULTS.md A.4) and n_fields 8 (f4 matches it at 2/3 energy -- A.15).
#
# RESUMABLE: every trainer checkpoints per epoch; finished jobs skip on their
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
DATA_MULTI="$ROOT/configs/data_multisubject.yaml"   # per-subject normalisation, generated
MODALITY_ARMS="emg_only:data_emg_only.yaml imu_only:data_imu_only.yaml imu_k8:data_imu_k8.yaml"
C1_ARMS="downsample_common phase_accumulator resample_common"

OUT="$ROOT/results/uni"
LOGS="$ROOT/results/logs/uni"
QUEUES="$OUT/_queues"
mkdir -p "$OUT" "$LOGS" "$QUEUES"

STAGE="all"; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$STAGE" in
  all|data|baseline|energy|modality|c1|pretrain|emg|capacity|collect) ;;
  *) echo "unknown stage '$STAGE' (data|baseline|energy|modality|c1|pretrain|emg|capacity|collect)" >&2; exit 2 ;;
esac

want () { [ "$STAGE" = "all" ] || [ "$STAGE" = "$1" ]; }
maybe () { if [ "$DRY" = "1" ]; then echo "DRY: $*"; else eval "$@"; fi; }
# Run a queue file, or in --dry-run describe it: how many jobs, and the first.
# Failures do not stop the campaign (jobs are independent per subject) but are
# counted and turn the final exit status non-zero, so nothing reports success
# over crashed jobs.
FAILED_QUEUES=0
queue () {
  q="$1"; label="$2"
  n=$(grep -cve '^[[:space:]]*$' "$q" || true)
  if [ "$DRY" = "1" ]; then
    echo "DRY [$label] $n job(s) pending"
    [ "$n" -gt 0 ] && echo "     e.g. $(head -n1 "$q" | cut -c1-160)..."
    return 0
  fi
  run_queue "$q" "$label" || FAILED_QUEUES=$((FAILED_QUEUES + 1))
}
# The scoring variants: calibrated-both (continuity) and calibrated-inputs-only
# (THE HEADLINE, VALIDATION.md section 2 rule 2). scripts/09 emits strict
# alongside each, so every model gets all three protocol levels.
variant_flag () { if [ "$1" = "io" ]; then echo "--no-calibrate-targets"; else echo ""; fi; }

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
  echo; echo "### STAGE 1: download + decimate (every factor needs it)"
  maybe "\"$PY\" \"$ROOT/scripts/00_download_db8.py\" --subjects $SUBJECTS \
        2>&1 | tee \"$LOGS/download.log\""
  maybe "\"$PY\" \"$ROOT/scripts/01_decimate_cache.py\" --subjects $SUBJECTS \
        2>&1 | tee \"$LOGS/decimate.log\""
fi

# ------------------------------------------- 2. FACTOR: EVALUATION PROTOCOL
# V1 (protocol levels), and the models V2/V3 are read from. 3 seeds per model
# per subject; every verdict in VALIDATION.md section 2 rests on these.
if want baseline; then
  echo; echo "### STAGE 2: baselines -- SNN f4@1111 + CNN, 3 seeds each, per subject"
  echo "    factor: evaluation protocol & calibration (V1); models for V2, V3"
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
  queue "$QUEUES/baseline.txt" baseline

  echo; echo "### STAGE 2b: score all three protocol levels, both variants, per subject x seed"
  : > "$QUEUES/protocol.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      d="$OUT/s$S"
      for V in both io; do
        [ -f "$OUT/protocol_s$S.seed$SD.$V.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \
\"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --subjects $S --encoder-config \"$ENC\" $(variant_flag $V) \
--cnn-models \"$d/cnn_s$SD/models\" --snn-checkpoint \"$d/snn_s$SD/models/snn.pt\" \
--max-windows $WINDOWS --out \"$OUT/protocol_s$S.seed$SD.$V.json\" \
> \"$LOGS/s${S}_proto_${SD}_$V.log\" 2>&1" >> "$QUEUES/protocol.txt"
      done
    done
  done
  queue "$QUEUES/protocol.txt" protocol
fi

# ------------------------------------------------- 3. FACTOR: ARCHITECTURE
# V2 (matched-pair energy ratio) and V3 (ceiling). SynOps are counted over the
# held-out session under the CALIBRATED inputs -- what a device would run -- and
# CNN MACs are architecture-only. The matching itself (median, inputs-only,
# gate 0.02, bracket rule) happens in scripts/10 on the stage-2b scores; the
# gate scripts/06 prints internally uses training-time strict means and is NOT
# the pre-registered one.
if want energy; then
  echo; echo "### STAGE 3: energy per (subject, seed) -- factor: architecture (V2, V3)"
  : > "$QUEUES/energy.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      d="$OUT/s$S"
      [ -f "$OUT/energy_s$S.seed$SD.json" ] || echo "\"$PY\" \"$ROOT/scripts/06_energy_latency_report.py\" \
--subjects $S --encoder-config \"$ENC\" --snn-dir \"$d/snn_s$SD\" --cnn-dir \"$d/cnn_s$SD\" \
--calibration-repetitions 1 --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS \
--timing-batches 8 --timing-warmup 2 --out \"$OUT/energy_s$S.seed$SD.json\" \
> \"$LOGS/s${S}_energy_$SD.log\" 2>&1" >> "$QUEUES/energy.txt"
    done
  done
  queue "$QUEUES/energy.txt" energy
fi

# --------------------------------------------------- 4. FACTOR: SENSOR SET
# V4. CNN only (fast, and the architecture the n=1 finding was measured on).
# EMG-only, IMU-only, and the 8-IMU subset; one seed (the finding is a 0.2-R2
# effect, not a 0.02 one). Scored cross-session like everything else, so the
# comparison against the full-sensor CNN of stage 2 is like for like. Amputees
# reported separately by scripts/10.
if want modality; then
  echo; echo "### STAGE 4: modality + sensor-count per subject -- factor: sensor set (V4)"
  : > "$QUEUES/modality.txt"
  for S in $SUBJECTS; do
    for pair in $MODALITY_ARMS; do
      arm="${pair%%:*}"; cfg="${pair##*:}"
      d="$OUT/s$S/$arm"
      [ -f "$d/cnn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/04_train_cnn.py\" \
--data-config \"$ROOT/configs/$cfg\" --subjects $S --seed 20260801 --encoder-config \"$ENC\" \
--out \"$d\" --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs $CNN_EPOCHS \
--width-sweep 0.06 0.25 0.5 > \"$LOGS/s${S}_${arm}.log\" 2>&1" >> "$QUEUES/modality.txt"
    done
  done
  queue "$QUEUES/modality.txt" modality

  echo; echo "### STAGE 4b: score the sensor arms cross-session, both variants"
  : > "$QUEUES/modality_score.txt"
  for S in $SUBJECTS; do
    for pair in $MODALITY_ARMS; do
      arm="${pair%%:*}"; cfg="${pair##*:}"
      d="$OUT/s$S/$arm"
      for V in both io; do
        # --snn-checkpoint points at a file that does not exist: CNN-only scoring.
        [ -f "$d/protocol.$V.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \
\"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --data-config \"$ROOT/configs/$cfg\" \
--subjects $S --encoder-config \"$ENC\" $(variant_flag $V) --cnn-models \"$d/models\" \
--snn-checkpoint \"$d/models/snn.pt\" --max-windows $WINDOWS --out \"$d/protocol.$V.json\" \
> \"$LOGS/s${S}_${arm}_proto_$V.log\" 2>&1" >> "$QUEUES/modality_score.txt"
      done
    done
  done
  queue "$QUEUES/modality_score.txt" modality_score
fi

# ------------------------------------------ 5. FACTOR: TEMPORAL ENCODING
# V5. The original 3-arm rate ablation was run within-session and found 74 Hz
# matching 1111; the sweep (A.15) found 74 Hz costing ~0.08 CROSS-session. The
# controls have never been run under the honest protocol; section 5 of
# RESULTS.md stays unquotable until they are. scripts/07 trains each arm and
# counts its SynOps (calibrated-both accuracy in its own JSON); scripts/09 then
# re-scores the saved model for the inputs-only headline via the encoder-config
# sidecar, exactly as the sweep did.
if want c1; then
  echo; echo "### STAGE 5: C1 controls cross-session -- factor: temporal encoding (V5)"
  echo "    subjects $C1_SUBJECTS, arms: $C1_ARMS"
  : > "$QUEUES/c1.txt"
  for S in $C1_SUBJECTS; do
    for ARM in $C1_ARMS; do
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
  queue "$QUEUES/c1.txt" c1

  echo; echo "### STAGE 5b: score the C1 arms inputs-only (the headline variant)"
  : > "$QUEUES/c1_score.txt"
  for S in $C1_SUBJECTS; do
    for ARM in $C1_ARMS; do
      for SD in $SEEDS; do
        o="$OUT/c1/s${S}_${ARM}_$SD"
        pt="$o.$ARM.s$SD.pt"; enc="$o.$ARM.s$SD.encoders.yaml"
        [ -f "$o.io.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \
\"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --subjects $S --encoder-config \"$enc\" \
--no-calibrate-targets --cnn-models \"$o.no_cnn\" --snn-checkpoint \"$pt\" \
--max-windows $WINDOWS --out \"$o.io.json\" > \"$LOGS/c1_s${S}_${ARM}_${SD}_io.log\" 2>&1" >> "$QUEUES/c1_score.txt"
      done
    done
  done
  queue "$QUEUES/c1_score.txt" c1_score
fi

# --------------------------------------------- 6. FACTOR: TRAINING DATA
# V6: the accuracy bet. Leave-one-subject-out: the SNN is trained on every
# OTHER subject (per-subject normalisation via configs/data_multisubject.yaml,
# no file edit needed) and scored ZERO-SHOT on the held-out person's held-out
# session, calibrated on its rep 1 like every other model. Compared in
# scripts/10 against that person's own per-subject baseline (stage 2).
if want pretrain; then
  echo; echo "### STAGE 6: leave-one-subject-out -- factor: training data (V6)"
  : > "$QUEUES/pretrain.txt"
  for HELD in $SUBJECTS; do
    rest="$(echo $SUBJECTS | tr ' ' '\n' | grep -vx "$HELD" | tr '\n' ' ')"
    d="$OUT/pretrain_hold$HELD"
    if [ -z "${rest// }" ]; then
      echo "  hold-out $HELD: no other subjects to train on -- skipped"; continue
    fi
    [ -f "$d/snn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/03_train_snn.py\" \
--data-config \"$DATA_MULTI\" --subjects $rest --seed 20260801 --encoder-config \"$ENC\" \
--out \"$d\" --max-windows $((WINDOWS * 4)) --max-val-windows $VAL_WINDOWS --epochs $EPOCHS \
--device cpu > \"$LOGS/pretrain_hold$HELD.log\" 2>&1" >> "$QUEUES/pretrain.txt"
  done
  queue "$QUEUES/pretrain.txt" pretrain

  echo; echo "### STAGE 6b: score each pretrained SNN on its held-out subject, both variants"
  : > "$QUEUES/pretrain_score.txt"
  for HELD in $SUBJECTS; do
    d="$OUT/pretrain_hold$HELD"
    [ -f "$d/snn_training.json" ] || [ "$DRY" = "1" ] || continue
    for V in both io; do
      [ -f "$d/protocol.$V.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \
\"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --data-config \"$DATA_MULTI\" --subjects $HELD \
--encoder-config \"$ENC\" $(variant_flag $V) --cnn-models \"$d/models\" --snn-checkpoint \"$d/models/snn.pt\" \
--max-windows $WINDOWS --out \"$d/protocol.$V.json\" > \"$LOGS/pretrain_hold${HELD}_proto_$V.log\" 2>&1" >> "$QUEUES/pretrain_score.txt"
    done
  done
  queue "$QUEUES/pretrain_score.txt" pretrain_score
fi

# ------------------------------- 7. FACTOR: ARCHITECTURE x SENSOR SET (V7)
# The campaign's own V4 result says EMG-only >= full sensors and is the ONLY
# working set for amputees -- but the sensor ablation was CNN-only, so the
# configuration that finding implies (an EMG-only SNN) was never measured.
# A.5 measured the SNN's advantage at 5.18x on EMG alone vs 1.22x with the
# IMU: spike coding suits sparse event-like signals. Hypotheses and the
# falsification criterion are pre-registered in VALIDATION.md V7.
#
# Outputs deliberately MIRROR the baseline+energy layout under emg_only/, so
# scripts/10 reuses the same matched-pair code on them -- same gate, same
# metric, same bracket rule. The CNN is retrained at 3 seeds x 6 widths (the
# modality stage used 1 seed x 3 widths, which is not enough to match on).
if want emg; then
  echo; echo "### STAGE 7: EMG-only SNN + CNN -- factor: architecture x sensor set (V7)"
  E="$OUT/emg_only"
  DATA_EMG="$ROOT/configs/data_emg_only.yaml"
  mkdir -p "$E"
  : > "$QUEUES/emg.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      d="$E/s$S"
      [ -f "$d/snn_s$SD/snn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/03_train_snn.py\" \
--data-config \"$DATA_EMG\" --subjects $S --seed $SD --encoder-config \"$ENC\" --out \"$d/snn_s$SD\" \
--max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs $EPOCHS --device cpu \
> \"$LOGS/s${S}_emgsnn_$SD.log\" 2>&1" >> "$QUEUES/emg.txt"
      [ -f "$d/cnn_s$SD/cnn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/04_train_cnn.py\" \
--data-config \"$DATA_EMG\" --subjects $S --seed $SD --encoder-config \"$ENC\" --out \"$d/cnn_s$SD\" \
--max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs $CNN_EPOCHS \
--width-sweep $CNN_WIDTHS > \"$LOGS/s${S}_emgcnn_$SD.log\" 2>&1" >> "$QUEUES/emg.txt"
    done
  done
  queue "$QUEUES/emg.txt" emg

  echo; echo "### STAGE 7b: score the EMG-only models cross-session, both variants"
  : > "$QUEUES/emg_score.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      d="$E/s$S"
      for V in both io; do
        [ -f "$E/protocol_s$S.seed$SD.$V.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \
\"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --data-config \"$DATA_EMG\" --subjects $S \
--encoder-config \"$ENC\" $(variant_flag $V) --cnn-models \"$d/cnn_s$SD/models\" \
--snn-checkpoint \"$d/snn_s$SD/models/snn.pt\" --max-windows $WINDOWS \
--out \"$E/protocol_s$S.seed$SD.$V.json\" \
> \"$LOGS/s${S}_emgproto_${SD}_$V.log\" 2>&1" >> "$QUEUES/emg_score.txt"
      done
    done
  done
  queue "$QUEUES/emg_score.txt" emg_score

  echo; echo "### STAGE 7c: EMG-only energy per (subject, seed)"
  : > "$QUEUES/emg_energy.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      d="$E/s$S"
      [ -f "$E/energy_s$S.seed$SD.json" ] || echo "\"$PY\" \"$ROOT/scripts/06_energy_latency_report.py\" \
--data-config \"$DATA_EMG\" --subjects $S --encoder-config \"$ENC\" --snn-dir \"$d/snn_s$SD\" \
--cnn-dir \"$d/cnn_s$SD\" --calibration-repetitions 1 --max-windows $WINDOWS \
--max-val-windows $VAL_WINDOWS --timing-batches 8 --timing-warmup 2 \
--out \"$E/energy_s$S.seed$SD.json\" > \"$LOGS/s${S}_emgenergy_$SD.log\" 2>&1" >> "$QUEUES/emg_energy.txt"
    done
  done
  queue "$QUEUES/emg_energy.txt" emg_energy
fi


# ------------------------------- 7b. FACTOR: CAPACITY FRONTIER, BOTH MODELS (V8)
# The campaign characterised the CNN's accuracy-energy frontier at six widths
# and the SNN's at ONE. Every matched pair therefore compares a point to a
# curve, which is the only reason the gate/bracket/tie-break machinery exists.
# This sweeps the SNN over the CNN's OWN six multipliers -- the same fractional
# range of each architecture's nominal design, which also happens to be
# parameter-matched to within 5% at x0.06 -- and adds the CNN at x1.0, its
# designed size, which the campaign never ran. Result: seven points per
# architecture and a frontier-vs-frontier comparison. Pre-registered as V8.
#
# Layout mirrors baseline+energy under capacity/<arm>/ so scripts/10 reuses the
# same loaders per arm. SNN arms are scored SNN-only (nonexistent --cnn-models),
# the CNN arm CNN-only (nonexistent --snn-checkpoint); both patterns are already
# used by the c1 and modality stages.
SNN_WIDTHS="${SIE_SNN_WIDTHS:-0.06 0.1 0.125 0.15 0.25 0.5}"
if want capacity; then
  echo; echo "### STAGE 7b: capacity frontier -- factor: capacity, both models (V8)"
  echo "    SNN widths: $SNN_WIDTHS   (x1.0 already measured by stage 2)"
  C="$OUT/capacity"; mkdir -p "$C"
  : > "$QUEUES/capacity.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      for W in $SNN_WIDTHS; do
        d="$C/snn_w$W/s$S"
        [ -f "$d/snn_s$SD/snn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/03_train_snn.py\" --subjects $S --seed $SD --encoder-config \"$ENC\" --width $W --out \"$d/snn_s$SD\" --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs $EPOCHS --device cpu > \"$LOGS/s${S}_capsnn_w${W}_$SD.log\" 2>&1" >> "$QUEUES/capacity.txt"
      done
      # the CNN at its designed size -- the one width the campaign never ran
      d="$C/cnn_w1.0/s$S"
      [ -f "$d/cnn_s$SD/cnn_training.json" ] || echo "\"$PY\" \"$ROOT/scripts/04_train_cnn.py\" --subjects $S --seed $SD --encoder-config \"$ENC\" --out \"$d/cnn_s$SD\" --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --epochs $CNN_EPOCHS --width-sweep 1.0 > \"$LOGS/s${S}_capcnn_$SD.log\" 2>&1" >> "$QUEUES/capacity.txt"
    done
  done
  queue "$QUEUES/capacity.txt" capacity

  echo; echo "### STAGE 7c: score every capacity arm cross-session, both variants"
  : > "$QUEUES/capacity_score.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      for W in $SNN_WIDTHS; do
        a="$C/snn_w$W"; d="$a/s$S"
        for V in both io; do
          [ -f "$a/protocol_s$S.seed$SD.$V.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --subjects $S --encoder-config \"$ENC\" $(variant_flag $V) --cnn-models \"$d/no_cnn\" --snn-checkpoint \"$d/snn_s$SD/models/snn.pt\" --max-windows $WINDOWS --out \"$a/protocol_s$S.seed$SD.$V.json\" > \"$LOGS/s${S}_capproto_w${W}_${SD}_$V.log\" 2>&1" >> "$QUEUES/capacity_score.txt"
        done
      done
      a="$C/cnn_w1.0"; d="$a/s$S"
      for V in both io; do
        [ -f "$a/protocol_s$S.seed$SD.$V.json" ] || echo "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; \"$PY\" \"$ROOT/scripts/09_protocol_comparison.py\" --subjects $S --encoder-config \"$ENC\" $(variant_flag $V) --cnn-models \"$d/cnn_s$SD/models\" --snn-checkpoint \"$d/no_snn.pt\" --max-windows $WINDOWS --out \"$a/protocol_s$S.seed$SD.$V.json\" > \"$LOGS/s${S}_capcnnproto_${SD}_$V.log\" 2>&1" >> "$QUEUES/capacity_score.txt"
      done
    done
  done
  queue "$QUEUES/capacity_score.txt" capacity_score

  echo; echo "### STAGE 7d: capacity energy per (arm, subject, seed)"
  : > "$QUEUES/capacity_energy.txt"
  for S in $SUBJECTS; do
    for SD in $SEEDS; do
      for W in $SNN_WIDTHS; do
        a="$C/snn_w$W"
        # --cnn-dir points at stage 2's CNNs: they exist, and 06 needs a CNN side.
        # Only the SNN block of this report is read by scripts/10 for the arm.
        [ -f "$a/energy_s$S.seed$SD.json" ] || echo "\"$PY\" \"$ROOT/scripts/06_energy_latency_report.py\" --subjects $S --encoder-config \"$ENC\" --snn-dir \"$a/s$S/snn_s$SD\" --cnn-dir \"$OUT/s$S/cnn_s$SD\" --calibration-repetitions 1 --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --timing-batches 8 --timing-warmup 2 --out \"$a/energy_s$S.seed$SD.json\" > \"$LOGS/s${S}_capenergy_w${W}_$SD.log\" 2>&1" >> "$QUEUES/capacity_energy.txt"
      done
      a="$C/cnn_w1.0"
      [ -f "$a/energy_s$S.seed$SD.json" ] || echo "\"$PY\" \"$ROOT/scripts/06_energy_latency_report.py\" --subjects $S --encoder-config \"$ENC\" --snn-dir \"$OUT/s$S/snn_s$SD\" --cnn-dir \"$a/s$S/cnn_s$SD\" --calibration-repetitions 1 --max-windows $WINDOWS --max-val-windows $VAL_WINDOWS --timing-batches 8 --timing-warmup 2 --out \"$a/energy_s$S.seed$SD.json\" > \"$LOGS/s${S}_capcnnenergy_$SD.log\" 2>&1" >> "$QUEUES/capacity_energy.txt"
    done
  done
  queue "$QUEUES/capacity_energy.txt" capacity_energy
fi

# ------------------------------------------------------------- 8. COLLECT
if want collect; then
  echo; echo "### STAGE 8: the factor table (refuses mismatched protocols; amputees broken out)"
  maybe "\"$PY\" \"$ROOT/scripts/10_aggregate_subjects.py\" --results \"$OUT\" \
        --out \"$OUT/summary.json\" 2>&1 | tee \"$LOGS/aggregate.log\""
  # The pre-registered figures, drawn from summary.json only (COLAB.md section 8).
  # Non-fatal: a figure failure must never mask the factor table's exit status.
  maybe "\"$PY\" \"$ROOT/scripts/11_figures.py\" --summary \"$OUT/summary.json\" \
        --out \"$OUT/figures\" 2>&1 | tee \"$LOGS/figures.log\" || true"
fi

echo; echo "=============================================================="
if [ "${FAILED_QUEUES:-0}" -gt 0 ]; then
  echo " $FAILED_QUEUES queue(s) had FAILED job(s) -- see the *.failed files in"
  echo " $QUEUES and the logs in $LOGS. Fix the cause before re-running;"
  echo " re-running without a fix repeats the same failures."
  echo "=============================================================="
  exit 1
fi
echo " DONE. Results in $OUT, logs in $LOGS, factor table in $OUT/summary.json"
echo " Priority if time ran out was the stage order (VALIDATION.md section 3)."
echo "=============================================================="
