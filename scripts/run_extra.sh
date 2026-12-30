#!/usr/bin/env bash
# THE EXTRA RUNS (R0-R5). Same trainers, splits, budgets and seeds as run_uni.sh.
#
#     bash scripts/run_colab_extra.sh --stage r1     # one stage, Drive-backed
#     bash scripts/run_colab_extra.sh --dry-run      # pending jobs, runs nothing
#
# Everything is written under results/uni/extra, so no campaign result is touched.
# One queue line = one model: train, score and (SNN) energy. Each step skips on its
# own output file, so re-running a stage after a dead session continues it.
. "$(dirname "$0")/_env.sh"

SUBJECTS="${SIE_SUBJECTS:-1 2 3 4 5 6 7 8 9 10 11 12}"
SEEDS="${SIE_SEEDS:-20260801 20260802 20260803}"
EPOCHS=60                                       # SNN, as in run_uni.sh
CNN_EPOCHS=12                                   # CNN, as in run_uni.sh
LONG_EPOCHS=60                                  # R1: the SNN's epoch budget
SNN_WIDTHS="${SIE_SNN_WIDTHS:-0.25 0.125 0.15 0.1 0.5 0.06}"   # R2: best full-sensor widths first
TRAIN="--max-windows 8000 --max-val-windows 500"
ENC=configs/encoders_f4.yaml
EMG=configs/data_emg_only.yaml
ALL=configs/data.yaml

cd "$ROOT"                                      # every path below is relative to the repo
OUT=results/uni
X=$OUT/extra
CFG=$X/configs
LOGS=results/logs/uni/extra
QUEUES=$X/_queues
mkdir -p "$CFG" "$LOGS" "$QUEUES"
echo "models/" > "$X/.gitignore"                # weights stay on Drive, not in git

STAGE="all"; DRY=0; FAILED=0
while [ $# -gt 0 ]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$STAGE" in all|r0|r1|r2|r3|r4|r5|collect) ;; *) echo "unknown stage '$STAGE'" >&2; exit 2 ;; esac
want () { [ "$STAGE" = "all" ] || [ "$STAGE" = "$1" ]; }

# --------------------------------------------- one model: train, score, energy
# step <output> <log name> <script> <args>: skipped once its output exists
step () { [ -f "$1" ] || "$PY" "${@:3}" >> "$LOGS/$2.log" 2>&1; }

# score <tree> <data config> <subject> <seed>: strict + calibrated inputs-only
score () {
  out="$X/$1/protocol_s$3.seed$4.io.json"
  step "$out" "$1_s$3_$4_proto" scripts/09_protocol_comparison.py --data-config "$2" --subjects "$3" \
    --encoder-config "$ENC" --no-calibrate-targets $TRAIN \
    --cnn-models "$X/$1/s$3/cnn_s$4/models" --snn-checkpoint "$X/$1/s$3/snn_s$4/models/snn.pt" --out "$out"
}
# cnn <tree> <data config> <subject> <seed> <epochs> <widths...>
cnn () {
  out="$X/$1/s$3/cnn_s$4"
  step "$out/cnn_training.json" "$1_s$3_$4" scripts/run_cached.py scripts/04_train_cnn.py --data-config "$2" \
    --subjects "$3" --seed "$4" --encoder-config "$ENC" $TRAIN --epochs "$5" --width-sweep "${@:6}" --out "$out" &&
  score "$1" "$2" "$3" "$4"
}
# snn <tree> <data config> <subject> <seed> <width> <folder of the CNNs scripts/06 times alongside>
snn () {
  out="$X/$1/s$3/snn_s$4"
  step "$out/snn_training.json" "$1_s$3_$4" scripts/run_cached.py scripts/03_train_snn.py --data-config "$2" \
    --subjects "$3" --seed "$4" --encoder-config "$ENC" $TRAIN --epochs $EPOCHS --width "$5" --device cpu --out "$out" &&
  score "$1" "$2" "$3" "$4" || return 1
  out="$X/$1/energy_s$3.seed$4.json"
  step "$out" "$1_s$3_$4_energy" scripts/06_energy_latency_report.py --data-config "$2" --subjects "$3" \
    --encoder-config "$ENC" --snn-dir "$X/$1/s$3/snn_s$4" --cnn-dir "$6/s$3/cnn_s$4" $TRAIN \
    --calibration-repetitions 1 --timing-batches 8 --timing-warmup 2 --out "$out"
}
# ridge <arm> <subject>
ridge () {
  out="$X/r4/s$2.$1.json"
  step "$out" "r4_s$2_$1" scripts/11_ridge_baseline.py --data-config "$CFG/r4_$1.yaml" --subjects "$2" \
    --encoder-config "$ENC" $TRAIN --label "$1" --out "$out"
}
# degrees <sensor set> <data config> <subject> <model folders...>: skips models it has already scored
degrees () {
  "$PY" scripts/14_error_degrees.py --data-config "$2" --subject "$3" --encoder-config "$ENC" --doa "$CFG/doa.json" \
    --out "$X/r0/s$3.$1.json" --roots "${@:4}" >> "$LOGS/r0_s$3_$1.log" 2>&1
}

# ---------------------------------------------------------------- queues
begin () { Q="$QUEUES/$1.txt"; : > "$Q"; echo; echo "### $2"; }
add () { [ -f "$1" ] || echo "${*:2}" >> "$Q"; }     # add <last output> <queue line>
finish () {
  if [ "$DRY" = "1" ]; then echo "DRY $(wc -l < "$Q") job(s) pending"; return; fi
  run_queue "$Q" "$1" || FAILED=$((FAILED + 1))
}

preflight 0
[ -f data/interim/S1_A1_native.npz ] || {
  echo "FATAL: no data cache. Is data/interim restored from the campaign's Drive folder?" >&2; exit 1; }

# The data configs R3-R5 need, all derived from configs/data.yaml and written once.
[ -f "$CFG/r3_s12.yaml" ] || "$PY" - "$CFG" <<'PYCFG' || echo "WARNING: no R3 configs (error above); other stages are unaffected" >&2
import sys
from pathlib import Path
import numpy as np, yaml
out = Path(sys.argv[1])
base = Path("configs/data.yaml").read_text(encoding="utf-8")
def write(name, edit):
    cfg = yaml.safe_load(base); edit(cfg)
    (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
def only(cfg, keep):
    for m, spec in cfg["modalities"].items():
        if spec["role"] == "input" and m not in keep:
            spec["role"] = "unused"
# R5: sEMG plus one inertial sensor type
for m in ("acc", "gyro", "mag"):
    write(f"r5_{m}", lambda c: only(c, ("emg", m)))
# R4: scripts/11 has no inputs-only flag, so the config carries the main protocol
def ridge(cfg, keep):
    only(cfg, keep); cfg["normalisation"]["calibrate_targets"] = False
write("r4_all", lambda c: ridge(c, ("emg", "acc", "gyro", "mag")))
write("r4_emg", lambda c: ridge(c, ("emg",)))
# R3: keep only the columns that are not zero throughout all three recordings
for s, n_sensors in ((11, 13), (12, 12)):
    recs = [np.load(f"data/interim/S{s}_A{a}_native.npz") for a in (1, 2, 3)]
    live = {m: np.flatnonzero(np.any([r[f"array__{m}"].any(axis=0) for r in recs], axis=0)).tolist()
            for m in ("emg", "acc", "gyro", "mag")}
    found = {m: len(c) for m, c in live.items()}
    assert found == {"emg": n_sensors, **dict.fromkeys(("acc", "gyro", "mag"), 3 * n_sensors)}, (s, found)
    def channels(cfg):
        for m, cols in live.items():
            cfg["modalities"][m]["channels"] = cols
    write(f"r3_s{s}", channels)
PYCFG

# ------------------------------------------------------- R1: LONGER CNN TRAINING
if want r1; then
  begin r1 "R1: CNN at $LONG_EPOCHS epochs instead of $CNN_EPOCHS"
  for SD in $SEEDS; do for S in $SUBJECTS; do
    add "$X/r1_all/protocol_s$S.seed$SD.io.json" cnn r1_all $ALL $S $SD $LONG_EPOCHS 0.25 0.5 1.0
    add "$X/r1_emg/protocol_s$S.seed$SD.io.json" cnn r1_emg $EMG $S $SD $LONG_EPOCHS 0.25 0.5
  done; done
  finish r1
fi

# --------------------------------------------------- R2: SMALL SNNs ON sEMG ALONE
if want r2; then
  begin r2 "R2: sEMG-only CNN x1.0, then sEMG-only SNN at widths $SNN_WIDTHS"
  for SD in $SEEDS; do for S in $SUBJECTS; do
    add "$X/r2_cnn_w1.0/protocol_s$S.seed$SD.io.json" cnn r2_cnn_w1.0 $EMG $S $SD $CNN_EPOCHS 1.0
  done; done
  for W in $SNN_WIDTHS; do for SD in $SEEDS; do for S in $SUBJECTS; do
    add "$X/r2_snn_w$W/energy_s$S.seed$SD.json" snn r2_snn_w$W $EMG $S $SD $W $OUT/emg_only
  done; done; done
  finish r2
fi

# ------------------------------------------------------------ R4: LINEAR BASELINE
if want r4; then
  begin r4 "R4: ridge regression, all sensors and sEMG only"
  for S in $SUBJECTS; do for ARM in all emg; do
    add "$X/r4/s$S.$ARM.json" ridge $ARM $S
  done; done
  finish r4
fi

# ------------------------------------------------------------ R0: ERROR IN DEGREES
if want r0; then
  begin r0 "R0: error in degrees for every saved model, R1 and R2 included"
  for S in $SUBJECTS; do
    add "" degrees all $ALL $S "$OUT/s$S" "$OUT/capacity/*/s$S" "$X/r1_all/s$S"
    add "" degrees emg $EMG $S "$OUT/emg_only/s$S" "$X/r1_emg/s$S" "$X/r2_*/s$S"
  done
  finish r0
fi

# --------------------------------------------------- R5: ONE INERTIAL SENSOR TYPE
if want r5; then
  begin r5 "R5: CNN x0.25 on sEMG plus one inertial sensor type"
  for SD in $SEEDS; do for S in $SUBJECTS; do for M in acc gyro mag; do
    add "$X/r5_$M/protocol_s$S.seed$SD.io.json" cnn r5_$M $CFG/r5_$M.yaml $S $SD $CNN_EPOCHS 0.25
  done; done; done
  finish r5
fi

# --------------------------------------------------------- R3: EMPTY SLOTS REMOVED
if want r3; then
  begin r3 "R3: amputees without their empty sensor slots"
  for SD in $SEEDS; do for S in 11 12; do
    add "$X/r3_cnn/protocol_s$S.seed$SD.io.json" cnn r3_cnn $CFG/r3_s$S.yaml $S $SD $CNN_EPOCHS 0.06 0.5
  done; done
  for SD in $SEEDS; do for S in 11 12; do
    add "$X/r3_snn/energy_s$S.seed$SD.json" snn r3_snn $CFG/r3_s$S.yaml $S $SD 1.0 $X/r3_cnn
  done; done
  finish r3
fi

# ----------------------------------------------------------------------- COLLECT
if want collect && [ "$DRY" = "0" ]; then "$PY" scripts/15_extra_report.py || FAILED=$((FAILED + 1)); fi

[ "$FAILED" -eq 0 ] || { echo "$FAILED stage(s) had FAILED jobs -- see $QUEUES/*.failed and $LOGS" >&2; exit 1; }
echo; echo "DONE. Results in $X, logs in $LOGS"
