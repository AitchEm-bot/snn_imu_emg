#!/usr/bin/env bash
# THE COLAB RUN -- run_uni.sh wrapped for Google Colab's disposable VMs.
#
#     bash scripts/run_colab.sh --dry-run          # plan + preflight, runs nothing
#     bash scripts/run_colab.sh --stage baseline   # one stage, Drive-backed
#     bash scripts/run_colab.sh                    # everything (multiple sessions)
#
# Everything Colab needs beyond the university runbook lives HERE, so
# run_uni.sh stays byte-identical between the two vehicles:
#
#   * PERSISTENCE. A Colab VM evaporates at session end (24 h cap on Pro).
#     data/interim, results/uni and results/logs/uni are restored from Google
#     Drive before anything runs, rsynced back every SIE_SYNC_MINUTES
#     (default 10), and once more at exit. A killed session therefore costs
#     at most one sync interval plus one training epoch (trainers checkpoint
#     per epoch; finished jobs skip on their output files).
#   * REFUSAL TO RUN UNBACKED. If Drive is not mounted this script stops:
#     hours of compute on a disk that disappears is the worst failure mode a
#     Colab campaign has. SIE_NO_DRIVE=1 overrides, for smoke tests only.
#   * AN ENVIRONMENT SNAPSHOT (pip freeze, cores, RAM, disk) written into
#     results/logs/uni on every real invocation -- the audit trail the
#     COLAB.md checklist reads.
#
# The experiment logic, splits, budgets and seeds live in run_uni.sh and the
# configs. This file must never touch them (standing honesty rule 1); it only
# moves bytes between the VM and Drive.
set -u
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_HERE/.." && pwd)"

DRIVE="${SIE_DRIVE_DIR:-/content/drive/MyDrive/snn_imu_emg_campaign}"
SYNC_MINUTES="${SIE_SYNC_MINUTES:-10}"
DRY=0; case " $* " in *" --dry-run "*) DRY=1 ;; esac

# The PARENT must already exist: for the default that is /content/drive/MyDrive,
# which only exists once Drive is mounted. A typo'd SIE_DRIVE_DIR fails the same
# way instead of silently syncing into a directory nothing persists.
if [ ! -d "$(dirname "$DRIVE")" ]; then
  if [ "${SIE_NO_DRIVE:-0}" = "1" ]; then
    echo "WARNING: SIE_NO_DRIVE=1 -- results live only on this VM and DIE WITH IT." >&2
    DRIVE=""
  else
    echo "FATAL: $(dirname "$DRIVE") does not exist -- Google Drive is not mounted." >&2
    echo "       Run the notebook's Drive cell first:" >&2
    echo "           from google.colab import drive; drive.mount('/content/drive')" >&2
    echo "       (Override the location with SIE_DRIVE_DIR, or set SIE_NO_DRIVE=1" >&2
    echo "       for a throwaway smoke test whose results you accept losing.)" >&2
    exit 1
  fi
fi

# Drive mirrors the repo layout exactly: $DRIVE/results/uni <-> results/uni etc.
_PAIRS="data/interim results/uni results/logs/uni"

_mirror () {  # copy $1/ into $2/ (rsync where available, cp -u elsewhere)
  mkdir -p "$2"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a "$1/" "$2/"
  else
    (cd "$1" && cp -Rpu . "$2")
  fi
}

restore () {
  [ -n "$DRIVE" ] || return 0
  for p in $_PAIRS; do
    [ -d "$DRIVE/$p" ] && _mirror "$DRIVE/$p" "$ROOT/$p"
  done
  n=$(find "$ROOT/results/uni" -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
  echo "== restored   $n result json(s) + cache from $DRIVE"
}

sync_back () {
  [ -n "$DRIVE" ] || return 0
  for p in $_PAIRS; do
    [ -d "$ROOT/$p" ] && _mirror "$ROOT/$p" "$DRIVE/$p"
  done
  echo "$(date -u +'%Y-%m-%dT%H:%M:%SZ')  $1" >> "$DRIVE/sync_log.txt"
}

echo "== drive      ${DRIVE:-DISABLED (SIE_NO_DRIVE=1)}"
restore

if [ "$DRY" = "0" ]; then
  mkdir -p "$ROOT/results/logs/uni"
  snap="$ROOT/results/logs/uni/colab_env_$(date -u +%Y%m%d_%H%M%S).txt"
  { date -u; uname -a; echo "nproc: $(nproc 2>/dev/null || echo '?')";
    free -h 2>/dev/null; df -h "$ROOT" 2>/dev/null;
    "${SIE_PYTHON:-python3}" -m pip freeze 2>/dev/null; } > "$snap" || true
  echo "== env snap   $snap"
fi

SYNC_PID=""
if [ "$DRY" = "0" ] && [ -n "$DRIVE" ]; then
  ( while sleep $((SYNC_MINUTES * 60)); do sync_back periodic; done ) &
  SYNC_PID=$!
  trap 'if [ -n "$SYNC_PID" ]; then kill "$SYNC_PID" 2>/dev/null; fi; \
        sync_back final; echo "== final sync -> $DRIVE"' EXIT
  echo "== sync       every $SYNC_MINUTES min -> $DRIVE (and once at exit)"
fi

bash "$ROOT/${SIE_RUNNER:-scripts/run_uni.sh}" "$@"
rc=$?
exit $rc
