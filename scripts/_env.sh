#!/usr/bin/env bash
# Shared environment for every run script. Source it, do not execute it:
#
#     . "$(dirname "$0")/_env.sh"
#
# Everything here is derived, not hardcoded. The run scripts previously carried
# absolute Windows paths, which meant none of them would start on the university
# machine -- and finding that out there costs a booked slot, not five minutes.

set -u

# --- repo root, from this file's own location -----------------------------
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_HERE/.." && pwd)"
export ROOT

# --- interpreter ----------------------------------------------------------
# Override with SIE_PYTHON to pin a specific interpreter:
#     SIE_PYTHON=/opt/py311/bin/python ./scripts/run_uni.sh
if [ -n "${SIE_PYTHON:-}" ]; then
  PY="$SIE_PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then            # POSIX venv in-tree
  PY="$ROOT/.venv/bin/python"
elif [ -x "$ROOT/.venv/Scripts/python.exe" ]; then    # Windows venv in-tree
  PY="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/../.venv311/Scripts/python.exe" ]; then   # this dev machine
  PY="$ROOT/../.venv311/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  PY="$(command -v python)"
fi
export PY

if [ -z "${PY:-}" ] || ! "$PY" -c "import sys; sys.exit(0)" >/dev/null 2>&1; then
  echo "FATAL: no usable Python found. Set SIE_PYTHON=/path/to/python." >&2
  exit 1
fi

# --- parallelism ----------------------------------------------------------
# The SNN forward pass is a 222-tick Python loop over small layers: it is bound
# by per-op dispatch, not arithmetic. Measured 56 windows/s on ONE thread, 50 on
# sixteen, 34 on an RTX 4060. Throughput is therefore flat in thread count and
# linear in PROCESS count -- so every worker is single-threaded and parallelism
# comes from running many of them. More cores buy breadth, never a faster run.
#
# GNU nproc HONOURS OMP_NUM_THREADS. Every worker sets it to 1, the Docker image
# sets it globally, and a shell that inherits it would count one core and run
# the whole campaign serially (~500 h instead of ~46). Found in the container
# dry-run; ask with the OMP variables unset, and never trust nproc bare.
detect_cores () {
  if command -v nproc >/dev/null 2>&1; then
    env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc
  elif "$PY" -c "import os; print(len(os.sched_getaffinity(0)))" 2>/dev/null; then
    :
  elif [ -r /proc/cpuinfo ]; then grep -c ^processor /proc/cpuinfo
  else "$PY" -c "import os; print(os.cpu_count() or 4)"
  fi
}
CORES="${SIE_CORES:-$(detect_cores)}"
# Leave two cores for the OS and for whoever else is on the machine.
JOBS="${SIE_JOBS:-$(( CORES > 3 ? CORES - 2 : 1 ))}"
export CORES JOBS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# --- run a queue of shell commands, JOBS at a time ------------------------
# Each line of the file passed in is one command. Resumable by construction:
# every script it launches checkpoints per epoch and resumes from disk, so a
# killed run picks up where it stopped rather than starting over.
run_queue () {
  queue="$1"; label="${2:-queue}"
  total=$(grep -cve '^[[:space:]]*$' "$queue" || true)
  echo "[$label] $total job(s), $JOBS at a time, $CORES cores detected"
  # Exit codes are collected, not assumed. Subject 5 (2026-09) crashed the
  # same six scoring jobs on every re-run while this function reported
  # "all finished" -- a queue that cannot fail hides exactly the runs that
  # need a human. Failed commands land in <queue>.failed and the caller
  # gets a non-zero return.
  fails="$queue.failed"; : > "$fails"
  n=0
  while IFS= read -r cmd; do
    [ -z "${cmd// }" ] && continue
    n=$((n + 1))
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n 2>/dev/null || sleep 5; done
    echo "[$label] ($n/$total) $cmd"
    ( eval "$cmd" || echo "$cmd" >> "$fails" ) &
  done < "$queue"
  wait
  nf=$(grep -cve '^[[:space:]]*$' "$fails" || true)
  if [ "${nf:-0}" -gt 0 ]; then
    echo "[$label] $nf of $total job(s) FAILED -- commands in $fails; read their logs before re-running" >&2
    return 1
  fi
  rm -f "$fails"
  echo "[$label] all $total job(s) finished"
}

# Checks are STAGE-AWARE. h5py and requests are needed only to fetch and
# decimate the raw .mat files; training and evaluation run from the cache without
# them. Discovering that distinction at hour 1 of a booked slot is expensive, so
# the check names exactly what is missing and which stage it blocks.
check_deps () {
  need_data="${1:-1}"
  "$PY" - "$need_data" <<'PYCHECK'
import importlib, sys
need_data = sys.argv[1] == "1"
core = [("torch","torch"), ("numpy","numpy"), ("scipy","scipy"), ("yaml","pyyaml")]
data = [("h5py","h5py"), ("requests","requests")]
opt  = [("ptflops","ptflops"), ("matplotlib","matplotlib")]

def missing(mods):
    out = []
    for mod, pkg in mods:
        try:
            importlib.import_module(mod)
        except ImportError:
            out.append(pkg)
    return out

m_core, m_data, m_opt = missing(core), missing(data), missing(opt)
if m_core:
    print("FATAL: core dependencies missing: " + " ".join(m_core))
    print("       nothing runs without these.  pip install " + " ".join(m_core))
    sys.exit(1)
if m_data and need_data:
    print("FATAL: stage 'data' needs: " + " ".join(m_data))
    print("       h5py reads DB8's MATLAB v7.3 files; requests fetches them.")
    print("       pip install " + " ".join(m_data))
    sys.exit(1)
if m_data:
    print("note:  " + " ".join(m_data) + " missing -- download/decimate would fail,")
    print("       but training runs from the existing cache.")
if m_opt:
    print("note:  optional missing: " + " ".join(m_opt) + " (ptflops = MAC cross-check)")
import torch
print("deps   ok, torch " + torch.__version__)
PYCHECK
}

preflight () {
  need_data="${1:-1}"
  echo "ROOT   $ROOT"
  echo "PY     $PY  ($("$PY" -c 'import sys;print(sys.version.split()[0])'))"
  echo "CORES  $CORES   JOBS $JOBS"
  if [ "$JOBS" -le 1 ] && [ "$CORES" -ge 4 ]; then
    echo "WARNING: JOBS=$JOBS on $CORES cores -- the campaign would run serially." >&2
    echo "         Set SIE_JOBS explicitly (e.g. SIE_JOBS=$((CORES - 2)))." >&2
  fi
  if [ "$CORES" -le 2 ]; then
    echo "WARNING: only $CORES core(s) visible. Inside Docker Desktop, raise the" >&2
    echo "         CPU allocation in Settings > Resources, or set SIE_CORES." >&2
  fi
  check_deps "$need_data" || exit 1
  if "$PY" -m pytest "$ROOT/tests" -q >/dev/null 2>&1; then
    echo "tests  pass"
  else
    echo "FATAL: the test suite fails on this machine. Fix that before spending" >&2
    echo "       the slot -- run: $PY -m pytest tests/ -q" >&2
    exit 1
  fi
}
