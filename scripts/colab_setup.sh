#!/usr/bin/env bash
# Colab session setup: install the PINNED environment and prove it works.
# Run once at the start of every Colab session, before run_colab.sh:
#
#     bash scripts/colab_setup.sh
#
# The pins are the versions every laptop result was produced with, and the
# same ones the Docker image ships (Dockerfile): torch 2.13.0 (CPU wheel),
# numpy 2.4.6, scipy 1.17.1. Colab pre-installs different versions;
# installing over them is expected and safe here because every job runs in a
# fresh python subprocess -- nothing needs a kernel restart.
#
# IF A PIN FAILS TO INSTALL (a future Colab image drops these wheels): STOP.
# Do not substitute versions silently. Write what happened and what you
# installed instead into results/uni/ENVIRONMENT_DEVIATIONS.md, tell Hani,
# and only then run. Version drift is an environment fix only when recorded.
set -u
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_HERE/.." && pwd)"
PY="${SIE_PYTHON:-python3}"

fail () {
  echo >&2
  echo "FATAL: $*" >&2
  echo "       Read the header of scripts/colab_setup.sh before changing any pin." >&2
  exit 1
}

echo "== python     $("$PY" -V 2>&1)"
echo "== pinned installs (the versions every committed result used)"
"$PY" -m pip install -q --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.13.0" || fail "torch==2.13.0 (CPU wheel) did not install"
"$PY" -m pip install -q "numpy==2.4.6" "scipy==1.17.1" \
  || fail "numpy==2.4.6 / scipy==1.17.1 did not install"

# The rest of the requirements, minus what only a dev laptop needs. jupyter is
# excluded on purpose: installing it over Colab's own can break the frontend.
grep -vE '^(jupyter|seaborn|ruff)\b' "$ROOT/requirements.txt" > /tmp/colab_req.txt
"$PY" -m pip install -q -r /tmp/colab_req.txt || fail "requirements.txt did not install"

"$PY" - <<'PYCHECK' || fail "import check failed"
import h5py, matplotlib, numpy, requests, scipy, torch, yaml
print(f"deps ok: torch {torch.__version__}  numpy {numpy.__version__}  "
      f"scipy {scipy.__version__}")
PYCHECK

echo "== test suite (the run refuses to start while this is red)"
cd "$ROOT" && "$PY" -m pytest tests -q \
  || fail "the test suite is red on this VM -- do not spend the session; report the output"
echo "== setup complete -- next: bash scripts/run_colab.sh --dry-run"
