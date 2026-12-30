#!/usr/bin/env bash
# All the extra runs, then the report. Used by notebooks/extra_runs_full.ipynb
# through run_colab.sh, which adds the Drive restore and the ten-minute saves:
#
#     SIE_RUNNER=scripts/run_extra_full.sh bash scripts/run_colab.sh
#
# Not to be confused with run_extra.sh, the first version of these runs
# (notebooks/colab_extra_runs_fixed.ipynb). extra_runs/README.md compares them.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${SIE_PYTHON:-python3}"
"$PY" -u extra_runs/run.py "$@"
rc=$?
case " $* " in *" --dry-run "*|*" --smoke "*) exit $rc ;; esac
"$PY" extra_runs/report.py > /dev/null || rc=1      # partial results are fine
exit $rc
