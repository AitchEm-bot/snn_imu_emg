"""The run scripts must at least parse, and stay LF.

`bash -n` catches the unbalanced quote or stray backslash that would otherwise
surface an hour into a booked slot. CRLF endings break bash outright on Linux
(the Docker image), which is why .gitattributes pins *.sh to LF; this checks the
working tree agrees, since core.autocrlf on Windows can undo that silently.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHELL_SCRIPTS = sorted((ROOT / "scripts").glob("*.sh"))
RUN_SCRIPTS = [p for p in SHELL_SCRIPTS if p.name in ("run_uni.sh", "_env.sh")]


def _bash():
    """Git's bash on Windows, never System32\\bash.exe (that launches WSL)."""
    if os.name == "nt":
        for cand in (r"C:\Program Files\Git\bin\bash.exe",
                     r"C:\Program Files\Git\usr\bin\bash.exe"):
            if Path(cand).exists():
                return cand
        return None
    return shutil.which("bash")


@pytest.mark.parametrize("path", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_shell_script_parses(path: Path):
    bash = _bash()
    if bash is None:
        pytest.skip("no bash available")
    proc = subprocess.run([bash, "-n", str(path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"{path.name}: {proc.stderr}"


@pytest.mark.parametrize("path", RUN_SCRIPTS, ids=lambda p: p.name)
def test_run_scripts_are_lf_in_the_index(path: Path):
    """What the Docker build context and a Linux clone receive is the INDEX
    content; the working tree may be CRLF on Windows and that is fine."""
    if shutil.which("git") is None:
        pytest.skip("no git")
    rel = path.relative_to(ROOT).as_posix()
    proc = subprocess.run(["git", "show", f":{rel}"], cwd=ROOT,
                          capture_output=True)
    if proc.returncode != 0:
        pytest.skip(f"{rel} not in the index yet")
    assert b"\r\n" not in proc.stdout, f"{rel} is CRLF in the index"


def test_core_detection_ignores_omp_num_threads():
    """GNU nproc honours OMP_NUM_THREADS. Every worker sets it to 1 and the Docker
    image sets it globally, so a naive `nproc` in that environment says 1 and
    the campaign runs serially. Found in the container dry-run (CORES 1, JOBS 1
    on a 16-core engine); this pins the fix."""
    bash = _bash()
    if bash is None:
        pytest.skip("no bash available")
    expected = os.cpu_count() or 1
    if expected < 2:
        pytest.skip("single-core machine cannot distinguish the failure")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OMP_THREAD_LIMIT": "1",
           "SIE_PYTHON": sys.executable}
    env.pop("SIE_CORES", None)
    proc = subprocess.run(
        [bash, "-c", '. "$1"; echo "$CORES"', "_", str(ROOT / "scripts" / "_env.sh")],
        env=env, cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    cores = int(proc.stdout.strip().splitlines()[-1])
    assert cores >= 2, f"_env.sh detected {cores} core(s) with OMP_NUM_THREADS=1 set"
    assert cores <= expected
