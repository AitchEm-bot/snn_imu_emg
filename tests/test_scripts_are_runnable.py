"""Every script must at least parse, and expose the flags callers pass it.

This exists because it did not. A patch to scripts/03, 04 and 07 introduced a
broken line continuation, the whole suite stayed green, the scripts were
committed and pushed, and the breakage only surfaced when a multi-hour run died
on the first line of work it reached.

The suite was green because nothing in it touched the scripts. All the tests
lived under src/, which is exactly where the bug was not. A script that will not
parse is a total failure of the most expensive thing in this project -- a
60-hour training run -- so the cheapest possible check for it is worth having.

These are deliberately shallow: compile the file, and confirm the arguments the
run scripts actually pass are still declared. Anything deeper means importing
torch eleven times per test run.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.py"))

# Flags run_uni.sh (and the probe launchers) pass. Every stage of the university
# run is a line in this table.
# A silently renamed flag fails the same way a syntax error does, just later.
REQUIRED_FLAGS = {
    "03_train_snn.py": ["--max-windows", "--max-val-windows", "--max-test-windows",
                        "--epochs", "--seed", "--out", "--calibration-repetitions",
                        "--no-resume", "--subjects", "--data-config",
                        "--encoder-config", "--device", "--width"],
    "04_train_cnn.py": ["--max-windows", "--max-val-windows", "--epochs",
                        "--width-sweep", "--out", "--calibration-repetitions",
                        "--no-resume", "--subjects", "--seed", "--data-config",
                        "--encoder-config"],
    "06_energy_latency_report.py": ["--subjects", "--encoder-config", "--snn-dir",
                                    "--cnn-dir", "--calibration-repetitions",
                                    "--max-windows", "--max-val-windows",
                                    "--timing-batches", "--timing-warmup", "--out"],
    "07_ablation_rates.py": ["--arms", "--max-windows", "--max-val-windows",
                             "--epochs", "--seed", "--device", "--out",
                             "--calibration-repetitions", "--no-resume",
                             "--subjects", "--encoder-config", "--n-fields",
                             "--save-model"],
    "09_protocol_comparison.py": ["--cnn-models", "--snn-checkpoint",
                                  "--max-windows", "--calibration-repetitions",
                                  "--out", "--subjects", "--data-config",
                                  "--encoder-config", "--no-calibrate-targets"],
    "10_aggregate_subjects.py": ["--results", "--out", "--metric"],
    "11_figures.py": ["--summary", "--out", "--dpi"],
    "12_diagnose_subject.py": ["--subjects", "--data-config", "--json-out"],
}


def test_scripts_directory_is_not_empty():
    assert SCRIPTS, "no scripts found -- this suite would vacuously pass"


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_script_parses(path: Path):
    """The check that would have caught it."""
    source = path.read_text(encoding="utf-8")
    try:
        ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        pytest.fail(f"{path.name} does not parse: line {exc.lineno}: {exc.msg}\n"
                    f"  {(exc.text or '').strip()}")


@pytest.mark.parametrize("name", sorted(REQUIRED_FLAGS), ids=str)
def test_script_declares_the_flags_its_callers_pass(name: str):
    """A renamed flag breaks a run script exactly as fatally as a syntax error,
    and argparse only says so once the process is already started."""
    path = ROOT / "scripts" / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    source = path.read_text(encoding="utf-8")

    declared = set()
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    declared.add(arg.value)

    missing = [f for f in REQUIRED_FLAGS[name] if f not in declared]
    assert not missing, f"{name} no longer declares {missing}"
