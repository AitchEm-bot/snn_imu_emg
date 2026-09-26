"""scripts/11 must turn summary.json into the five pre-registered figures,
with the audit trail COLAB.md promises: a manifest carrying the sha256 of the
exact summary the figures were drawn from, factors that did not run reported
as skipped, and nothing invented.

Reuses the synthetic results tree from test_aggregate_factors -- the figures
are drawn from whatever scripts/10 produces for it, so a change to summary.json's
shape breaks here before it breaks on the real campaign's output.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from test_aggregate_factors import build_tree, proto_payload, _w

ROOT = Path(__file__).resolve().parents[1]
AGGREGATE = ROOT / "scripts" / "10_aggregate_subjects.py"
FIGURES = ROOT / "scripts" / "11_figures.py"

pytest.importorskip("matplotlib")


def _summarise(root: Path) -> Path:
    out = root / "summary.json"
    proc = subprocess.run([sys.executable, str(AGGREGATE), "--results", str(root),
                           "--out", str(out)], capture_output=True, text=True)
    assert out.exists(), proc.stdout + proc.stderr
    return out

def _figures(summary: Path, out: Path):
    proc = subprocess.run([sys.executable, str(FIGURES), "--summary", str(summary),
                           "--out", str(out), "--dpi", "60"],
                          capture_output=True, text=True)
    manifest_path = out / "figures_manifest.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists() else None)
    return proc, manifest


def test_all_five_figures_from_a_full_tree(tmp_path):
    build_tree(tmp_path)
    summary = _summarise(tmp_path)
    figdir = tmp_path / "figures"
    proc, manifest = _figures(summary, figdir)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    assert set(manifest["figures"]) == {"protocol", "architecture", "sensors",
                                        "encoding", "training_data"}
    # V7 lives in its own subtree, absent from this tree on purpose
    assert set(manifest["skipped_factors"]) == {"architecture_emg", "capacity"}
    for fname in manifest["figures"].values():
        png = figdir / fname
        assert png.exists() and png.stat().st_size > 0, fname

    # the audit hook: the manifest names the exact summary it was drawn from
    assert manifest["summary_sha256"] == hashlib.sha256(summary.read_bytes()).hexdigest()
    assert manifest["metric"] == "median_per_dof"
    assert manifest["headline_variant"] == "io"
    assert "never hardware-measured" in manifest["note"]


def test_unrun_factors_are_skipped_not_invented(tmp_path):
    _w(tmp_path / "protocol_s1.seed1.io.json",
       proto_payload(0.6, {"0.06": 0.6}, calibrate_targets=False))
    summary = _summarise(tmp_path)
    proc, manifest = _figures(summary, tmp_path / "figures")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert set(manifest["figures"]) == {"protocol"}
    assert set(manifest["skipped_factors"]) == {"architecture", "sensors",
                                                "encoding", "training_data",
                                                "architecture_emg", "capacity"}
    assert all(v == "not run" for v in manifest["skipped_factors"].values())


def test_mismatched_protocol_variant_is_withheld(tmp_path):
    build_tree(tmp_path)
    _w(tmp_path / "protocol_s1.seed2.io.json",
       proto_payload(0.66, {"0.06": 0.66}, calib=(2,), calibrate_targets=False))
    summary = _summarise(tmp_path)
    proc, manifest = _figures(summary, tmp_path / "figures")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "protocol" not in manifest["figures"]
    assert "mismatch" in manifest["skipped_factors"]["protocol"]


def test_missing_summary_fails_loudly(tmp_path):
    proc, manifest = _figures(tmp_path / "summary.json", tmp_path / "figures")
    assert proc.returncode == 2
    assert manifest is None
