"""Generated config variants must not drift from the file they were made from.

configs/data_multisubject.yaml exists so that the leave-one-subject-out stage
never depends on someone remembering to flip normalisation.per_subject on the
university machine. configs/encoders_f4.yaml is the pre-registered SNN config
(VALIDATION.md section 2 rule 6). Each is the base file plus exactly one
change; anything else that differs is a silent protocol change.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_multisubject_data_config_differs_only_in_per_subject():
    base, multi = _load("data.yaml"), _load("data_multisubject.yaml")
    assert base["normalisation"]["per_subject"] is False
    assert multi["normalisation"]["per_subject"] is True
    multi["normalisation"]["per_subject"] = False
    assert multi == base


def test_f4_encoder_config_differs_only_in_n_fields():
    base, f4 = _load("encoders.yaml"), _load("encoders_f4.yaml")
    assert f4["rate"]["n_fields"] == 4
    assert base["rate"]["n_fields"] != 4
    f4["rate"]["n_fields"] = base["rate"]["n_fields"]
    assert f4 == base
