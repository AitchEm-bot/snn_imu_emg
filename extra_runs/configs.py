"""Data and training configs for the extra runs, all derived from configs/*.yaml."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from plan import AMPUTEES, ROOT

DATA = {"all": "configs/data.yaml", "emg": "configs/data_emg_only.yaml",
        "imu": "configs/data_imu_only.yaml", "imu8": "configs/data_imu_k8.yaml"}
LIVE_SENSORS = {11: 13, 12: 12}         # sensors that recorded anything (docs/ANOMALIES.md)


def data_config(key: str, person: int, extra: Path, *, multi: bool = False) -> Path:
    """The data config for a sensor set. ``multi`` = the per-person scaling that
    training on several people needs."""
    if key == "live":
        name = f"r3_s{person}"
    elif key.startswith("emg_"):
        name = f"r5_{key[4:]}"
    else:
        base = ROOT / DATA[key]
        if not multi:
            return base
        name = f"multi_{key}"
    return extra / "configs" / f"{name}.yaml"


def cnn_config(lr: float | None, extra: Path) -> Path:
    return ROOT / "configs/cnn_baseline.yaml" if lr is None else extra / "configs" / f"cnn_lr{lr}.yaml"


def write_all(extra: Path, cache: Path, lrs=()) -> None:
    """Write the derived configs once. r3/r4/r5 match scripts/run_extra.sh."""
    out = extra / "configs"
    out.mkdir(parents=True, exist_ok=True)
    text = (ROOT / DATA["all"]).read_text(encoding="utf-8")

    def write(name, edit, source=text):
        path = out / f"{name}.yaml"
        if path.exists():
            return
        cfg = yaml.safe_load(source)
        edit(cfg)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    def only(cfg, keep):
        for name, spec in cfg["modalities"].items():
            if spec["role"] == "input" and name not in keep:
                spec["role"] = "unused"

    def ridge(cfg, keep):
        only(cfg, keep)
        cfg["normalisation"]["calibrate_targets"] = False

    for m in ("acc", "gyro", "mag"):
        write(f"r5_{m}", lambda c: only(c, ("emg", m)))
    write("r4_all", lambda c: ridge(c, ("emg", "acc", "gyro", "mag")))
    write("r4_emg", lambda c: ridge(c, ("emg",)))
    write("multi_emg", lambda c: c["normalisation"].update(per_subject=True),
          (ROOT / DATA["emg"]).read_text(encoding="utf-8"))
    cnn = (ROOT / "configs/cnn_baseline.yaml").read_text(encoding="utf-8")
    for lr in lrs:
        write(f"cnn_lr{lr}", lambda c: c["train"].update(lr=lr), cnn)

    for person in AMPUTEES:
        files = [cache / f"S{person}_A{a}_native.npz" for a in (1, 2, 3)]
        if (out / f"r3_s{person}.yaml").exists() or not all(f.exists() for f in files):
            continue
        recs = [np.load(f) for f in files]
        live = {m: np.flatnonzero(np.any([r[f"array__{m}"].any(axis=0) for r in recs], axis=0)).tolist()
                for m in ("emg", "acc", "gyro", "mag")}
        n = LIVE_SENSORS[person]
        found = {m: len(c) for m, c in live.items()}
        if found != {"emg": n, "acc": 3 * n, "gyro": 3 * n, "mag": 3 * n}:
            raise ValueError(f"S{person}: unexpected live channels {found}")

        def channels(cfg):
            for m, cols in live.items():
                cfg["modalities"][m]["channels"] = cols
        write(f"r3_s{person}", channels)
