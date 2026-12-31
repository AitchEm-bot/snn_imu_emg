"""The list of extra runs. Every other file in this folder reads it from here.

One Arm is one row of the plan: a network, a sensor set, one or more widths and a
training recipe, trained for each person and seed. README.md explains why each
arm exists. Where an arm matches one in notebooks/colab_extra_runs_fixed.ipynb it
uses the same folder name under results/uni/extra, so runs that notebook has
already finished are picked up instead of being repeated.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEOPLE = tuple(range(1, 13))
AMPUTEES = (11, 12)
SEEDS = (20260801, 20260802, 20260803)
ONE = SEEDS[:1]
ENCODERS = "configs/encoders_f4.yaml"
SMALL = (0.03, 0.06, 0.1, 0.125, 0.15)
SNN_WIDTHS = (0.06, 0.1, 0.125, 0.15, 0.25, 0.5)
# Priority order: if a session dies, what is finished is what matters most.
STAGES = ("core", "ridge", "budget", "sensors", "recipe", "twelve", "transfer", "longer", "error")


@dataclass(frozen=True)
class Arm:
    stage: str
    tree: str                       # folder under results/uni/extra
    net: str                        # cnn | snn
    data: str                       # key of configs.DATA
    widths: tuple                   # an SNN arm has exactly one
    epochs: int = 60
    seeds: tuple = SEEDS
    people: tuple = PEOPLE
    lr: float | None = None         # None = the original learning rate
    windows: int = 8000             # training windows per person
    transfer: bool = False          # train on the other eleven people


def _snn(stage, stem, data, widths, **kw):
    return [Arm(stage, f"{stem}_w{w}", "snn", data, (w,), **kw) for w in widths]


ARMS = [
    # repeats of runs that already exist, to check the faster code against them;
    # first, so a problem shows in the first hour
    *_snn("core", "check_snn_emg", "emg", (1.0,)),
    *_snn("core", "check_snn_all", "all", (0.25,)),
    Arm("core", "check_cnn_emg", "cnn", "emg", (0.25, 0.5), seeds=ONE),
    # core: both networks, 60 epochs each, every width, sEMG alone and all sensors
    Arm("core", "r1_emg", "cnn", "emg", (0.25, 0.5)),
    Arm("core", "r1_emg_more", "cnn", "emg", SMALL + (1.0,)),
    Arm("core", "r1_all", "cnn", "all", (0.25, 0.5, 1.0)),
    Arm("core", "r1_all_more", "cnn", "all", SMALL),
    *_snn("core", "r2_snn", "emg", SNN_WIDTHS),
    # budget: is either network still improving when training stops at 60 epochs?
    Arm("budget", "cnn150_emg", "cnn", "emg", SMALL + (0.25, 0.5, 1.0), epochs=150),
    Arm("budget", "cnn150_all", "cnn", "all", (0.25, 0.5, 1.0), epochs=150),
    *_snn("budget", "snn150_emg", "emg", SNN_WIDTHS, epochs=150),
    *_snn("budget", "snn150_all", "all", (0.125, 0.25), epochs=150),
    # sensors: which motion sensor helps or hurts, at the 60-epoch budget
    *[Arm("sensors", f"r5_60_{m}", "cnn", f"emg_{m}", (0.25, 0.5)) for m in ("acc", "gyro", "mag")],
    Arm("sensors", "imu_60", "cnn", "imu", (0.06, 0.25, 0.5)),
    Arm("sensors", "imu8_60", "cnn", "imu8", (0.06, 0.25, 0.5)),
    Arm("sensors", "r3_cnn_60", "cnn", "live", (0.06, 0.5), people=AMPUTEES),
    Arm("sensors", "r3_snn", "snn", "live", (1.0,), people=AMPUTEES),
    Arm("sensors", "r3_snn_w0.25", "snn", "live", (0.25,), people=AMPUTEES),
    # recipe: learning rate and amount of training data, for both networks
    *[Arm("recipe", f"cnn_lr{lr}_{d}", "cnn", d, (0.5,), seeds=ONE, lr=lr)
      for lr in (0.0003, 0.003) for d in ("emg", "all")],
    *[Arm("recipe", f"snn_lr{lr}_emg_w0.25", "snn", "emg", (0.25,), seeds=ONE, lr=lr)
      for lr in (0.001, 0.01)],
    Arm("recipe", "cnn_32k_emg", "cnn", "emg", (0.5,), windows=32000),
    Arm("recipe", "snn_32k_emg_w0.25", "snn", "emg", (0.25,), windows=32000),
    # twelve: the rest of the original 12-epoch CNN table
    Arm("twelve", "r2_cnn_w1.0", "cnn", "emg", (1.0,), epochs=12),
    *[Arm("twelve", f"r5_{m}", "cnn", f"emg_{m}", (0.25,), epochs=12) for m in ("acc", "gyro", "mag")],
    Arm("twelve", "r3_cnn", "cnn", "live", (0.06, 0.5), epochs=12, people=AMPUTEES),
    # transfer: train on eleven people, test on the twelfth, sEMG alone
    Arm("transfer", "cnn_transfer_emg", "cnn", "emg", (0.5,), seeds=ONE, windows=32000, transfer=True),
    Arm("transfer", "snn_transfer_emg_w0.25", "snn", "emg", (0.25,), seeds=ONE, windows=32000, transfer=True),
    # longer: the all-sensor widths that "budget" left out, so both tables have every width
    Arm("longer", "cnn150_all_more", "cnn", "all", SMALL, epochs=150),
    *_snn("longer", "snn150_all", "all", (0.06, 0.1, 0.15, 0.5), epochs=150),
]


def n_models(arm: Arm) -> int:
    return len(arm.widths) * len(arm.seeds) * len(arm.people)


if __name__ == "__main__":
    for stage in STAGES:
        rows = [a for a in ARMS if a.stage == stage]
        if rows:
            print(f"{stage:<9} CNN {sum(n_models(a) for a in rows if a.net == 'cnn'):>5}   "
                  f"SNN {sum(n_models(a) for a in rows if a.net == 'snn'):>5}")
    print(f"{'total':<9} CNN {sum(n_models(a) for a in ARMS if a.net == 'cnn'):>5}   "
          f"SNN {sum(n_models(a) for a in ARMS if a.net == 'snn'):>5}   + 24 ridge fits")
