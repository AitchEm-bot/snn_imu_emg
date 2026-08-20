"""Training must survive the machine dying.

These exist for a specific scenario, not in the abstract. The full-budget runs
this project needs are 30-70 hours on a borrowed machine with a hard deadline.
Before this, `fit()` held the best model in a local variable and only wrote it to
disk after returning -- so a reboot at hour 50 of a 65-hour run destroyed all 50
hours, leaving nothing to resume from and nothing to report.

The property under test is not "a file appears". It is that a run interrupted and
resumed lands in the same place as a run that was never interrupted, and that it
does not silently repeat epochs it already paid for.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.train.loops import fit                              # noqa: E402

N_DOF = 18


class TinyRegressor(nn.Module):
    """Stands in for the SNN. The checkpoint logic is model-agnostic and the SNN
    is a 222-tick loop -- testing against it would make this suite minutes long."""

    def __init__(self, n_in: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 32), nn.ReLU(), nn.Linear(32, N_DOF))

    def forward(self, x, *_):
        return self.net(x)


def _loader(n: int = 64, n_in: int = 8, seed: int = 0):
    g = np.random.default_rng(seed)
    x = g.normal(size=(n, n_in)).astype(np.float32)
    w = g.normal(size=(n_in, N_DOF)).astype(np.float32)
    y = (x @ w + 0.01 * g.normal(size=(n, N_DOF))).astype(np.float32)
    batches = []
    for i in range(0, n, 16):
        batches.append((torch.from_numpy(x[i:i + 16]),
                        torch.from_numpy(y[i:i + 16]), None))
    return batches


def _cfg(epochs: int, seed: int = 7) -> dict:
    return {"train": {"epochs": epochs, "seed": seed, "lr": 0.01,
                      "optimizer": "adam", "early_stopping_patience": 99}}


def _fresh(seed: int = 7) -> TinyRegressor:
    torch.manual_seed(seed)
    return TinyRegressor()


def _weights(model) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()])


# --------------------------------------------------------------------------

def test_checkpoint_is_written_every_epoch(tmp_path):
    ckpt = tmp_path / "run.ckpt"
    fit(_fresh(), _loader(), _loader(seed=1), _cfg(3), checkpoint_path=ckpt)

    assert ckpt.exists(), "no checkpoint means a crash costs the whole run"
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert state["epoch"] == 2, "the checkpoint must know how far the run got"
    for key in ("model_state", "optimiser_state", "best_state", "best_score",
                "bad_epochs", "history", "torch_rng_state", "numpy_rng_state"):
        assert key in state, f"{key} missing -- resume would not be faithful"


def test_resume_continues_rather_than_restarting(tmp_path):
    """The count that matters: a resumed run must not re-run finished epochs."""
    ckpt = tmp_path / "run.ckpt"
    _, first = fit(_fresh(), _loader(), _loader(seed=1), _cfg(2), checkpoint_path=ckpt)
    assert len(first["history"]) == 2

    _, second = fit(_fresh(), _loader(), _loader(seed=1), _cfg(5), checkpoint_path=ckpt)
    assert len(second["history"]) == 5, "history must span all 5 epochs, not restart"
    assert [h["epoch"] for h in second["history"]] == [0, 1, 2, 3, 4]


def test_interrupted_then_resumed_matches_an_uninterrupted_run(tmp_path):
    """The whole point. Interrupting must not change the experiment."""
    straight, _ = fit(_fresh(), _loader(), _loader(seed=1), _cfg(4))

    ckpt = tmp_path / "run.ckpt"
    fit(_fresh(), _loader(), _loader(seed=1), _cfg(2), checkpoint_path=ckpt)   # "crash"
    resumed, _ = fit(_fresh(), _loader(), _loader(seed=1), _cfg(4),
                     checkpoint_path=ckpt)                                     # resume

    np.testing.assert_allclose(_weights(resumed), _weights(straight),
                               rtol=1e-5, atol=1e-6)


def test_no_resume_starts_over(tmp_path):
    ckpt = tmp_path / "run.ckpt"
    fit(_fresh(), _loader(), _loader(seed=1), _cfg(3), checkpoint_path=ckpt)
    _, again = fit(_fresh(), _loader(), _loader(seed=1), _cfg(3),
                   checkpoint_path=ckpt, resume=False)
    assert [h["epoch"] for h in again["history"]] == [0, 1, 2]


def test_completed_checkpoint_does_not_retrain(tmp_path):
    ckpt = tmp_path / "run.ckpt"
    fit(_fresh(), _loader(), _loader(seed=1), _cfg(3), checkpoint_path=ckpt)
    _, done = fit(_fresh(), _loader(), _loader(seed=1), _cfg(3), checkpoint_path=ckpt)
    assert done.get("resumed") is True
    assert len(done["history"]) == 3


def test_a_truncated_checkpoint_never_replaces_a_good_one(tmp_path):
    """Atomicity. The dangerous failure is dying mid-write and destroying the
    only copy of a 50-hour run, so the write must land or not exist at all."""
    ckpt = tmp_path / "run.ckpt"
    fit(_fresh(), _loader(), _loader(seed=1), _cfg(2), checkpoint_path=ckpt)
    good = ckpt.read_bytes()

    # A .tmp left behind by a killed process must not be picked up as state.
    (tmp_path / "run.ckpt.tmp").write_bytes(b"half a tensor")
    assert ckpt.read_bytes() == good
    torch.load(ckpt, map_location="cpu", weights_only=False)   # still loadable

    _, resumed = fit(_fresh(), _loader(), _loader(seed=1), _cfg(4),
                     checkpoint_path=ckpt)
    assert len(resumed["history"]) == 4


def test_fit_without_a_checkpoint_path_writes_nothing(tmp_path):
    """Checkpointing is opt-in; the ablation's own harness must stay unchanged
    for anyone who does not ask for it."""
    before = set(tmp_path.iterdir())
    fit(_fresh(), _loader(), _loader(seed=1), _cfg(2))
    assert set(tmp_path.iterdir()) == before
