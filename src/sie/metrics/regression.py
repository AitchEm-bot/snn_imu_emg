"""Regression metrics for 18-DOF finger kinematics.

MEAN R^2 ACROSS DOFs IS THE HEADLINE, and it is reported per-DOF as well. The
CyberGlove channels are not equally active: several distal joints barely move
during the DB8 protocol, so their variance is tiny and R^2 on them is unstable --
a near-zero denominator makes the ratio swing wildly on almost no real error.
Averaging that in silently, without showing the spread, produces a headline number
driven by the least informative channels.
"""
from __future__ import annotations

import numpy as np

# Below this fraction of the mean DOF variance, R^2 is numerically unstable and
# is reported separately rather than averaged in.
LOW_VARIANCE_FRACTION = 0.01


def r2_per_dof(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """R^2 for each output dimension. NaN where the target has no variance."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = ((y_true - y_pred) ** 2).sum(axis=0)
    total = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, 1.0 - residual / total, np.nan)


def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Mean R^2 plus the diagnostics that make it interpretable."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    r2 = r2_per_dof(y_true, y_pred)
    variance = y_true.var(axis=0)
    active = variance > LOW_VARIANCE_FRACTION * variance.mean() if variance.mean() > 0 \
        else np.ones_like(variance, dtype=bool)

    rmse = np.sqrt(((y_true - y_pred) ** 2).mean(axis=0))
    mae = np.abs(y_true - y_pred).mean(axis=0)

    return {
        "mean_r2": float(np.nanmean(r2)),
        # The number to quote. Restricted to DOFs that actually move.
        "mean_r2_active_dofs": float(np.nanmean(r2[active])) if active.any() else float("nan"),
        "n_active_dofs": int(active.sum()),
        "n_dofs": int(len(r2)),
        "r2_per_dof": r2.tolist(),
        "worst_dof_r2": float(np.nanmin(r2)),
        "best_dof_r2": float(np.nanmax(r2)),
        "rmse_mean": float(rmse.mean()),
        "mae_mean": float(mae.mean()),
        "target_variance_per_dof": variance.tolist(),
    }


def accuracy_gap(report_a: dict, report_b: dict, key: str = "mean_r2_active_dofs") -> float:
    """Absolute difference in mean R^2 between two models.

    energy.yaml -> fairness.max_r2_gap uses this. Comparing energy between models
    of different accuracy is comparing nothing at all: any architecture can be made
    cheaper by being worse.
    """
    return abs(float(report_a[key]) - float(report_b[key]))
