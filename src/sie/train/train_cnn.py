"""CNN baseline training. Same loops, same schedule, same early stopping."""

from __future__ import annotations


def main(cfg_path: str = "configs/cnn_baseline.yaml", device: str | None = None):
    """TODO: resample_common view -> Conv1dBaseline -> fit().

    When ``capacity_matching.enabled``, sweep ``width_multipliers`` and keep every
    operating point. The Pareto frontier is the fallback result whenever the
    fairness gate refuses to emit a single headline ratio, and it is a more
    informative figure than the ratio anyway.
    """
    raise NotImplementedError
