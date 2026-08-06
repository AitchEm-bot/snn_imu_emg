"""Conventional CNN comparator -- the "standard AI" in the research question.

It receives the resample_common view (all four streams upsampled to 1111 Hz,
160 channels, 222 samples per 200 ms window). That is not a handicap imposed on
it -- it is what a synchronous architecture is forced to do with mismatched
sensors, and the cost C1 claims the SNN avoids. A 74 Hz magnetometer upsampled to
1111 Hz contributes fifteen interpolated samples for every real one, and the
convolution pays for all sixteen.

Energy is only compared at matched mean R^2. See configs/cnn_baseline.yaml ->
capacity_matching and energy.yaml -> fairness.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Conv1dBaseline(nn.Module):
    """Conv blocks -> global average pool -> 18 outputs.

    ``width_multiplier`` scales all channel counts, for the capacity sweep that
    finds accuracy-matched operating points on both sides. Comparing energy at a
    single arbitrary capacity would let either architecture win by being bigger.
    """

    def __init__(self, cfg: dict, width_multiplier: float = 1.0) -> None:
        super().__init__()
        model_cfg = cfg.get("model", cfg)
        in_channels = int(model_cfg.get("input_channels", 160))
        channels = [max(1, int(round(c * width_multiplier)))
                    for c in model_cfg.get("channels", [64, 128, 128, 256])]
        kernel = int(model_cfg.get("kernel_size", 5))
        stride = int(model_cfg.get("stride", 2))
        dropout = float(model_cfg.get("dropout", 0.1))
        n_outputs = int(model_cfg.get("outputs", 18))

        blocks = []
        previous = in_channels
        for width in channels:
            blocks += [
                nn.Conv1d(previous, width, kernel_size=kernel, stride=stride,
                          padding=kernel // 2, bias=False),
                nn.BatchNorm1d(width),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            previous = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(previous, n_outputs)

        self.in_channels = in_channels
        self.channels = channels
        self.kernel_size = kernel
        self.stride = stride
        self.width_multiplier = float(width_multiplier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` [B, channels, samples] -> [B, 18]."""
        return self.head(self.pool(self.features(x)).squeeze(-1))

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
