"""SLAYER training entry point for the multi-rate SNN.

Device defaults to CPU (``configs/snn.yaml -> train.device``). The Lava simulation
is CPU-only regardless; the GPU would only ever accelerate this training step.
Opt in with ``--device cuda``.
"""

from __future__ import annotations


def main(cfg_path: str = "configs/snn.yaml", device: str | None = None):
    """TODO: build encoders (fit on TRAINING data only) -> clock -> MultiRateSNN -> fit().

    The encoder-fitting order matters. Calibrating a delta threshold or a
    receptive-field range on anything but the training split leaks the test
    distribution into the spike rate, and therefore into the energy number --
    a quiet way to manufacture an energy advantage that will not replicate.
    """
    raise NotImplementedError
