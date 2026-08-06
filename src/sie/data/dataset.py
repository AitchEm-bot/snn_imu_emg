"""torch Dataset yielding per-modality tensors at native rates.

Collation cannot stack across modalities -- they have different lengths. The
batch is a dict of per-modality tensors, each [B, n_samples_m, n_channels_m].
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class MultiRateDb8Dataset(Dataset):
    """Windows in, per-modality spike trains out.

    Encoding happens HERE rather than being cached to disk, so a theta sweep costs
    a re-encode and not a re-window. Windowing a subject takes minutes; encoding
    takes seconds, and the sweep is over theta.
    """

    def __init__(self, windows, encoders=None, clock=None, n_ticks: int | None = None):
        self.windows = list(windows)
        self.encoders = encoders or {}
        self.clock = clock
        self.n_ticks = n_ticks
        if not self.windows:
            raise ValueError("empty window list")
        self.modalities = sorted(self.windows[0].inputs)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int):
        window = self.windows[index]

        if not self.encoders:
            # Raw mode: used by the CNN baseline and for encoder-free debugging.
            inputs = {m: torch.from_numpy(np.ascontiguousarray(a.T))
                      for m, a in window.inputs.items()}
        else:
            inputs = {}
            for modality, array in window.inputs.items():
                encoder = self.encoders.get(modality)
                if encoder is None:
                    inputs[modality] = torch.from_numpy(np.ascontiguousarray(array.T))
                    continue
                encoder.reset()
                train = encoder.encode(array)
                spikes = np.asarray(train.spikes, dtype=np.float32)
                if spikes.ndim != 2:
                    raise ValueError(
                        f"{modality} encoder returned shape {spikes.shape}; "
                        "expected [n_units, n_ticks]"
                    )
                inputs[modality] = torch.from_numpy(np.ascontiguousarray(spikes))

        return (inputs,
                torch.from_numpy(np.ascontiguousarray(window.target, dtype=np.float32)),
                int(window.label))


def multirate_collate(batch):
    """Dict-of-tensors collate: stack WITHIN modality, never across.

    Stacking across modalities is the bug this function exists to prevent -- the
    tensors have different lengths, so it either raises or, worse, broadcasts.
    """
    inputs, targets, labels = zip(*batch)
    modalities = inputs[0].keys()

    stacked = {}
    for modality in modalities:
        tensors = [item[modality] for item in inputs]
        lengths = {tuple(t.shape) for t in tensors}
        if len(lengths) > 1:
            raise ValueError(
                f"inconsistent shapes for {modality} within a batch: {lengths}. "
                "Windowing must produce a fixed sample count per modality."
            )
        stacked[modality] = torch.stack(tensors, dim=0)

    return stacked, torch.stack(targets, dim=0), torch.tensor(labels, dtype=torch.long)
