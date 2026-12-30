#!/usr/bin/env python
"""Run a training script with each window's tensors kept in memory.

    python scripts/run_cached.py scripts/04_train_cnn.py --subjects 1 ...

The datasets rebuild every window on every epoch, although the result never
changes: with all sensors, that resampling is most of a CNN epoch. The tensors
are identical either way, so the trained models are too.
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sie import pipeline                                    # noqa: E402


def keep(dataset):
    build = dataset.__getitem__

    def getitem(self, index):
        if len(self) > 8000:            # test set: read once, so not worth the RAM
            return build(self, index)
        kept = self.__dict__.setdefault("_kept", {})
        if index not in kept:
            kept[index] = build(self, index)
        return kept[index]

    dataset.__getitem__ = getitem


keep(pipeline.CommonRateDataset)
keep(pipeline.TickGridDataset)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
