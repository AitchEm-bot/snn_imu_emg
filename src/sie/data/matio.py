"""Read NinaPro DB8 ``.mat`` files and validate them against the expected schema.

DB8 files are large enough that MATLAB may have written them as either v7
(zlib-compressed, readable by ``scipy.io.loadmat``) or v7.3 (HDF5, requiring
``h5py``). Which one is used is not documented, so both are handled: scipy first,
h5py on failure.

Note the v7.3 transpose trap -- HDF5-backed MATLAB files store arrays in Fortran
order, so h5py returns them transposed relative to scipy. ``_from_h5py`` corrects
this so both paths return ``[n_samples, n_channels]``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Expected column counts. ARCHITECTURE.md section 2.1.
EXPECTED_COLUMNS = {
    "emg": 16,
    "acc": 48,
    "gyro": 48,
    "mag": 48,
    "glove": 18,
    "stimulus": 1,
    "restimulus": 1,
    "repetition": 1,
    "rerepetition": 1,
}

SHIPPED_RATE_HZ = 2000  # every channel is upsampled to this in the distributed files


@dataclass
class Db8Recording:
    """One DB8 acquisition, all channels still at the shipped 2 kHz rate."""

    subject: int
    acquisition: int
    arrays: dict[str, np.ndarray]  # name -> [n_samples, n_channels]

    # Signal channels, in preference order, for establishing the recording length.
    LENGTH_REFERENCES = ("emg", "glove", "acc", "gyro", "mag")

    @property
    def n_samples(self) -> int:
        """Samples in the recording, from a SIGNAL channel.

        Not ``next(iter(arrays.values()))``. A DB8 .mat also carries scalar
        metadata -- subject, exercise -- stored as 1x1 arrays, and dict order puts
        one of them first. Reading the length from whatever iterates first gave
        n_samples = 1 and a duration of 0.0005 s, which produced zero windows from
        a four-minute recording: the failure surfaced as an empty dataset several
        modules downstream, with nothing pointing back here.
        """
        for name in self.LENGTH_REFERENCES:
            if name in self.arrays:
                return int(self.arrays[name].shape[0])
        # No known signal channel: fall back to the longest array, which is still
        # a signal rather than metadata, and say so.
        longest = max(self.arrays.items(), key=lambda kv: kv[1].shape[0])
        log.warning("no known signal channel; taking length from %r (%d samples)",
                    longest[0], longest[1].shape[0])
        return int(longest[1].shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_samples / SHIPPED_RATE_HZ

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]


def load_mat(path: Path, subject: int, acquisition: int) -> Db8Recording:
    """Load a DB8 ``.mat`` into a validated :class:`Db8Recording`."""
    path = Path(path)
    try:
        arrays = _from_scipy(path)
        log.debug("%s read via scipy (MATLAB v7)", path.name)
    except NotImplementedError:
        arrays = _from_h5py(path)
        log.debug("%s read via h5py (MATLAB v7.3)", path.name)

    arrays = {k.lower(): v for k, v in arrays.items()}
    validate(arrays, path.name)
    return Db8Recording(subject=subject, acquisition=acquisition, arrays=arrays)


def _from_scipy(path: Path) -> dict[str, np.ndarray]:
    from scipy.io import loadmat

    raw = loadmat(str(path), squeeze_me=False)
    return {
        k: np.atleast_2d(v)
        for k, v in raw.items()
        if not k.startswith("__") and isinstance(v, np.ndarray)
    }


def _from_h5py(path: Path) -> dict[str, np.ndarray]:
    import h5py

    out: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as fh:
        for key in fh:
            if key.startswith("#"):
                continue
            data = np.asarray(fh[key])
            # MATLAB v7.3 stores Fortran-order; h5py hands it back transposed.
            if data.ndim == 2:
                data = data.T
            out[key] = np.atleast_2d(data)
    return out


def validate(arrays: dict[str, np.ndarray], name: str = "<recording>") -> None:
    """Raise if the file does not match the documented DB8 schema.

    Fail loudly here rather than let a silently-misaligned channel propagate into
    the encoders, where it would look like a modelling problem.
    """
    missing = set(EXPECTED_COLUMNS) - set(arrays)
    if missing:
        raise ValueError(f"{name}: missing variables {sorted(missing)}")

    lengths = set()
    for key, expected_cols in EXPECTED_COLUMNS.items():
        arr = arrays[key]
        if arr.ndim != 2:
            raise ValueError(f"{name}: '{key}' has ndim {arr.ndim}, expected 2")
        if arr.shape[1] != expected_cols:
            raise ValueError(
                f"{name}: '{key}' has {arr.shape[1]} columns, expected {expected_cols}"
            )
        lengths.add(arr.shape[0])

    if len(lengths) != 1:
        raise ValueError(
            f"{name}: channels disagree on sample count {sorted(lengths)}. "
            "DB8 ships every channel synchronised at 2 kHz -- this file is malformed."
        )


def summarise(rec: Db8Recording) -> str:
    """One-line human summary, for the download/decimate logs."""
    labels = rec["restimulus"].astype(int).ravel()
    n_classes = len(np.unique(labels))
    reps = len(np.unique(rec["rerepetition"].astype(int).ravel())) - 1
    return (
        f"S{rec.subject}_A{rec.acquisition}: {rec.n_samples:,} samples "
        f"({rec.duration_s:.0f}s @ {SHIPPED_RATE_HZ} Hz), "
        f"{n_classes} classes, {reps} repetitions"
    )
