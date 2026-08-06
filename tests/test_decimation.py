"""Decimation must restore native rates without aliasing or drift.

Asserted:
  - output sample counts match round(duration * native_rate) for every modality
  - a synthetic tone below the target Nyquist survives decimation with its
    amplitude intact; one above it is ATTENUATED, not folded down into the
    passband. Naive slicing x[::k] passes the first check and fails this one,
    which is exactly why resample_poly is used.
  - label channels stay integer-valued and their transitions do not smear across
    movement boundaries
  - total duration is preserved across all five modalities to within one sample

TODO: implement.
"""
import pytest
