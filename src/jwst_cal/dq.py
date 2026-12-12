"""Utilities for JWST data-quality flags."""

import numpy as np


def dq_bitmask(flags, definitions):
    """Combine named DQ flags into a bitmask.

    Parameters
    ----------
    flags : str or iterable of str
        Names of DQ flags to combine.
    definitions : mapping
        Mapping of DQ flag names to integer bit values.

    Returns
    -------
    numpy.uint32
        Combined DQ bitmask.
    """
    if isinstance(flags, str):
        flags = (flags,)

    bitmask = 0

    for flag in flags:
        try:
            bitmask |= definitions[flag]
        except KeyError as exc:
            raise ValueError(f"Unknown DQ flag: {flag!r}") from exc

    return np.uint32(bitmask)
