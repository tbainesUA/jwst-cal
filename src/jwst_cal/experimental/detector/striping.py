"""
Experimental detection and correction of horizontal
striping artifacts in NIRISS detector ramps.

Status
------
Experimental. Methods have not been validated across
the full range of NIRISS detector observations.

The API and algorithms may change without notice.
"""

import numpy as np


def has_moving_stripe(
    data,
    threshold=10.0,
    min_integrations=3,
):
    """
    Quickly screen detector ramps for moving horizontal stripes.

    Parameters
    ----------
    data : ndarray
        Detector ramps with shape (nint, ngroup, ny, nx).
    threshold : float, optional
        Minimum positive row deviation in DN.
    min_integrations : int, optional
        Minimum number of integrations with candidate stripes.

    Returns
    -------
    bool
        True if candidate horizontal stripes are detected
        at different row positions across integrations.
    """
    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError("Expected data with shape (nint, ngroup, ny, nx)")

    # Original ramp axes: (nint, ngroup, ny, nx)
    INT_AXIS = 0
    GROUP_AXIS = 1
    ROW_AXIS = 2
    COL_AXIS = 3

    # Reduced profile axes: (nint, ny)
    PROFILE_INT_AXIS = 0
    PROFILE_ROW_AXIS = 1

    # Collapse groups and columns into row profiles
    # Shape: (nint, ny)
    profiles = np.nanmedian(data, axis=(GROUP_AXIS, COL_AXIS))

    # Estimate the detector-fixed row structure
    # Shape: (ny,)
    reference = np.nanmedian(profiles, axis=PROFILE_INT_AXIS)

    # Subtract the temporal reference
    residual = profiles - reference

    # Remove integration-wide offsets
    residual -= np.nanmedian(residual, axis=PROFILE_ROW_AXIS, keepdims=True)

    # Identify rows with significant positive deviations
    candidates = residual > threshold

    # Require at least two adjacent candidate rows
    # Shape: (nint, ny - 1)
    adjacent = candidates[:, :-1] & candidates[:, 1:]

    # Identify integrations containing candidate stripes
    present = np.any(adjacent, axis=PROFILE_ROW_AXIS)

    if np.count_nonzero(present) < min_integrations:
        return False

    # Determine candidate stripe positions
    positions = np.argmax(adjacent[present], axis=PROFILE_ROW_AXIS)

    # Require stripe positions to change between integrations
    return bool(np.unique(positions).size >= 2)
