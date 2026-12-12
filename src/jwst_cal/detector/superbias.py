"""Bias estimation from detector ramps."""

import warnings
from typing import NamedTuple

import numpy as np

from .ramp import fit_ramp


class ResetLevelResult(NamedTuple):
    """Effective zero-time bias estimate and diagnostics."""

    bias: np.ndarray
    scatter: np.ndarray
    intercepts: np.ndarray
    slopes: np.ndarray
    n_valid: np.ndarray


def estimate_reset_level(data, group_times, mask=None, exclude_first_group=True):
    """Estimate the effective zero-time bias from detector ramps.

    Parameters
    ----------
    data : array_like
        Uncalibrated detector ramps with shape
        (nint, ngroup, ny, nx), in DN.
    group_times : array_like
        Effective group sampling times in seconds, relative
        to the desired zero-time reference.
    mask : array_like of bool, optional
        Exclusion mask broadcastable to the data shape.
        True indicates an excluded sample.
    exclude_first_group : bool, optional
        Exclude the first group from the linear fits.

    Returns
    -------
    ResetLevelResult
        Median intercept map, robust temporal scatter,
        individual intercepts, slopes, and valid group counts.

    Notes
    -----
    The bias map is a median of extrapolated linear-ramp
    intercepts, not a direct measurement of the physical
    reset voltage or a pipeline-equivalent superbias.

    The scatter measures integration-to-integration variation,
    not the uncertainty of the median bias estimate.
    """
    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError("data must have shape (nint, ngroup, ny, nx).")

    times = np.asarray(group_times, dtype=float)

    if times.shape != (data.shape[1],):
        raise ValueError("group_times must match the group dimension.")

    start = 1 if exclude_first_group else 0

    if data.shape[1] - start < 2:
        raise ValueError("At least two groups are required for fitting.")

    if mask is not None:
        mask = np.broadcast_to(
            np.asarray(mask, dtype=bool),
            data.shape,
        )[:, start:]

    fit = fit_ramp(data[:, start:], times[start:], mask=mask)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )

        bias = np.nanmedian(fit.intercept, axis=0)

        scatter = 1.4826022185 * np.nanmedian(
            np.abs(fit.intercept - bias[None, :, :]), axis=0
        )

    return ResetLevelResult(
        bias=bias,
        scatter=scatter,
        intercepts=fit.intercept,
        slopes=fit.slope,
        n_valid=fit.n_valid,
    )
