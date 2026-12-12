"""Linear ramp fitting for detector characterization."""

from typing import NamedTuple

import numpy as np


class RampFitResult(NamedTuple):
    """Results of a linear fit to detector ramps."""

    slope: np.ndarray
    intercept: np.ndarray
    n_valid: np.ndarray
    residuals: np.ndarray | None


def fit_ramp(data, group_times, mask=None, return_residuals=False):
    """Fit a straight line to each detector ramp using ordinary least squares.

    Parameters
    ----------
    data : array_like
        Detector ramps with shape (ngroup, ny, nx) or
        (nint, ngroup, ny, nx), in DN.
    group_times : array_like
        One-dimensional group sampling times in seconds.
    mask : array_like of bool, optional
        Exclusion mask broadcastable to the data shape.
        True indicates an excluded sample.
    return_residuals : bool, optional
        Whether to return observed-minus-fitted residuals.

    Returns
    -------
    RampFitResult
        Slope (DN/s), zero-time intercept (DN), valid sample
        count, and optional residuals (DN).

    Notes
    -----
    This routine performs unweighted ordinary least squares.
    It does not model correlated read noise, Poisson noise,
    cosmic-ray jumps, or detector nonlinearity.
    """
    data = np.asarray(data, dtype=np.float64)
    times = np.asarray(group_times, dtype=np.float64)

    if data.ndim not in (3, 4):
        raise ValueError("data must be a 3D or 4D array.")

    group_axis = data.ndim - 3
    ngroup = data.shape[group_axis]

    if times.shape != (ngroup,):
        raise ValueError("group_times must match the group dimension.")

    if not np.all(np.isfinite(times)):
        raise ValueError("group_times must contain finite values.")

    if np.unique(times).size != ngroup:
        raise ValueError("group_times must contain distinct values.")

    if mask is None:
        valid = np.isfinite(data)
    else:
        mask = np.asarray(mask, dtype=bool)
        valid = np.isfinite(data) & ~np.broadcast_to(mask, data.shape)

    # Broadcast group times to the ramp dimensions.
    time_shape = [1] * data.ndim
    time_shape[group_axis] = ngroup
    t = times.reshape(time_shape)

    n_valid = valid.sum(axis=group_axis)

    # Calculate per-pixel means over valid groups.
    safe_data = np.where(valid, data, 0.0)
    safe_times = np.where(valid, t, 0.0)

    sum_data = safe_data.sum(axis=group_axis)
    sum_times = safe_times.sum(axis=group_axis)

    mean_data = np.divide(
        sum_data, n_valid, out=np.zeros_like(sum_data), where=n_valid > 0
    )
    mean_times = np.divide(
        sum_times, n_valid, out=np.zeros_like(sum_times), where=n_valid > 0
    )

    # Center the data to improve numerical stability.
    dt = np.where(valid, t - np.expand_dims(mean_times, group_axis), 0.0)
    dy = np.where(valid, data - np.expand_dims(mean_data, group_axis), 0.0)

    numerator = np.sum(dt * dy, axis=group_axis)
    denominator = np.sum(dt * dt, axis=group_axis)

    slope = np.full_like(numerator, np.nan)
    intercept = np.full_like(numerator, np.nan)

    can_fit = (n_valid >= 2) & (denominator > 0)

    np.divide(numerator, denominator, out=slope, where=can_fit)

    intercept[can_fit] = mean_data[can_fit] - slope[can_fit] * mean_times[can_fit]

    residuals = None

    if return_residuals:
        fitted = (
            np.expand_dims(intercept, group_axis)
            + np.expand_dims(slope, group_axis) * t
        )
        residuals = np.where(valid, data - fitted, np.nan)

    return RampFitResult(
        slope=slope, intercept=intercept, n_valid=n_valid, residuals=residuals
    )
