"""Detector pixel integration on an order-specific wavelength grid."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _pixel_integration_weights(
    wavelength_grid: ArrayLike, lower: ArrayLike, upper: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.intp]]:
    """Integrate linear nodal basis functions over active detector pixels.

    Parameters
    ----------
    wavelength_grid : array_like
        Increasing finite order grid of at least two wavelength nodes.
    lower, upper : array_like
        Matching 1D arrays of finite, fully covered pixel edges in grid units.
        Pixel order is preserved. Exclude masked pixels before calling.

    Returns
    -------
    weights : ndarray of float64
        Integrated basis coefficients in wavelength units, grouped by pixel.
    indices : ndarray of intp
        Corresponding zero-based order-local node indices.
    indptr : ndarray of intp
        Pixel i occupies positions indptr[i] through indptr[i + 1] - 1.

    Raises
    ------
    ValueError
        For invalid geometry, incomplete coverage or unrepresentable weights.
    """
    arrays = tuple(np.asarray(a) for a in (wavelength_grid, lower, upper))
    if any(a.ndim != 1 or a.dtype.kind not in "iuf" for a in arrays):
        raise ValueError("Grid and edges must be real one-dimensional arrays.")
    x, left, right = (a.astype(np.float64, copy=False) for a in arrays)
    if not all(np.isfinite(a).all() for a in (x, left, right)):
        raise ValueError("Grid and pixel edges must be finite.")
    with np.errstate(over="ignore", under="ignore"):
        steps = np.diff(x)
        widths = right - left if left.shape == right.shape else None
        if x.size < 2 or not np.isfinite(steps).all() or np.any(steps * 0.5 <= 0):
            raise ValueError(
                "Expected increasing grid with finite positive half-steps."
            )
    if widths is None or not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("Each pixel needs paired edges with finite positive width.")
    if np.any(left < x[0]) or np.any(right > x[-1]):
        raise ValueError("Every active pixel must be fully covered by the order grid.")

    # On exact endpoints include only intervals with positive overlap.
    first = np.searchsorted(x, left, side="right") - 1
    last = np.searchsorted(x, right, side="left")
    counts = last - first + 1
    indptr = np.empty(left.size + 1, dtype=np.intp)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = np.arange(indptr[-1]) + np.repeat(first - indptr[:-1], counts)

    # Each segment contributes to consecutive nodes. Adjacent segments
    # share one node, while adjacent pixels have disjoint output positions.
    rows = np.repeat(np.arange(left.size), counts - 1)
    pos = np.arange(rows.size) + rows
    j = indices[pos]
    a = np.maximum(left[rows], x[j])
    b = np.minimum(right[rows], x[j + 1])
    h = steps[j]
    length = b - a
    weights = np.zeros(indices.size, dtype=np.float64)
    # Evaluate both basis functions directly to avoid cancellation near nodes.
    with np.errstate(under="ignore"):
        weights[pos] = length * (0.5 * ((x[j + 1] - a) / h + (x[j + 1] - b) / h))
        weights[pos + 1] += length * (0.5 * ((a - x[j]) / h + (b - x[j]) / h))
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Positive integration coefficients must be representable.")
    return weights, indices, indptr
