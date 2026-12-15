"""Spectral convolution on a common wavelength grid."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_array


def _index(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError("Grid indices and half_width must be integers.")
    return int(value)


def convolution_weights(
    wavelength_grid: ArrayLike,
    half_width: int,
    *,
    bounds: tuple[int, int] | None = None,
) -> NDArray[np.float64]:
    """Compute compact trapezoidal weights for spectral convolution.

    Parameters
    ----------
    wavelength_grid : array_like
        Finite, strictly increasing real wavelength nodes, length N >= 2.
    half_width : int
        Number of grid intervals on either side of a center, from 1 to N - 1.
    bounds : tuple of int, optional
        Half-open range (a, b) of output centers. Defaults to (0, N).
        Input intervals outside these bounds still contribute.

    Returns
    -------
    ndarray of float64
        Unnormalized weights in wavelength units, shape (2 * half_width + 1, b - a).
        Entry [half_width + r, i] weights input node a + i + r.
        Positions beyond the input grid have zero weight.

    Raises
    ------
    TypeError
        If a grid index or half-width is not an integer.
    ValueError
        If the grid, half-width, bounds or interval weights are invalid.
    """
    _, half_steps, a, b = _validate_grid_bounds(wavelength_grid, bounds)
    h = _index(half_width)
    if not 1 <= h <= half_steps.size:
        raise ValueError("half_width must be between 1 and N - 1.")
    return _weights(half_steps, h, a, b)


def _validate_grid_bounds(
    wavelength_grid: ArrayLike, bounds: tuple[int, int] | None
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int]:
    grid = np.asarray(wavelength_grid)
    if grid.ndim != 1 or grid.size < 2 or grid.dtype.kind not in "iuf":
        raise ValueError("Expected a real 1D grid with at least two nodes.")
    grid = grid.astype(np.float64, copy=False)
    if not np.isfinite(grid).all():
        raise ValueError("Wavelengths must be finite.")

    if bounds is None:
        a, b = 0, grid.size
    else:
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("Expected a pair of output bounds.")
        a, b = map(_index, bounds)
        if not 0 <= a < b <= grid.size:
            raise ValueError("Output bounds must satisfy 0 <= a < b <= N.")

    with np.errstate(over="ignore", under="ignore"):
        half_steps = 0.5 * np.diff(grid)
    if not np.isfinite(half_steps).all() or np.any(half_steps <= 0):
        raise ValueError("Grid must increase with finite, positive half-intervals.")

    return grid, half_steps, a, b


def _weights(
    half_steps: NDArray[np.float64], h: int, a: int, b: int
) -> NDArray[np.float64]:
    # Padding removes intervals beyond the grid without repeating edge samples.
    padded = np.pad(half_steps, h)
    intervals = np.lib.stride_tricks.sliding_window_view(padded, 2 * h)[a:b].T
    weights = np.zeros((2 * h + 1, b - a), dtype=np.float64)
    weights[:-1] += intervals
    weights[1:] += intervals
    return weights


def discretize_kernel(
    wavelength_grid: ArrayLike,
    kernel: Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike],
    *,
    bounds: tuple[int, int] | None = None,
    threshold: float = 1e-5,
) -> NDArray[np.float64]:
    """Sample a spectral response and apply trapezoidal wavelength weights.

    Parameters
    ----------
    wavelength_grid : array_like
        Finite, strictly increasing real wavelength nodes, length N >= 2.
    kernel : callable
        Evaluate paired 1D arrays (input wavelength, output center). Return
        one finite nonnegative real amplitude per pair. Treat inputs as read-only.
    bounds : tuple of int, optional
        Half-open output center indices (a, b), defaulting to (0, N).
    threshold : float, optional
        Positive finite absolute amplitude cutoff for wings only. Equality
        retains the sample. The center is never thresholded.

    Returns
    -------
    ndarray of float64
        Unnormalized weights of shape (2*h + 1, b - a). Row h + r
        corresponds to input offset r relative to each output center.
        Units are response amplitude times wavelength.

    Raises
    ------
    TypeError
        If kernel is not callable or a bound is not an integer.
    ValueError
        If inputs or responses are invalid, no wing survives anywhere,
        or a center has no finite positive integrated response.

    Notes
    -----
    Stop at the first offset where both wings fall below threshold across
    all requested centers, or after max(b - 1, N - 1 - a) offsets.
    Disconnected lobes beyond a completely empty offset are omitted.
    The shared half-width h determines the quadrature endpoints, so
    changing bounds can change the weights for a retained center.
    """
    grid, half_steps, a, b = _validate_grid_bounds(wavelength_grid, bounds)
    if not callable(kernel):
        raise TypeError("kernel must be callable.")
    cutoff = np.asarray(threshold)
    if cutoff.ndim or cutoff.dtype.kind not in "iuf":
        raise ValueError("threshold must be a real scalar.")
    threshold = float(cutoff)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive.")

    def sample(offset: int) -> NDArray[np.float64]:
        # Intersect the output centers with the shifted input domain.
        start = max(a, -offset)
        stop = min(b, grid.size - offset)
        row = np.zeros(b - a)
        if start >= stop:
            return row
        centers = grid[start:stop]
        values = np.asarray(kernel(grid[start + offset : stop + offset], centers))
        if values.shape != centers.shape or values.dtype.kind not in "iuf":
            raise ValueError("Expected one real kernel amplitude per wavelength pair.")
        values = values.astype(np.float64, copy=False)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Kernel amplitudes must be finite and nonnegative.")
        row[start - a : stop - a] = values
        if offset:
            row[row < threshold] = 0
        return row

    center = sample(0)
    left, right = [], []
    for distance in range(1, max(b - 1, grid.size - 1 - a) + 1):
        lower, upper = sample(-distance), sample(distance)
        if not lower.any() and not upper.any():
            break
        left.append(lower)
        right.append(upper)

    if not left:
        raise ValueError("No resolved kernel wings at this sampling and threshold.")
    weights = _weights(half_steps, len(left), a, b)
    with np.errstate(over="ignore", under="ignore"):
        for row, response in zip(
            weights, [*reversed(left), center, *right], strict=True
        ):
            row *= response
        mass = weights.sum(axis=0)
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("Each center must have finite positive integrated response.")
    return weights


def convolution_matrix(
    wavelength_grid: ArrayLike,
    kernel: Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike]
    | ArrayLike
    | None = None,
    *,
    bounds: tuple[int, int] | None = None,
    threshold: float = 1e-5,
) -> csr_array:
    """Build a row-normalized spectral convolution operator.

    Parameters
    ----------
    wavelength_grid : array_like
        N finite strictly increasing real wavelengths.
    kernel : callable, array_like or None, optional
        A paired response as in discretize_kernel, or already integrated
        weights of shape (2*h + 1, b - a). Entry [h + r, i] weights input
        a + i + r. None selects the output centers without convolution.
    bounds : tuple of int, optional
        Half-open output range (a, b), defaulting to (0, N).
    threshold : float, optional
        Absolute wing cutoff used only for callable responses.

    Returns
    -------
    scipy.sparse.csr_array
        Dimensionless float64 operator of shape (b - a, N). Multiply by
        a spectrum on the full grid to obtain the convolved samples.

    Raises
    ------
    ValueError
        If the grid, bounds, response or compact shape is invalid, or any
        output lacks finite positive mass after excluding off-grid entries.
    TypeError
        If a bound is not an integer.

    Notes
    -----
    Normalization preserves constant spectra. It does not in general
    preserve the wavelength integral of an arbitrary spectrum.
    """
    if callable(kernel):
        weights = discretize_kernel(
            wavelength_grid, kernel, bounds=bounds, threshold=threshold
        )
        n = np.size(wavelength_grid)
        a = 0 if bounds is None else int(bounds[0])
        m = weights.shape[1]
    else:
        grid, _, a, b = _validate_grid_bounds(wavelength_grid, bounds)
        n, m = grid.size, b - a
        if kernel is None:
            dtype = _index_dtype(n, m)
            return csr_array(
                (
                    np.ones(m),
                    np.arange(a, b, dtype=dtype),
                    np.arange(m + 1, dtype=dtype),
                ),
                shape=(m, n),
            )
        weights = np.asarray(kernel)
        if weights.ndim != 2 or weights.shape[0] % 2 != 1 or weights.shape[1] != m:
            raise ValueError("Expected compact weights of shape (2*h + 1, b - a).")
        if weights.dtype.kind not in "iuf":
            raise ValueError("Compact weights must be real.")
        weights = weights.astype(np.float64, order="C", copy=True)
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Compact weights must be finite and nonnegative.")

    # Offset r maps output i to input a + i + r. Discard entirely
    # off-grid diagonals before clipping the partially supported ones.
    h = weights.shape[0] // 2
    low = max(-h, 1 - a - m)
    high = min(h, n - 1 - a)
    weights = weights[h + low : h + high + 1]
    mass = np.zeros(m)
    with np.errstate(over="ignore"):
        for r, band in enumerate(weights, start=low):
            if a + r < 0:
                band[: -(a + r)] = 0
            if a + m + r > n:
                band[n - a - r :] = 0
            mass += band
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("Each output must have finite positive in-grid mass.")
    weights /= mass

    # Reading offsets in ascending order yields sorted CSR columns directly.
    present = weights.T != 0
    counts = np.count_nonzero(present, axis=1)
    dtype = _index_dtype(n, int(counts.sum()))
    indptr = np.empty(m + 1, dtype=dtype)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    data = weights.T[present]
    # Only valid offsets survive the mask, so the sums fit the chosen dtype.
    offsets = np.arange(low, high + 1, dtype=dtype)
    indices = np.broadcast_to(offsets, present.shape)[present]
    indices += np.repeat(np.arange(a, a + m, dtype=dtype), counts)
    return csr_array((data, indices, indptr), shape=(m, n))


def _index_dtype(n_columns: int, nnz: int) -> type[np.int32] | type[np.int64]:
    """Choose a signed CSR index type covering shape and final row pointer."""
    return np.int32 if max(n_columns, nnz) <= np.iinfo(np.int32).max else np.int64
