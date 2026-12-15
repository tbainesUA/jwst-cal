"""Wavelength geometry and sampling operations for ATOCA."""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def oversample_grid(
    wavelength_grid: ArrayLike, factor: ArrayLike
) -> NDArray[np.float64]:
    """Subdivide the intervals of a wavelength grid.

    Parameters
    ----------
    wavelength_grid : array-like, shape (n_wavelengths,)
        Finite, strictly increasing wavelength grid.
    factor : int or array-like of int
        Number of equal subdivisions per interval. A scalar
        applies the same factor to every interval. An array
        must contain one factor per wavelength interval.

    Returns
    -------
    grid : ndarray, shape (1 + sum(factors),)
        Oversampled wavelength grid containing the original
        wavelength nodes and the inserted intermediate nodes.

    Raises
    ------
    ValueError
        If the wavelength grid or oversampling factors are invalid.

    Notes
    -----
    The input wavelength grid is not modified. Each interval
    is subdivided independently to avoid cumulative numerical
    drift across the wavelength grid.
    """
    wavelength = np.asarray(wavelength_grid, dtype=np.float64)

    if wavelength.ndim != 1 or wavelength.size < 2:
        raise ValueError(
            "Wavelength grid must be one-dimensional with at least two nodes."
        )

    if not np.all(np.isfinite(wavelength)):
        raise ValueError("Wavelength grid must contain only finite values.")

    spacing = np.diff(wavelength)

    if np.any(spacing <= 0):
        raise ValueError("Wavelength grid must be strictly increasing.")

    factors = np.asarray(factor)

    if not np.issubdtype(factors.dtype, np.integer):
        raise ValueError("Oversampling factors must be integers.")

    if factors.ndim == 0:
        factors = np.full(spacing.size, factors, dtype=np.intp)
    elif factors.shape != spacing.shape:
        raise ValueError("Provide one oversampling factor per wavelength interval.")

    if np.any(factors < 1):
        raise ValueError("Oversampling factors must be positive.")

    offsets = np.concatenate(([0], np.cumsum(factors)))
    interval_indices = np.repeat(np.arange(spacing.size), factors)

    subdivisions = np.arange(offsets[-1]) - np.repeat(offsets[:-1], factors)

    fractions = subdivisions / factors[interval_indices]

    grid = wavelength[interval_indices] + spacing[interval_indices] * fractions

    grid = np.append(grid, wavelength[-1])

    if np.any(np.diff(grid) <= 0):
        raise ValueError(
            "Oversampling exceeds the floating-point resolution of the grid."
        )

    return grid


def pixel_wavelength_bounds(
    wavelength_map: ArrayLike,
    dispersion_axis: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate pixel wavelength boundaries along the dispersion axis.

    Parameters
    ----------
    wavelength_map : array-like, shape (ny, nx)
        Detector wavelength calibration evaluated at pixel centers.
        Nonfinite and nonpositive values are treated as invalid.
    dispersion_axis : {0, 1}, optional
        NumPy axis along which wavelength varies. Default is 1.

    Returns
    -------
    wavelength_lower : ndarray, shape (ny, nx)
        Lower wavelength boundary of each detector pixel.
    wavelength_upper : ndarray, shape (ny, nx)
        Upper wavelength boundary of each detector pixel.

    Raises
    ------
    ValueError
        If the wavelength map is not two-dimensional, the dispersion
        axis is invalid, or valid wavelengths are not strictly
        monotonic in a consistent direction.

    Notes
    -----
    Boundaries are estimated using piecewise-linear dispersion between
    valid wavelength samples. Finite differences account for detector
    pixel separation when calibration samples are missing.

    At the first and last valid pixels, the nearest dispersion slope
    is used for linear extrapolation.

    Invalid pixels and slices containing fewer than two valid
    wavelengths have undefined boundaries, represented by NaN.
    Wavelength units are inherited from the input map.
    """
    wavelength = np.asarray(wavelength_map, dtype=np.float64)

    if wavelength.ndim != 2:
        raise ValueError("Wavelength map must be two-dimensional.")

    if dispersion_axis not in (0, 1):
        raise ValueError("Dispersion axis must be 0 or 1.")

    wavelength = np.moveaxis(wavelength, dispersion_axis, -1)

    lower = np.full(wavelength.shape, np.nan)
    upper = np.full(wavelength.shape, np.nan)

    dispersion_direction = None

    for row_index, row in enumerate(wavelength):
        valid = np.isfinite(row) & (row > 0)
        pixel_indices = np.flatnonzero(valid)

        if pixel_indices.size < 2:
            continue

        centers = row[pixel_indices]

        slopes = np.diff(centers) / np.diff(pixel_indices)

        if np.all(slopes > 0):
            direction = 1
        elif np.all(slopes < 0):
            direction = -1
        else:
            raise ValueError(
                f"Wavelengths are not strictly monotonic in "
                f"dispersion slice {row_index}."
            )

        if dispersion_direction is None:
            dispersion_direction = direction
        elif direction != dispersion_direction:
            raise ValueError(f"Inconsistent dispersion direction in slice {row_index}.")

        left_slopes = np.r_[slopes[0], slopes]
        right_slopes = np.r_[slopes, slopes[-1]]

        left = centers - 0.5 * left_slopes
        right = centers + 0.5 * right_slopes

        lower[row_index, pixel_indices] = np.minimum(left, right)
        upper[row_index, pixel_indices] = np.maximum(left, right)

    return (
        np.moveaxis(lower, -1, dispersion_axis),
        np.moveaxis(upper, -1, dispersion_axis),
    )


def grid_from_trace(
    wavelength_trace: ArrayLike, factor: ArrayLike = 1
) -> NDArray[np.float64]:
    """Construct a wavelength grid from spectral trace pixel boundaries.

    Parameters
    ----------
    wavelength_trace : array-like, shape (n_pixels,)
        Finite, positive wavelength centers evaluated at consecutive
        detector pixels. Wavelengths must be strictly increasing or
        strictly decreasing.
    factor : int or array-like of int, optional
        Number of subdivisions per native wavelength interval.
        An array must contain one factor per trace pixel, ordered
        by increasing wavelength. Default is 1.

    Returns
    -------
    wavelength_grid : ndarray
        Strictly increasing wavelength grid constructed from the
        pixel boundaries and oversampled by the specified factors.

    Raises
    ------
    ValueError
        If the trace or oversampling factors are invalid.

    Notes
    -----
    Pixel boundaries are estimated using piecewise-linear dispersion.
    A trace containing N pixels produces N + 1 native grid nodes.

    Missing calibration wavelengths must be resolved before grid
    construction. The input wavelength trace is not modified.

    Wavelength units are inherited from the input trace.
    """
    wavelength = np.asarray(wavelength_trace, dtype=np.float64)

    if wavelength.ndim != 1 or wavelength.size < 2:
        raise ValueError(
            "Wavelength trace must be one-dimensional with at least two pixels."
        )

    if not np.all(np.isfinite(wavelength) & (wavelength > 0)):
        raise ValueError("Wavelength trace must contain finite, positive values.")

    if wavelength[0] > wavelength[-1]:
        wavelength = wavelength[::-1]

    lower, upper = pixel_wavelength_bounds(wavelength[None, :])

    native_grid = np.append(lower[0], upper[0, -1])

    return oversample_grid(native_grid, factor)


def grid_from_wavelength_map(
    wavelength_map: ArrayLike,
    spatial_profile: ArrayLike,
    dispersion_axis: int = 1,
) -> NDArray[np.float64]:
    """Construct a profile-weighted wavelength sampling grid.

    Parameters
    ----------
    wavelength_map : array-like, shape (ny, nx)
        Detector wavelength calibration evaluated at pixel centers.
    spatial_profile : array-like, shape (ny, nx)
        Spatial profile weights for the corresponding spectral order.
        The profile does not need to be normalized.
    dispersion_axis : {0, 1}, optional
        NumPy axis along which wavelength varies. Default is 1.

    Returns
    -------
    wavelength_grid : ndarray
        Strictly increasing representative wavelength centers,
        calculated by reducing along the cross-dispersion axis.

    Raises
    ------
    ValueError
        If the inputs have incompatible shapes, the dispersion axis
        is invalid, fewer than two valid wavelength centers remain,
        or the resulting wavelength centers are not strictly monotonic.

    Notes
    -----
    Only pixels with finite, positive wavelengths and finite,
    positive profile weights contribute to the weighted average.

    Detector slices with no valid profile weights are excluded.
    Missing wavelengths are not interpolated or extrapolated.

    Neither input array is modified. Wavelength units are inherited
    from the input wavelength map.
    """
    wavelength = np.asarray(wavelength_map, dtype=np.float64)
    profile = np.asarray(spatial_profile, dtype=np.float64)

    if wavelength.ndim != 2 or profile.ndim != 2:
        raise ValueError("Wavelength map and spatial profile must be two-dimensional.")

    if wavelength.shape != profile.shape:
        raise ValueError(
            "Wavelength map and spatial profile must have identical shapes."
        )

    if dispersion_axis not in (0, 1):
        raise ValueError("Dispersion axis must be 0 or 1.")

    cross_dispersion_axis = 1 - dispersion_axis

    valid = (
        np.isfinite(wavelength)
        & (wavelength > 0)
        & np.isfinite(profile)
        & (profile > 0)
    )

    weights = np.where(valid, profile, 0.0)

    weighted_wavelength = np.zeros_like(wavelength)
    np.multiply(
        wavelength,
        weights,
        out=weighted_wavelength,
        where=valid,
    )

    weight_sum = np.sum(weights, axis=cross_dispersion_axis)
    wavelength_sum = np.sum(
        weighted_wavelength,
        axis=cross_dispersion_axis,
    )

    supported = weight_sum > 0

    grid = wavelength_sum[supported] / weight_sum[supported]

    if grid.size < 2:
        raise ValueError("At least two valid wavelength centers are required.")

    if not np.all(np.isfinite(grid)):
        raise ValueError("Profile-weighted wavelengths must be finite.")

    if grid[0] > grid[-1]:
        grid = grid[::-1]

    if np.any(np.diff(grid) <= 0):
        raise ValueError("Profile-weighted wavelengths must be strictly monotonic.")

    return grid


def extrapolate_grid(
    wavelength_grid: ArrayLike,
    wavelength_range: ArrayLike,
    degree: int = 1,
    *,
    max_new_nodes: int = 100_000,
) -> NDArray[np.float64]:
    """Extend a wavelength grid using a polynomial model of its spacing.

    Parameters
    ----------
    wavelength_grid : array-like, shape (n_wavelengths,)
        Finite, strictly increasing wavelength sampling grid.
    wavelength_range : array-like, shape (2,)
        Lower and upper wavelengths that the extended grid must cover.
        The requested range must overlap or touch the original grid.
    degree : int, optional
        Polynomial degree used to model wavelength-dependent spacing.
        Default is 1.
    max_new_nodes : int, optional
        Maximum total number of extrapolated nodes permitted across
        both ends of the grid. Default is 100,000.

    Returns
    -------
    extended_grid : ndarray
        Strictly increasing wavelength grid containing all original
        nodes and any required extrapolated nodes.

    Raises
    ------
    ValueError
        If the input grid, wavelength range or configuration is invalid.
    RuntimeError
        If extrapolation encounters invalid spacing, cannot advance
        at floating-point precision, or exceeds the node limit.

    Notes
    -----
    A polynomial is fitted to the differences between adjacent
    wavelength nodes as a function of their left endpoints.

    Extrapolation proceeds outward until the requested limits are
    reached or crossed. The original grid is never trimmed.

    Predicted spacings smaller than one tenth of the minimum original
    spacing are rejected to prevent pathological extrapolation.

    This operation extrapolates numerical sampling, not instrument
    calibration or spectral flux. Input wavelengths and requested
    limits must use consistent units.
    """
    wavelength = np.asarray(wavelength_grid, dtype=np.float64)
    limits = np.asarray(wavelength_range, dtype=np.float64)

    if wavelength.ndim != 1 or wavelength.size < 2:
        raise ValueError(
            "Wavelength grid must be one-dimensional with at least two nodes."
        )

    if not np.all(np.isfinite(wavelength)):
        raise ValueError("Wavelength grid must contain only finite values.")

    spacing = np.diff(wavelength)

    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Wavelength grid must be strictly increasing.")

    if (
        limits.shape != (2,)
        or not np.all(np.isfinite(limits))
        or limits[0] >= limits[1]
    ):
        raise ValueError("Wavelength range must contain two finite, increasing limits.")

    if limits[0] > wavelength[-1] or limits[1] < wavelength[0]:
        raise ValueError("Wavelength range must overlap the original grid.")

    if (
        isinstance(degree, (bool, np.bool_))
        or not isinstance(degree, (int, np.integer))
        or degree < 0
    ):
        raise ValueError("Polynomial degree must be a nonnegative integer.")

    if (
        isinstance(max_new_nodes, (bool, np.bool_))
        or not isinstance(max_new_nodes, (int, np.integer))
        or max_new_nodes < 1
    ):
        raise ValueError("Maximum new nodes must be a positive integer.")

    if limits[0] >= wavelength[0] and limits[1] <= wavelength[-1]:
        return wavelength.copy()

    if spacing.size <= degree:
        raise ValueError("Insufficient wavelength intervals for the polynomial degree.")

    if degree == 0:
        constant_spacing = spacing.mean()

        def spacing_model(value):
            return constant_spacing
    else:
        spacing_model = np.polynomial.Polynomial.fit(
            wavelength[:-1],
            spacing,
            deg=degree,
        )

    minimum_spacing = spacing.min() / 10

    left = []
    right = []
    remaining = max_new_nodes

    for start, target, direction, extension in (
        (wavelength[0], limits[0], -1, left),
        (wavelength[-1], limits[1], 1, right),
    ):
        current = start

        while direction * (target - current) > 0:
            if remaining == 0:
                raise RuntimeError("Extrapolation exceeded the node limit.")

            step = float(spacing_model(current))

            if not np.isfinite(step) or step <= 0 or step < minimum_spacing:
                raise RuntimeError(
                    "Extrapolation predicted an invalid wavelength spacing."
                )

            next_wavelength = current + direction * step

            if (
                not np.isfinite(next_wavelength)
                or direction * (next_wavelength - current) <= 0
            ):
                raise RuntimeError(
                    "Extrapolation cannot advance at floating-point precision."
                )

            extension.append(next_wavelength)
            current = next_wavelength
            remaining -= 1

    return np.concatenate((left[::-1], wavelength, right))


def estimate_integration_error(
    wavelength_grid: ArrayLike,
    integrand: Callable[[NDArray[np.float64]], ArrayLike],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate trapezoidal integration errors using Richardson extrapolation.

    Parameters
    ----------
    wavelength_grid : array-like, shape (n_wavelengths,)
        Finite, strictly increasing wavelength sampling grid.
    integrand : callable
        Vectorized function evaluated at wavelength nodes and interval
        midpoints. Must return one finite real value per input wavelength.

    Returns
    -------
    absolute_error : ndarray, shape (n_wavelengths - 1,)
        Estimated absolute error of the single-trapezoid approximation
        over each wavelength interval.
    relative_error : ndarray, shape (n_wavelengths - 1,)
        Absolute error relative to the Richardson integral estimate.

    Raises
    ------
    ValueError
        If the wavelength grid or integrand evaluations are invalid.
    RuntimeError
        If interval midpoints cannot be represented or the integration
        estimates are nonfinite.

    Notes
    -----
    The first Richardson correction to trapezoidal quadrature is
    equivalent to Simpson's rule.

    For an interval of width h with endpoint values fa and fb and
    midpoint value fm, the absolute error estimate is

        abs(h * (2 * fm - fa - fb) / 3).

    Relative error is defined as zero when both the estimated integral
    and absolute error are zero, and infinity when the estimated
    integral is zero but the absolute error is nonzero.

    The returned errors are estimates, not rigorous upper bounds.
    The integrand must not modify its input arrays.
    """
    wavelength = np.asarray(wavelength_grid, dtype=np.float64)

    if wavelength.ndim != 1 or wavelength.size < 2:
        raise ValueError(
            "Wavelength grid must be one-dimensional with at least two nodes."
        )

    if not np.all(np.isfinite(wavelength)):
        raise ValueError("Wavelength grid must contain only finite values.")

    spacing = np.diff(wavelength)

    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Wavelength grid must be strictly increasing.")

    midpoints = wavelength[:-1] + 0.5 * spacing

    if np.any((midpoints <= wavelength[:-1]) | (midpoints >= wavelength[1:])):
        raise RuntimeError("Interval midpoints exceed floating-point resolution.")

    node_values = np.asarray(integrand(wavelength))
    midpoint_values = np.asarray(integrand(midpoints))

    if (
        node_values.shape != wavelength.shape
        or midpoint_values.shape != midpoints.shape
    ):
        raise ValueError("Integrand must return one value per input wavelength.")

    if np.iscomplexobj(node_values) or np.iscomplexobj(midpoint_values):
        raise ValueError("Integrand evaluations must be real.")

    node_values = node_values.astype(np.float64, copy=False)
    midpoint_values = midpoint_values.astype(np.float64, copy=False)

    if not (np.all(np.isfinite(node_values)) and np.all(np.isfinite(midpoint_values))):
        raise ValueError("Integrand evaluations must be finite.")

    left = node_values[:-1]
    right = node_values[1:]

    # Richardson integral estimate (equivalent to Simpson's rule).
    integral = spacing * (left / 6 + midpoint_values * (2 / 3) + right / 6)

    # Direct correction to the original trapezoidal approximation.
    correction = (midpoint_values - left) + (midpoint_values - right)

    absolute_error = np.abs(spacing * (correction / 3))

    if not (np.all(np.isfinite(integral)) and np.all(np.isfinite(absolute_error))):
        raise RuntimeError("Integration estimates must be finite.")

    relative_error = np.zeros_like(absolute_error)

    np.divide(
        absolute_error,
        np.abs(integral),
        out=relative_error,
        where=integral != 0,
    )

    relative_error[(integral == 0) & (absolute_error > 0)] = np.inf

    return absolute_error, relative_error


def refine_grid(
    wavelength_grid: ArrayLike,
    integrand: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    max_iter: int = 10,
    max_grid_size: int = 1_000_000,
    min_dlambda: float = 1e-5,
) -> tuple[NDArray[np.float64], bool]:
    """Adaptively refine a wavelength grid using integration error estimates.

    Parameters
    ----------
    wavelength_grid : array-like, shape (n_wavelengths,)
        Finite, strictly increasing initial wavelength grid.
    integrand : callable
        Vectorized function used to estimate integration errors.
    rtol : float, optional
        Relative integration error tolerance.
    atol : float, optional
        Absolute integration error tolerance.
    max_iter : int, optional
        Maximum number of refinement iterations.
    max_grid_size : int, optional
        Maximum number of nodes permitted in the refined grid.
    min_dlambda : float, optional
        Minimum wavelength spacing permitted when inserting new nodes.
        Existing wavelength nodes are never removed.

    Returns
    -------
    refined_grid : ndarray
        Strictly increasing wavelength grid containing all original
        nodes and any additional refinement nodes.
    converged : bool
        Whether every interval in the returned grid satisfies either
        the absolute or relative integration error tolerance.

    Raises
    ------
    ValueError
        If the grid, integrand evaluations or refinement configuration
        are invalid.
    RuntimeError
        If integration error estimation fails numerically.

    Notes
    -----
    Unconverged intervals are bisected when permitted by the grid
    size and minimum wavelength spacing constraints.

    When the remaining node capacity is insufficient, eligible
    intervals with the largest relative integration errors are
    prioritized. Ties are resolved in increasing wavelength order.

    The convergence flag always describes the returned grid.
    Reaching a refinement limit does not raise an exception.
    """
    grid = np.array(wavelength_grid, dtype=np.float64, copy=True)

    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(
            "Wavelength grid must be one-dimensional with at least two nodes."
        )

    for name, value in (
        ("rtol", rtol),
        ("atol", atol),
        ("min_dlambda", min_dlambda),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")

    for name, value, minimum in (
        ("max_iter", max_iter, 0),
        ("max_grid_size", max_grid_size, grid.size),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(
                f"{name} must be an integer greater than or equal to {minimum}."
            )

    for iteration in range(max_iter + 1):
        absolute_error, relative_error = estimate_integration_error(
            grid,
            integrand,
        )

        converged = (absolute_error <= atol) | (relative_error <= rtol)

        if np.all(converged):
            return grid, True

        remaining = max_grid_size - grid.size

        if iteration == max_iter or remaining == 0:
            return grid, False

        midpoints = grid[:-1] + 0.5 * np.diff(grid)

        can_split = (midpoints - grid[:-1] >= min_dlambda) & (
            grid[1:] - midpoints >= min_dlambda
        )

        candidates = np.flatnonzero(~converged & can_split)

        if candidates.size == 0:
            return grid, False

        if candidates.size > remaining:
            priority = np.argsort(
                -relative_error[candidates],
                kind="stable",
            )
            candidates = candidates[priority[:remaining]]

        factors = np.ones(grid.size - 1, dtype=np.intp)
        factors[candidates] = 2

        grid = oversample_grid(grid, factors)


def _partition_wavelength_grids(
    wavelength_grids: Sequence[ArrayLike],
    wavelength_range: ArrayLike,
) -> list[tuple[int, NDArray[np.float64]]]:
    """Partition a wavelength domain into prioritized native grids.

    Returns
    -------
    regions : list of tuple
        Each tuple contains the index of the owning input grid and
        the retained wavelength nodes. Regions are ordered by
        increasing wavelength and share their transition boundaries.

    Notes
    -----
    Earlier input grids take precedence in overlapping regions.
    Requested boundaries and ownership transitions are included
    explicitly. The supplied grids must collectively cover the
    requested wavelength range.
    """
    limits = np.asarray(wavelength_range, dtype=np.float64)

    if (
        limits.shape != (2,)
        or not np.all(np.isfinite(limits))
        or limits[0] >= limits[1]
    ):
        raise ValueError("Wavelength range must contain two finite, increasing limits.")

    grids = [np.asarray(grid, dtype=np.float64) for grid in wavelength_grids]

    if not grids:
        raise ValueError("At least one wavelength grid is required.")

    for index, grid in enumerate(grids):
        if grid.ndim != 1 or grid.size < 2:
            raise ValueError(
                f"Grid {index} must be one-dimensional with at least two nodes."
            )

        if not np.all(np.isfinite(grid)):
            raise ValueError(f"Grid {index} must contain only finite values.")

        spacing = np.diff(grid)

        if not np.all(np.isfinite(spacing) & (spacing > 0)):
            raise ValueError(f"Grid {index} must be strictly increasing.")

    boundaries = [limits[0], limits[1]]

    for grid in grids:
        lower = max(grid[0], limits[0])
        upper = min(grid[-1], limits[1])

        if lower < upper:
            boundaries.extend((lower, upper))

    boundaries = np.unique(boundaries)

    # Identify the highest-priority owner of each wavelength region.
    ownership = []

    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        owner = next(
            (
                index
                for index, grid in enumerate(grids)
                if grid[0] <= lower and grid[-1] >= upper
            ),
            None,
        )

        if owner is None:
            raise ValueError(
                "Input grids do not continuously cover the requested wavelength range."
            )

        # Merge adjacent regions belonging to the same input grid.
        if ownership and ownership[-1][0] == owner:
            ownership[-1] = (
                owner,
                ownership[-1][1],
                upper,
            )
        else:
            ownership.append((owner, lower, upper))

    regions = []

    for owner, lower, upper in ownership:
        grid = grids[owner]

        start = np.searchsorted(grid, lower, side="right")
        stop = np.searchsorted(grid, upper, side="left")

        native = np.concatenate(([lower], grid[start:stop], [upper]))

        regions.append((owner, native))

    return regions


def combine_adaptive_grids(
    wavelength_grids: Sequence[ArrayLike],
    integrands: Sequence[Callable[[NDArray[np.float64]], ArrayLike]],
    wavelength_range: ArrayLike,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    max_iter: int = 10,
    max_total_size: int = 1_000_000,
    min_dlambda: float = 1e-5,
) -> tuple[NDArray[np.float64], bool]:
    """Combine prioritized wavelength grids using adaptive refinement.

    Parameters
    ----------
    wavelength_grids : sequence of array-like
        Native wavelength grids in decreasing priority order.
        Earlier grids take precedence in overlapping regions.
    integrands : sequence of callable
        Vectorized spectral estimates corresponding to each input
        wavelength grid.
    wavelength_range : array-like, shape (2,)
        Requested wavelength limits. The input grids must collectively
        provide continuous coverage over this range.
    rtol : float, optional
        Relative integration error tolerance.
    atol : float, optional
        Absolute integration error tolerance.
    max_iter : int, optional
        Maximum refinement iterations per retained wavelength region.
    max_total_size : int, optional
        Maximum number of unique nodes in the combined grid.
    min_dlambda : float, optional
        Minimum wavelength spacing permitted during adaptive
        subdivision.

    Returns
    -------
    combined_grid : ndarray
        Strictly increasing wavelength grid containing the retained
        native nodes and any adaptive refinement nodes.
    converged : bool
        Whether every retained wavelength region satisfies the
        integration error tolerances for its assigned integrand.

    Raises
    ------
    ValueError
        If the inputs are invalid, wavelength coverage is incomplete,
        or the node budget cannot accommodate the retained native grid.
    RuntimeError
        If adaptive refinement fails numerically.

    Notes
    -----
    Native sampling is reserved before allocating refinement nodes.
    Additional nodes are allocated to regions in decreasing priority
    order. Regions of equal priority are processed in increasing
    wavelength order.

    Adjacent regions share an exact transition boundary, which is
    included only once in the combined output.

    Neither the supplied wavelength grids nor the integrands are
    modified by this function.
    """
    if len(wavelength_grids) != len(integrands):
        raise ValueError("Provide one integrand per wavelength grid.")

    if not all(callable(integrand) for integrand in integrands):
        raise ValueError("All integrands must be callable.")

    if (
        isinstance(max_total_size, (bool, np.bool_))
        or not isinstance(max_total_size, (int, np.integer))
        or max_total_size < 2
    ):
        raise ValueError("Maximum total size must be an integer of at least two.")

    regions = _partition_wavelength_grids(
        wavelength_grids,
        wavelength_range,
    )

    native_size = sum(grid.size for _, grid in regions) - len(regions) + 1

    if native_size > max_total_size:
        raise ValueError("Maximum total size cannot accommodate the native grid.")

    remaining = max_total_size - native_size

    # Regions are stored in wavelength order but refined by priority.
    priority_order = sorted(
        range(len(regions)),
        key=lambda index: regions[index][0],
    )

    converged = True

    for index in priority_order:
        owner, native = regions[index]

        refined, region_converged = refine_grid(
            native,
            integrands[owner],
            rtol=rtol,
            atol=atol,
            max_iter=max_iter,
            max_grid_size=native.size + remaining,
            min_dlambda=min_dlambda,
        )

        remaining -= refined.size - native.size

        regions[index] = (owner, refined)
        converged = converged and region_converged

    # Each adjacent region shares exactly one boundary node.
    combined = np.concatenate(
        [grid if index == 0 else grid[1:] for index, (_, grid) in enumerate(regions)]
    )

    return combined, converged
