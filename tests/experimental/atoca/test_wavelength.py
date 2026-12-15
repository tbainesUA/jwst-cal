import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from jwst_cal.experimental.atoca.wavelength import (
    combine_adaptive_grids,
    estimate_integration_error,
    extrapolate_grid,
    grid_from_trace,
    grid_from_wavelength_map,
    oversample_grid,
    pixel_wavelength_bounds,
    refine_grid,
)


@pytest.mark.parametrize(
    ("wavelength", "factor", "expected"),
    [
        ([1, 2, 3], 2, [1, 1.5, 2, 2.5, 3]),
        ([1, 2, 4], 2, [1, 1.5, 2, 3, 4]),
        ([1, 2, 4], [2, 4], [1, 1.5, 2, 2.5, 3, 3.5, 4]),
        ([1, 2, 4], 1, [1, 2, 4]),
    ],
)
def test_oversample_grid_values(wavelength, factor, expected):
    """Verify interval subdivision against analytical results."""
    result = oversample_grid(wavelength, factor)

    assert_array_equal(result, expected)
    assert result.dtype == np.float64


def test_oversample_grid_preserves_inputs_and_nodes():
    """Verify node preservation, grid ordering and input immutability."""
    wavelength = np.array([0.83, 0.97, 1.41, 2.76])
    factors = np.array([3, 7, 5])

    original_wavelength = wavelength.copy()
    original_factors = factors.copy()

    result = oversample_grid(wavelength, factors)

    node_indices = np.r_[0, np.cumsum(original_factors)]

    assert_array_equal(result[node_indices], original_wavelength)
    assert result.size == 1 + original_factors.sum()
    assert np.all(np.diff(result) > 0)

    assert_array_equal(wavelength, original_wavelength)
    assert_array_equal(factors, original_factors)


@pytest.mark.parametrize(
    "wavelength",
    [
        [],
        [1],
        [[1, 2]],
        [1, np.nan],
        [1, np.inf],
        [2, 1],
        [1, 1],
    ],
)
def test_oversample_grid_rejects_invalid_wavelength(wavelength):
    """Reject wavelength grids outside the supported domain."""
    with pytest.raises(ValueError):
        oversample_grid(wavelength, 2)


@pytest.mark.parametrize(
    "factor",
    [
        0,
        -1,
        2.5,
        2.0,
        True,
        [2],
        [2, 0],
        [[2, 2]],
    ],
)
def test_oversample_grid_rejects_invalid_factor(factor):
    """Reject invalid subdivision counts and incompatible shapes."""
    with pytest.raises(ValueError):
        oversample_grid([1, 2, 3], factor)


def test_oversample_grid_rejects_unrepresentable_subdivision():
    """Reject subdivisions below floating-point resolution."""
    wavelength = [1.0, np.nextafter(1.0, np.inf)]

    with pytest.raises(ValueError, match="floating-point resolution"):
        oversample_grid(wavelength, 2)


@pytest.mark.parametrize("dispersion_axis", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("centers", "expected_lower", "expected_upper"),
    [
        (
            [1.0, 1.2, 1.4, 1.6],
            [0.9, 1.1, 1.3, 1.5],
            [1.1, 1.3, 1.5, 1.7],
        ),
        (
            [1.0, 1.2, 1.6, 2.2],
            [0.9, 1.1, 1.4, 1.9],
            [1.1, 1.4, 1.9, 2.5],
        ),
    ],
)
def test_pixel_wavelength_bounds_analytical(
    centers,
    expected_lower,
    expected_upper,
    dispersion_axis,
    reverse,
):
    """Verify analytical boundaries for both axes and directions."""
    wavelength = np.array([centers, np.array(centers) + 0.25])
    lower_expected = np.array([expected_lower, np.array(expected_lower) + 0.25])
    upper_expected = np.array([expected_upper, np.array(expected_upper) + 0.25])

    if reverse:
        wavelength = wavelength[:, ::-1]
        lower_expected = lower_expected[:, ::-1]
        upper_expected = upper_expected[:, ::-1]

    if dispersion_axis == 0:
        wavelength = wavelength.T
        lower_expected = lower_expected.T
        upper_expected = upper_expected.T

    lower, upper = pixel_wavelength_bounds(
        wavelength,
        dispersion_axis=dispersion_axis,
    )

    assert_allclose(lower, lower_expected, rtol=0, atol=1e-14)
    assert_allclose(upper, upper_expected, rtol=0, atol=1e-14)

    assert lower.shape == upper.shape == wavelength.shape
    assert lower.dtype == upper.dtype == np.float64
    assert np.all(lower < wavelength)
    assert np.all(wavelength < upper)


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf])
@pytest.mark.parametrize("reverse", [False, True])
def test_pixel_wavelength_bounds_missing_samples(invalid, reverse):
    """Preserve physical pixel widths across missing calibration samples."""
    wavelength = np.array([[invalid, 1.2, invalid, invalid, 1.8, 2.0, invalid]])

    expected_lower = np.array([[np.nan, 1.1, np.nan, np.nan, 1.7, 1.9, np.nan]])
    expected_upper = np.array([[np.nan, 1.3, np.nan, np.nan, 1.9, 2.1, np.nan]])

    if reverse:
        wavelength = wavelength[:, ::-1]
        expected_lower = expected_lower[:, ::-1]
        expected_upper = expected_upper[:, ::-1]

    lower, upper = pixel_wavelength_bounds(wavelength)

    assert_allclose(lower, expected_lower, rtol=0, atol=1e-14, equal_nan=True)
    assert_allclose(upper, expected_upper, rtol=0, atol=1e-14, equal_nan=True)


def test_pixel_wavelength_bounds_insufficient_samples():
    """Leave undefined slices as NaN without affecting valid slices."""
    wavelength = np.array(
        [
            [np.nan, 0.0, -1.0],
            [np.nan, 1.2, np.nan],
            [1.0, 1.2, 1.4],
        ]
    )

    expected_lower = [
        [np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan],
        [0.9, 1.1, 1.3],
    ]
    expected_upper = [
        [np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan],
        [1.1, 1.3, 1.5],
    ]

    lower, upper = pixel_wavelength_bounds(wavelength)

    assert_allclose(lower, expected_lower, rtol=0, atol=1e-14, equal_nan=True)
    assert_allclose(upper, expected_upper, rtol=0, atol=1e-14, equal_nan=True)


@pytest.mark.parametrize(
    ("wavelength", "message"),
    [
        (
            [[1.0, 1.4, 1.2]],
            "not strictly monotonic",
        ),
        (
            [[1.0, 1.2, 1.2]],
            "not strictly monotonic",
        ),
        (
            [[1.0, 1.2, 1.4], [1.5, 1.3, 1.1]],
            "Inconsistent dispersion direction",
        ),
    ],
)
def test_pixel_wavelength_bounds_rejects_invalid_dispersion(wavelength, message):
    """Reject repeated wavelengths and inconsistent dispersion geometry."""
    with pytest.raises(ValueError, match=message):
        pixel_wavelength_bounds(wavelength)


@pytest.mark.parametrize(
    "wavelength",
    [
        [1.0, 1.2, 1.4],
        [[[1.0, 1.2, 1.4]]],
    ],
)
def test_pixel_wavelength_bounds_rejects_invalid_dimensions(wavelength):
    """Require a two-dimensional detector wavelength map."""
    with pytest.raises(ValueError, match="two-dimensional"):
        pixel_wavelength_bounds(wavelength)


@pytest.mark.parametrize("axis", [-1, 2])
def test_pixel_wavelength_bounds_rejects_invalid_axis(axis):
    """Reject axes outside the documented interface."""
    with pytest.raises(ValueError, match="Dispersion axis"):
        pixel_wavelength_bounds([[1.0, 1.2, 1.4]], dispersion_axis=axis)


def test_pixel_wavelength_bounds_preserves_input():
    """Do not modify or alias the input wavelength calibration."""
    wavelength = np.array([[0.0, 1.0, 1.2, np.nan, 1.6]])
    original = wavelength.copy()

    lower, upper = pixel_wavelength_bounds(wavelength)

    assert_array_equal(wavelength, original)
    assert not np.shares_memory(lower, wavelength)
    assert not np.shares_memory(upper, wavelength)


def test_pixel_wavelength_bounds_integer_input():
    """Preserve fractional boundaries for integer wavelength inputs."""
    wavelength = np.array([[1, 2, 3]], dtype=np.int64)

    lower, upper = pixel_wavelength_bounds(wavelength)

    assert_array_equal(lower, [[0.5, 1.5, 2.5]])
    assert_array_equal(upper, [[1.5, 2.5, 3.5]])
    assert lower.dtype == upper.dtype == np.float64


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (1, [0.5, 1.5, 3.0, 5.0]),
        (2, [0.5, 1.0, 1.5, 2.25, 3.0, 4.0, 5.0]),
        ([2, 1, 4], [0.5, 1.0, 1.5, 3.0, 3.5, 4.0, 4.5, 5.0]),
    ],
)
def test_grid_from_trace_values(factor, expected, reverse):
    """Verify native and oversampled grids for both dispersion directions."""
    wavelength = np.array([1.0, 2.0, 4.0])

    if reverse:
        wavelength = wavelength[::-1]

    original = wavelength.copy()

    result = grid_from_trace(wavelength, factor=factor)

    assert_array_equal(result, expected)
    assert_array_equal(wavelength, original)
    assert result.dtype == np.float64


@pytest.mark.parametrize(
    "wavelength",
    [
        [],
        [1.0],
        [[1.0, 2.0]],
        [1.0, np.nan, 3.0],
        [1.0, np.inf, 3.0],
        [0.0, 1.0, 2.0],
        [-1.0, 1.0, 2.0],
        [1.0, 2.0, 2.0],
        [1.0, 3.0, 2.0],
    ],
)
def test_grid_from_trace_rejects_invalid_trace(wavelength):
    """Reject traces without valid contiguous dispersion geometry."""
    with pytest.raises(ValueError):
        grid_from_trace(wavelength)


def test_grid_from_trace_rejects_invalid_factor_shape():
    """Require one subdivision factor per native pixel interval."""
    with pytest.raises(ValueError, match="one oversampling factor"):
        grid_from_trace([1.0, 2.0, 4.0], factor=[2, 3])


@pytest.mark.parametrize("dispersion_axis", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_grid_from_wavelength_map_values(dispersion_axis, reverse):
    """Verify weighted wavelengths independently of orientation and scale."""
    wavelength = np.array([[1.0, 2.0, 4.0], [2.0, 3.0, 5.0]])
    profile = np.array([[1.0, 3.0, 1.0], [3.0, 1.0, 1.0]])

    if reverse:
        wavelength = wavelength[:, ::-1]
        profile = profile[:, ::-1]

    if dispersion_axis == 0:
        wavelength = wavelength.T
        profile = profile.T

    result = grid_from_wavelength_map(wavelength, profile, dispersion_axis)

    assert_array_equal(result, [1.75, 2.25, 4.5])
    assert result.dtype == np.float64

    scaled_result = grid_from_wavelength_map(wavelength, profile * 8, dispersion_axis)

    assert_array_equal(scaled_result, result)


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf])
def test_grid_from_wavelength_map_invalid_samples(invalid):
    """Exclude invalid calibration pairs without modifying either input."""
    wavelength = np.array(
        [
            [1.0, invalid, 3.0, 4.0],
            [2.0, 2.0, invalid, 5.0],
        ]
    )
    profile = np.array(
        [
            [1.0, 1.0, invalid, invalid],
            [invalid, 2.0, 1.0, 3.0],
        ]
    )

    wavelength_before = wavelength.copy()
    profile_before = profile.copy()

    with np.errstate(invalid="raise", divide="raise"):
        result = grid_from_wavelength_map(wavelength, profile)

    assert_array_equal(result, [1.0, 2.0, 5.0])
    assert_array_equal(wavelength, wavelength_before)
    assert_array_equal(profile, profile_before)


def test_grid_from_wavelength_map_constant_wavelength():
    """Preserve wavelengths that are constant across the spatial profile."""
    wavelength = [
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
    ]
    profile = [
        [1.0, 0.0, 5.0],
        [3.0, 4.0, 2.0],
    ]

    result = grid_from_wavelength_map(wavelength, profile)

    assert_array_equal(result, [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("wavelength", "profile", "axis", "message"),
    [
        ([1, 2], [1, 1], 1, "two-dimensional"),
        ([[1, 2]], [[1]], 1, "identical shapes"),
        ([[1, 2]], [[1, 1]], 2, "Dispersion axis"),
        ([[1, 2]], [[0, 0]], 1, "At least two"),
        ([[1, 2]], [[1, 0]], 1, "At least two"),
        ([[1, 3, 2]], [[1, 1, 1]], 1, "strictly monotonic"),
        ([[1, 2, 2]], [[1, 1, 1]], 1, "strictly monotonic"),
    ],
)
def test_grid_from_wavelength_map_rejects_invalid_inputs(
    wavelength, profile, axis, message
):
    """Reject incompatible calibration inputs and invalid sampling geometry."""
    with pytest.raises(ValueError, match=message):
        grid_from_wavelength_map(wavelength, profile, axis)


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        (
            (0.5, 2.0),
            [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2],
        ),
        (
            (1.0, 2.4),
            [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5],
        ),
        (
            (0.6, 2.4),
            [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5],
        ),
        (
            (1.2, 1.8),
            [1, 1.25, 1.5, 1.75, 2],
        ),
    ],
)
def test_extrapolate_grid_constant_spacing(limits, expected):
    """Verify constant-spacing extrapolation and original node preservation."""
    wavelength = np.array([1, 1.25, 1.5, 1.75, 2])
    original = wavelength.copy()

    result = extrapolate_grid(wavelength, limits, degree=0)

    assert_array_equal(result, expected)
    assert_array_equal(wavelength, original)
    assert result.dtype == np.float64
    assert not np.shares_memory(result, wavelength)


def test_extrapolate_grid_linear_spacing():
    """Verify extrapolation against an analytical linear spacing model."""
    wavelength = np.array([1, 1.25, 1.625])

    result = extrapolate_grid(
        wavelength,
        (0.7, 2.5),
        degree=1,
    )

    expected = [
        0.625,
        0.75,
        1.0,
        1.25,
        1.625,
        2.1875,
        3.03125,
    ]

    assert_allclose(result, expected, rtol=0, atol=1e-14)
    assert_array_equal(result[2:5], wavelength)
    assert np.all(np.diff(result) > 0)
    assert result[0] <= 0.7
    assert result[-1] >= 2.5


@pytest.mark.parametrize(
    ("grid", "limits", "degree", "budget", "message"),
    [
        ([1], (0.5, 2), 0, 10, "at least two"),
        ([[1, 2]], (0.5, 2), 0, 10, "one-dimensional"),
        ([1, np.nan], (0.5, 2), 0, 10, "finite values"),
        ([1, 1], (0.5, 2), 0, 10, "strictly increasing"),
        ([2, 1], (0.5, 2), 0, 10, "strictly increasing"),
        ([1, 2], (2, 1), 0, 10, "increasing limits"),
        ([1, 2], (0.5, np.inf), 0, 10, "finite"),
        ([1, 2], (3, 4), 0, 10, "overlap"),
        ([1, 2], (0.5, 2), -1, 10, "degree"),
        ([1, 2], (0.5, 2), 1.5, 10, "degree"),
        ([1, 2], (0.5, 2), True, 10, "degree"),
        ([1, 2], (0.5, 2), 1, 10, "Insufficient"),
        ([1, 2], (0.5, 2), 0, 0, "Maximum new nodes"),
        ([1, 2], (0.5, 2), 0, 1.5, "Maximum new nodes"),
    ],
)
def test_extrapolate_grid_invalid_inputs(grid, limits, degree, budget, message):
    """Reject invalid sampling geometry and extrapolation configurations."""
    with pytest.raises(ValueError, match=message):
        extrapolate_grid(
            grid,
            limits,
            degree,
            max_new_nodes=budget,
        )


@pytest.mark.parametrize(
    "grid",
    [
        [1, 2, 2.5],
        [1, 2, 2.05],
    ],
)
def test_extrapolate_grid_invalid_spacing(grid):
    """Reject polynomial models predicting excessively small spacings."""
    with pytest.raises(RuntimeError, match="invalid wavelength spacing"):
        extrapolate_grid(grid, (1, 3), degree=1)


def test_extrapolate_grid_node_budget():
    """Enforce the total node budget across both extrapolation directions."""
    grid = [1, 1.25, 1.5]
    limits = (0.5, 2)

    with pytest.raises(RuntimeError, match="node limit"):
        extrapolate_grid(
            grid,
            limits,
            degree=0,
            max_new_nodes=3,
        )

    result = extrapolate_grid(
        grid,
        limits,
        degree=0,
        max_new_nodes=4,
    )

    assert_array_equal(
        result,
        [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2],
    )


def test_extrapolate_grid_stagnation():
    """Reject extrapolation that cannot advance at float64 precision."""
    grid = [np.nextafter(2.0, 0.0), 2.0]

    with pytest.raises(RuntimeError, match="floating-point precision"):
        extrapolate_grid(
            grid,
            (grid[0], np.nextafter(2.0, np.inf)),
            degree=0,
        )


@pytest.mark.parametrize(
    "integrand",
    [
        lambda x: np.full_like(x, 3),
        lambda x: 2 * x + 1,
    ],
)
def test_estimate_integration_error_affine(integrand):
    """Trapezoidal quadrature is exact for affine functions."""
    grid = [0, 0.5, 1.5, 2]

    absolute, relative = estimate_integration_error(grid, integrand)

    assert_array_equal(absolute, np.zeros(3))
    assert_array_equal(relative, np.zeros(3))


@pytest.mark.parametrize(
    ("power", "scale"),
    [(2, 1), (3, 1), (3, -1)],
)
def test_estimate_integration_error_polynomial(power, scale):
    """Compare estimated errors with exact polynomial integrals."""
    grid = np.array([0.0, 0.5, 1.5, 2.0])
    original = grid.copy()

    a, b = grid[:-1], grid[1:]

    integral = scale * (b ** (power + 1) - a ** (power + 1)) / (power + 1)
    trapezoid = scale * (b - a) * (a**power + b**power) / 2

    expected = np.abs(trapezoid - integral)

    absolute, relative = estimate_integration_error(
        grid,
        lambda x: scale * x**power,
    )

    assert_allclose(absolute, expected, rtol=1e-13, atol=0)
    assert_allclose(
        relative,
        expected / np.abs(integral),
        rtol=1e-13,
        atol=0,
    )

    assert absolute.dtype == relative.dtype == np.float64
    assert_array_equal(grid, original)


def test_estimate_integration_error_scaling():
    """Absolute error scales with amplitude; relative error is invariant."""
    grid = [0, 0.5, 1.5]

    absolute, relative = estimate_integration_error(
        grid,
        lambda x: x**2,
    )

    scaled_abs, scaled_rel = estimate_integration_error(
        grid,
        lambda x: 8 * x**2,
    )

    assert_allclose(scaled_abs, 8 * absolute, rtol=1e-13, atol=0)
    assert_allclose(scaled_rel, relative, rtol=1e-13, atol=0)


def test_estimate_integration_error_convergence():
    """Recover the theoretical trapezoidal error convergence rate."""
    coarse, _ = estimate_integration_error(
        np.linspace(0, 1, 5),
        np.square,
    )

    fine, _ = estimate_integration_error(
        np.linspace(0, 1, 9),
        np.square,
    )

    assert_allclose(
        fine,
        np.repeat(coarse / 8, 2),
        rtol=1e-13,
        atol=0,
    )

    assert_allclose(
        fine.sum(),
        coarse.sum() / 4,
        rtol=1e-13,
        atol=0,
    )


@pytest.mark.parametrize(
    ("integrand", "expected_abs", "expected_rel"),
    [
        (lambda x: np.zeros_like(x), 0.0, 0.0),
        (lambda x: 12 * (x - 0.5) ** 2 - 1, 2.0, np.inf),
    ],
)
def test_estimate_integration_error_zero_integral(
    integrand, expected_abs, expected_rel
):
    """Distinguish zero-error intervals from nonzero quadrature errors."""
    with np.errstate(divide="raise", invalid="raise"):
        absolute, relative = estimate_integration_error(
            [0, 1],
            integrand,
        )

    assert_array_equal(absolute, [expected_abs])
    assert_array_equal(relative, [expected_rel])


@pytest.mark.parametrize(
    "grid",
    [
        [1],
        [[1, 2]],
        [1, np.nan],
        [1, 1],
        [2, 1],
    ],
)
def test_estimate_integration_error_invalid_grid(grid):
    """Reject grids that do not define valid integration intervals."""
    with pytest.raises(ValueError):
        estimate_integration_error(grid, np.square)


@pytest.mark.parametrize(
    ("integrand", "message"),
    [
        (lambda x: 1.0, "one value"),
        (lambda x: x[:, None], "one value"),
        (lambda x: x + 1j, "real"),
        (lambda x: np.full_like(x, np.inf), "finite"),
        (lambda x: np.where(x == 0.5, np.nan, x), "finite"),
    ],
)
def test_estimate_integration_error_invalid_integrand(integrand, message):
    """Reject incompatible, complex or nonfinite integrand evaluations."""
    with pytest.raises(ValueError, match=message):
        estimate_integration_error([0, 1], integrand)


def test_estimate_integration_error_midpoint_resolution():
    """Reject intervals without a representable interior midpoint."""
    grid = [1.0, np.nextafter(1.0, np.inf)]

    with pytest.raises(RuntimeError, match="floating-point resolution"):
        estimate_integration_error(grid, np.square)


@pytest.mark.parametrize("max_iter", [0, 10])
def test_refine_grid_already_converged(max_iter):
    """Preserve an already-converged grid without unnecessary refinement."""
    grid = np.array([1.0, 1.25, 2.0])
    original = grid.copy()

    result, converged = refine_grid(
        grid,
        lambda x: 2 * x + 1,
        max_iter=max_iter,
        rtol=0.0,
        atol=0.0,
    )

    assert_array_equal(result, original)
    assert_array_equal(grid, original)
    assert converged is True
    assert result.dtype == np.float64
    assert not np.shares_memory(result, grid)


@pytest.mark.parametrize(
    ("max_iter", "expected", "expected_convergence"),
    [
        (0, [0, 1], False),
        (1, [0, 0.5, 1], False),
        (2, [0, 0.25, 0.5, 0.75, 1], True),
        (5, [0, 0.25, 0.5, 0.75, 1], True),
    ],
)
def test_refine_grid_quadratic(max_iter, expected, expected_convergence):
    """Verify analytical refinement and convergence on the returned grid."""
    grid = np.array([0.0, 1.0])
    original = grid.copy()

    result, converged = refine_grid(
        grid,
        np.square,
        rtol=0.0,
        atol=0.003,
        max_iter=max_iter,
        min_dlambda=0.0,
    )

    assert_array_equal(result, expected)
    assert_array_equal(grid, original)
    assert converged is expected_convergence

    expected_errors = np.diff(result) ** 3 / 6

    assert converged == bool(np.all(expected_errors <= 0.003))


@pytest.mark.parametrize(
    ("atol", "rtol", "expected_convergence"),
    [
        (0.2, 0.0, True),
        (0.0, 0.6, True),
        (0.1, 0.4, False),
    ],
)
def test_refine_grid_tolerance_logic(atol, rtol, expected_convergence):
    """Accept intervals satisfying either integration error tolerance."""
    result, converged = refine_grid(
        [0.0, 1.0],
        np.square,
        atol=atol,
        rtol=rtol,
        max_iter=0,
    )

    assert_array_equal(result, [0, 1])
    assert converged is expected_convergence


def test_refine_grid_selective_refinement():
    """Subdivide only wavelength intervals exceeding the tolerances."""
    grid = [0.0, 0.5, 1.5]

    result, converged = refine_grid(
        grid,
        np.square,
        rtol=0.0,
        atol=0.03,
        max_iter=1,
        min_dlambda=0.0,
    )

    assert_array_equal(result, [0, 0.5, 1.0, 1.5])
    assert converged is True


def test_refine_grid_prioritizes_unconverged_intervals():
    """Never allocate limited capacity to an already-converged interval."""
    grid = [0.0, 0.25, 1.0, 2.0]

    result, converged = refine_grid(
        grid,
        np.square,
        rtol=0.0,
        atol=0.003,
        max_grid_size=5,
        max_iter=1,
        min_dlambda=0.0,
    )

    assert_array_equal(result, [0, 0.25, 0.625, 1, 2])
    assert converged is False


def test_refine_grid_priority_ties():
    """Resolve equal refinement priorities in increasing wavelength order."""
    result, converged = refine_grid(
        [0.0, 1.0, 2.0],
        lambda x: (x - 1) ** 2,
        rtol=0.0,
        atol=0.0,
        max_grid_size=4,
        max_iter=1,
        min_dlambda=0.0,
    )

    assert_array_equal(result, [0, 0.5, 1, 2])
    assert converged is False


@pytest.mark.parametrize(
    ("min_dlambda", "expected", "expected_convergence"),
    [
        (0.25, [0, 0.25, 0.5, 0.75, 1], True),
        (0.3, [0, 0.5, 1], False),
        (0.6, [0, 1], False),
    ],
)
def test_refine_grid_minimum_spacing(min_dlambda, expected, expected_convergence):
    """Prevent subdivisions that violate the minimum wavelength spacing."""
    result, converged = refine_grid(
        [0.0, 1.0],
        np.square,
        rtol=0.0,
        atol=0.003,
        min_dlambda=min_dlambda,
    )

    assert_array_equal(result, expected)
    assert converged is expected_convergence
    assert np.all(np.diff(result) >= min_dlambda)


def test_refine_grid_preserves_existing_close_nodes():
    """Retain original nodes even when their spacing is below the limit."""
    grid = np.array([0.0, 0.125, 0.5, 1.0])

    result, converged = refine_grid(
        grid,
        np.square,
        rtol=0.0,
        atol=0.0,
        max_iter=1,
        min_dlambda=0.25,
    )

    assert_array_equal(result, [0, 0.125, 0.5, 0.75, 1])
    assert converged is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rtol": -1}, "rtol"),
        ({"rtol": np.inf}, "rtol"),
        ({"atol": -1}, "atol"),
        ({"atol": np.nan}, "atol"),
        ({"min_dlambda": -1}, "min_dlambda"),
        ({"max_iter": -1}, "max_iter"),
        ({"max_iter": 1.5}, "max_iter"),
        ({"max_iter": True}, "max_iter"),
        ({"max_grid_size": 1}, "max_grid_size"),
        ({"max_grid_size": 3.5}, "max_grid_size"),
    ],
)
def test_refine_grid_invalid_configuration(kwargs, message):
    """Reject invalid numerical tolerances and refinement limits."""
    with pytest.raises(ValueError, match=message):
        refine_grid([0.0, 1.0], np.square, **kwargs)


def test_refine_grid_invalid_grid():
    """Propagate invalid wavelength geometry from the error estimator."""
    with pytest.raises(ValueError, match="strictly increasing"):
        refine_grid([1.0, 1.0], np.square)


def test_refine_grid_invalid_integrand():
    """Propagate invalid integrand evaluations from the error estimator."""
    with pytest.raises(ValueError, match="finite"):
        refine_grid(
            [0.0, 1.0],
            lambda x: np.full_like(x, np.nan),
        )


@pytest.mark.parametrize(
    ("grids", "limits", "expected"),
    [
        (
            [[1, 1.25, 1.5, 1.75, 2]],
            (1.125, 1.875),
            [1.125, 1.25, 1.5, 1.75, 1.875],
        ),
        (
            [[1, 1.5, 2], [0.5, 1.25, 1.75, 2.5]],
            (0.5, 2.5),
            [0.5, 1, 1.5, 2, 2.5],
        ),
        (
            [[1, 1.5, 2], [1.125, 1.25, 1.75, 1.875]],
            (1, 2),
            [1, 1.5, 2],
        ),
        (
            [[2, 2.5, 3], [1, 1.5, 2], [1, 1.25, 2, 2.75, 3]],
            (1, 3),
            [1, 1.5, 2, 2.5, 3],
        ),
        (
            [[1, 1.5], [2, 2.5], [0.5, 1.25, 1.75, 2.25, 3]],
            (0.5, 3),
            [0.5, 1, 1.5, 1.75, 2, 2.5, 3],
        ),
    ],
    ids=[
        "single_grid_clipping",
        "nested_priority",
        "fully_covered_grid",
        "shared_boundary",
        "disconnected_priority_regions",
    ],
)
def test_combine_adaptive_grids_partition(grids, limits, expected):
    """Preserve prioritized sampling and exact domain boundaries."""
    grids = [np.array(grid, dtype=float) for grid in grids]
    originals = [grid.copy() for grid in grids]

    result, converged = combine_adaptive_grids(
        grids,
        [np.ones_like] * len(grids),
        limits,
    )

    assert_array_equal(result, expected)
    assert result.dtype == np.float64
    assert np.all(np.diff(result) > 0)
    assert converged is True

    for grid, original in zip(grids, originals, strict=True):
        assert_array_equal(grid, original)
        assert not np.shares_memory(result, grid)


@pytest.mark.parametrize(
    ("integrands", "expected"),
    [
        (
            [np.square, np.ones_like],
            [0, 0.5, 1, 1.25, 1.5, 1.75, 2],
        ),
        (
            [np.ones_like, np.square],
            [0, 0.25, 0.5, 0.75, 1, 1.5, 2],
        ),
    ],
    ids=["refine_high_priority", "refine_low_priority"],
)
def test_combine_adaptive_grids_integrand_ownership(integrands, expected):
    """Refine each wavelength region using its assigned integrand."""
    grids = [
        [1.0, 1.5, 2.0],
        [0.0, 0.5, 1.0],
    ]

    result, converged = combine_adaptive_grids(
        grids,
        integrands,
        (0.0, 2.0),
        rtol=0.0,
        atol=0.003,
        max_iter=1,
        min_dlambda=0.0,
    )

    assert_array_equal(result, expected)
    assert converged is True


@pytest.mark.parametrize(
    ("budget", "expected", "expected_convergence"),
    [
        (5, [0, 0.5, 1, 1.5, 2], False),
        (6, [0, 0.5, 1, 1.25, 1.5, 2], False),
        (7, [0, 0.5, 1, 1.25, 1.5, 1.75, 2], False),
        (9, [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2], True),
    ],
)
def test_combine_adaptive_grids_node_budget(budget, expected, expected_convergence):
    """Reserve native nodes and allocate refinement capacity by priority."""
    grids = [
        [1.0, 1.5, 2.0],
        [0.0, 0.5, 1.0],
    ]

    result, converged = combine_adaptive_grids(
        grids,
        [np.square, np.square],
        (0.0, 2.0),
        rtol=0.0,
        atol=0.003,
        max_total_size=budget,
        min_dlambda=0.0,
    )

    assert_array_equal(result, expected)
    assert result.size <= budget
    assert converged is expected_convergence

    # Independent analytical convergence check.
    expected_errors = np.diff(result) ** 3 / 6
    assert converged == bool(np.all(expected_errors <= 0.003))


def test_combine_adaptive_grids_insufficient_budget():
    """Reject budgets that cannot accommodate retained native nodes."""
    grids = [
        [1.0, 1.5, 2.0],
        [0.0, 0.5, 1.0],
    ]

    with pytest.raises(ValueError, match="cannot accommodate the native grid"):
        combine_adaptive_grids(
            grids,
            [np.ones_like, np.ones_like],
            (0.0, 2.0),
            max_total_size=4,
        )


@pytest.mark.parametrize(
    ("grids", "limits"),
    [
        (
            [[0.5, 1.0], [1.25, 2.0]],
            (0.5, 2.0),
        ),
        (
            [[1.0, 1.5, 2.0]],
            (0.5, 2.0),
        ),
        (
            [[1.0, 1.5, 2.0]],
            (1.0, 2.5),
        ),
    ],
    ids=["internal_gap", "missing_lower_coverage", "missing_upper_coverage"],
)
def test_combine_adaptive_grids_incomplete_coverage(grids, limits):
    """Reject wavelength intervals without an assigned sampling region."""
    with pytest.raises(ValueError, match="continuously cover"):
        combine_adaptive_grids(
            grids,
            [np.ones_like] * len(grids),
            limits,
        )
