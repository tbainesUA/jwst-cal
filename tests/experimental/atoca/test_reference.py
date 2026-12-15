import numpy as np
import pytest
from numpy.testing import assert_allclose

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
    "factor",
    [1, 2, 5, np.array([2, 4, 1, 3])],
)
def test_oversample_grid_jwst_equivalence(factor):
    """Verify numerical equivalence to JWST 3.0.0."""
    jwst = pytest.importorskip("jwst")

    from jwst.extract_1d.soss_extract.atoca_utils import (
        oversample_grid as reference_oversample_grid,
    )

    assert jwst.__version__ == "3.0.0", (
        f"Expected reference version 3.0.0, found {jwst.__version__}."
    )

    wavelength = np.array([0.83, 0.97, 1.41, 2.13, 2.76])

    expected = reference_oversample_grid(wavelength.copy(), factor)
    result = oversample_grid(wavelength, factor)

    assert_allclose(result, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("dispersion_axis", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_pixel_wavelength_bounds_jwst_equivalence(dispersion_axis, reverse):
    """Verify reference equivalence for contiguous wavelength maps."""
    jwst = pytest.importorskip("jwst")

    from jwst.extract_1d.soss_extract.atoca_utils import (
        get_wave_p_or_m,
    )

    assert jwst.__version__ == "3.0.0", (
        f"Expected reference version 3.0.0, found {jwst.__version__}."
    )

    wavelength = np.array(
        [
            [0.83, 0.97, 1.41, 2.13, 2.76],
            [0.85, 0.99, 1.44, 2.16, 2.79],
            [0.87, 1.01, 1.47, 2.19, 2.82],
        ]
    )

    if reverse:
        wavelength = wavelength[:, ::-1]

    if dispersion_axis == 0:
        wavelength = wavelength.T

    expected_upper, expected_lower = get_wave_p_or_m(
        wavelength.copy(),
        dispersion_axis=dispersion_axis,
    )

    lower, upper = pixel_wavelength_bounds(
        wavelength,
        dispersion_axis=dispersion_axis,
    )

    assert_allclose(lower, expected_lower, rtol=1e-13, atol=0)
    assert_allclose(upper, expected_upper, rtol=1e-13, atol=0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("factor", [1, 3, [2, 1, 4, 3, 2]])
def test_grid_from_trace_jwst_equivalence(factor, reverse):
    """Verify trace-based grid construction against JWST 3.0.0."""
    jwst = pytest.importorskip("jwst")

    from jwst.extract_1d.soss_extract.soss_extract import (
        DetectorModelOrder,
    )

    assert jwst.__version__ == "3.0.0", (
        f"Expected reference version 3.0.0, found {jwst.__version__}."
    )

    wavelength = np.array([0.83, 0.97, 1.41, 2.13, 2.76])

    if reverse:
        wavelength = wavelength[::-1]

    columns = np.arange(wavelength.size)
    rows = np.ones(wavelength.size)

    model = DetectorModelOrder(
        spectral_order=1,
        wavemap=wavelength[None, :],
        spectrace=np.vstack((columns, rows, wavelength)),
        specprofile=np.ones((1, wavelength.size)),
        throughput=np.ones_like,
        trace_cutoff=wavelength.size,
    )

    expected = model.get_grid_from_trace(n_os=factor)
    result = grid_from_trace(wavelength, factor=factor)

    assert_allclose(result, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("reverse", [False, True])
def test_grid_from_wavelength_map_jwst_equivalence(reverse):
    """Verify weighted wavelength sampling against JWST 3.0.0."""
    jwst = pytest.importorskip("jwst")

    from jwst.extract_1d.soss_extract.atoca_utils import grid_from_map

    assert jwst.__version__ == "3.0.0", (
        f"Expected reference version 3.0.0, found {jwst.__version__}."
    )

    wavelength = np.array(
        [
            [0.83, 0.97, 1.41, 2.13, 2.76],
            [0.85, 0.99, 1.44, 2.16, 2.79],
            [0.87, 1.01, 1.47, 2.19, 2.82],
        ]
    )
    profile = np.array(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.6, 0.5, 0.4, 0.3, 0.2],
            [0.2, 0.4, 0.6, 0.8, 1.0],
        ]
    )

    if reverse:
        wavelength = wavelength[:, ::-1]
        profile = profile[:, ::-1]

    expected = grid_from_map(wavelength.copy(), profile.copy())

    result = grid_from_wavelength_map(wavelength, profile)

    assert_allclose(result, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    "limits",
    [
        (0.7, 2.6),
        (0.9, 3.0),
        (0.7, 3.0),
        (1.1, 2.4),
    ],
)
@pytest.mark.parametrize("degree", [0, 1, 2])
def test_extrapolate_grid_jwst_equivalence(limits, degree):
    """Verify extrapolation against the JWST 3.0.0 spacing model."""
    jwst = pytest.importorskip("jwst")

    from jwst.extract_1d.soss_extract.atoca_utils import (
        _extrapolate_grid,
    )

    assert jwst.__version__ == "3.0.0", (
        f"Expected reference version 3.0.0, found {jwst.__version__}."
    )

    wavelength = np.array([0.9, 1.1, 1.35, 1.65, 2.0, 2.6])

    expected = _extrapolate_grid(
        wavelength.copy(),
        limits,
        poly_ord=degree,
    )

    result = extrapolate_grid(
        wavelength,
        limits,
        degree=degree,
    )

    assert_allclose(
        result,
        np.unique(expected),
        rtol=1e-13,
        atol=0,
    )


@pytest.mark.parametrize(
    "integrand",
    [
        np.square,
        np.exp,
        lambda x: 1 - 0.3 * np.exp(-0.5 * ((x - 1.4) / 0.015) ** 2),
    ],
    ids=["quadratic", "exponential", "absorption_feature"],
)
def test_estimate_integration_error_jwst_equivalence(integrand):
    """Verify integration error estimates against JWST 3.0.0."""
    jwst = pytest.importorskip("jwst")

    from jwst.extract_1d.soss_extract.atoca_utils import (
        _estim_integration_err,
    )

    assert jwst.__version__ == "3.0.0", (
        f"Expected reference version 3.0.0, found {jwst.__version__}."
    )

    grid = np.array([0.83, 0.97, 1.35, 1.38, 1.4, 1.42, 1.45, 2.13, 2.76])

    expected_abs, expected_rel = _estim_integration_err(
        grid.copy(),
        integrand,
    )

    absolute, relative = estimate_integration_error(
        grid,
        integrand,
    )

    assert_allclose(
        absolute,
        expected_abs,
        rtol=1e-13,
        atol=1e-14,
    )

    assert_allclose(
        relative,
        expected_rel,
        rtol=1e-13,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "integrand",
    [
        np.square,
        np.exp,
        lambda x: 1 - 0.3 * np.exp(-0.5 * ((x - 1.4) / 0.015) ** 2),
    ],
    ids=["quadratic", "exponential", "absorption_feature"],
)
def test_refine_grid_jwst_equivalence(integrand):
    """Verify adaptive refinement where both algorithms share a policy."""
    jwst = pytest.importorskip("jwst")

    from jwst.extract_1d.soss_extract.atoca_utils import _adapt_grid

    assert jwst.__version__ == "3.0.0", (
        f"Expected reference version 3.0.0, found {jwst.__version__}."
    )

    grid = np.linspace(1.25, 1.55, 17)

    kwargs = {
        "rtol": 1e-5,
        "atol": 1e-8,
        "max_iter": 15,
        "max_grid_size": 100_000,
        "min_dlambda": 1e-8,
    }

    expected, expected_convergence = _adapt_grid(
        grid.copy(),
        integrand,
        **kwargs,
    )

    result, converged = refine_grid(
        grid,
        integrand,
        **kwargs,
    )

    assert bool(expected_convergence) is True
    assert converged is True

    assert_allclose(
        result,
        expected,
        rtol=1e-13,
        atol=0,
    )


@pytest.mark.parametrize(
    "integrands",
    [
        [np.ones_like, np.ones_like],
        [np.square, np.exp],
        [
            lambda x: 1 - 0.3 * np.exp(-0.5 * ((x - 1.4) / 0.015) ** 2),
            np.square,
        ],
    ],
    ids=["constant", "smooth_curvature", "absorption_feature"],
)
def test_combine_adaptive_grids_jwst_equivalence(integrands):
    """Verify combined sampling where both implementations share a policy."""
    jwst = pytest.importorskip("jwst")

    from jwst.extract_1d.soss_extract.atoca_utils import (
        make_combined_adaptive_grid,
    )

    assert jwst.__version__ == "3.0.0", (
        f"Expected reference version 3.0.0, found {jwst.__version__}."
    )

    grids = [
        np.linspace(1.25, 1.5, 17),
        np.linspace(1.5, 2.0, 17),
    ]

    limits = (1.25, 2.0)

    kwargs = {
        "rtol": 1e-5,
        "max_iter": 15,
        "max_total_size": 100_000,
    }

    expected = make_combined_adaptive_grid(
        [grid.copy() for grid in grids],
        integrands,
        limits,
        **kwargs,
    )

    result, converged = combine_adaptive_grids(
        grids,
        integrands,
        limits,
        **kwargs,
    )

    assert converged is True

    assert_allclose(
        result,
        expected,
        rtol=1e-13,
        atol=0,
    )
