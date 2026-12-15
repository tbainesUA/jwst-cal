"""Independent and JWST reference checks for spectral convolution."""

import os
import runpy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array

from jwst_cal.experimental.atoca.convolution import (
    convolution_matrix,
    convolution_weights,
    discretize_kernel,
)


def test_nonuniform_edges_and_bounds():
    grid = np.array([1, 2, 4, 7, 11])
    grid.flags.writeable = False
    expected = np.array(
        [[0, 0.5, 1, 1.5, 2], [0.5, 1.5, 2.5, 3.5, 2], [0.5, 1, 1.5, 2, 0]]
    )
    weights = convolution_weights(grid, 1)
    assert weights.dtype == np.float64
    assert_array_equal(weights, expected)
    assert_array_equal(convolution_weights(grid, 1, bounds=(1, 4)), expected[:, 1:4])


def test_uniform_single_center():
    weights = convolution_weights(np.arange(7), np.int64(2), bounds=(3, 4))
    assert_array_equal(weights, [[0.5], [1], [1], [1], [0.5]])


@pytest.mark.parametrize("h", [1, 2, 5])
def test_exact_affine_integral(h):
    grid = np.array([0.6, 0.7, 0.9, 1.3, 1.4, 2.8])
    weights = convolution_weights(grid, h)
    for center, column in enumerate(weights.T):
        lo = max(0, center - h)
        hi = min(grid.size - 1, center + h)
        x = grid[lo : hi + 1]
        w = column[h + lo - center : h + hi - center + 1]
        assert_allclose(column.sum(), x[-1] - x[0], rtol=2e-15)
        assert_allclose(
            w @ (2 * x + 1), (x[-1] - x[0]) * (x[-1] + x[0] + 1), rtol=2e-15
        )


@pytest.mark.parametrize(
    "grid",
    [
        [],
        [1],
        [[1, 2]],
        [1, 1],
        [2, 1],
        [1, np.nan],
        [1, np.inf],
        [1, 2j],
        [-1e308, 1e308],
    ],
)
def test_invalid_grid(grid):
    with pytest.raises(ValueError):
        convolution_weights(grid, 1)


@pytest.mark.parametrize("width", [-1, 0, 3])
def test_invalid_width(width):
    with pytest.raises(ValueError):
        convolution_weights([1, 2, 3], width)


@pytest.mark.parametrize("bounds", [(-1, 2), (1, 1), (2, 1), (1, 4), (0,)])
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        convolution_weights([1, 2, 3], 1, bounds=bounds)


@pytest.fixture(scope="module")
def reference_utils():
    # An explicit local source path supports standalone audits without installing JWST.
    if path := os.getenv("ATOCA_UTILS_PATH"):
        return runpy.run_path(path)
    jwst = pytest.importorskip("jwst")
    assert jwst.__version__ == "3.0.0"
    from jwst.extract_1d.soss_extract import atoca_utils

    return vars(atoca_utils)


@pytest.mark.parametrize(
    "grid", [np.linspace(0.6, 2.8, 17), np.geomspace(0.6, 2.8, 17)]
)
@pytest.mark.parametrize(
    "bounds,h", [(None, 1), ((2, 14), 4), ((0, 1), 16), ((16, 17), 3)]
)
def test_reference_weights(reference_utils, grid, bounds, h):
    a, b = bounds or (0, grid.size)
    length = 2 * h + 1
    expected = reference_utils["_trpz_weight"](grid, length, (length, b - a), a, b)
    assert_array_equal(convolution_weights(grid, h, bounds=bounds), expected)


@pytest.mark.parametrize(
    "width,bounds", [(True, None), (1.5, None), (1, (0, True)), (1, (0, 2.0))]
)
def test_noninteger_indices(width, bounds):
    with pytest.raises(TypeError):
        convolution_weights([1, 2, 3], width, bounds=bounds)


def test_triangle():
    def triangle(x, c):
        return np.maximum(3 - abs(x - c), 0)

    result = discretize_kernel(np.arange(7), triangle, bounds=(3, 4))
    assert_array_equal(result, [[0.5], [2], [3], [2], [0.5]])


def test_threshold_and_disconnected_lobe():
    seen = []

    def response(x, c):
        r = int((x - c)[0])
        seen.append(r)
        return np.full_like(
            x, {0: 0.125, -1: 0.25, 1: np.nextafter(0.25, 0), 3: 1}.get(r, 0)
        )

    result = discretize_kernel(np.arange(7), response, bounds=(3, 4), threshold=0.25)
    assert_array_equal(result, [[0.125], [0.125], [0]])
    assert sorted(seen) == [-2, -1, 0, 1, 2]


def test_shared_support_changes_quadrature_endpoints():
    grid = [1, 2, 4, 7, 11, 16]

    def response(x, c):
        return (abs(x - c) <= 3.1).astype(float)

    narrow = discretize_kernel(grid, response, bounds=(3, 4))
    wide = discretize_kernel(grid, response, bounds=(2, 4))
    assert_array_equal(narrow[:, 0], [1.5, 3.5, 0])
    assert_array_equal(wide[:, 1], [0, 2.5, 3.5, 0, 0])


@pytest.mark.parametrize("index", [0, 3])
def test_full_support_at_grid_edge(index):
    seen = []

    def response(x, c):
        assert x.size == c.size == 1
        seen.extend(x)
        return np.ones_like(x)

    grid = np.array([1.0, 2.0, 4.0, 7.0])
    grid.flags.writeable = False
    weights = discretize_kernel(grid, response, bounds=(index, index + 1))
    assert_array_equal(sorted(seen), grid)
    assert_array_equal(weights[:, 0], np.pad([0.5, 1.5, 2.5, 1.5], (3 - index, index)))


def test_center_dependent_asymmetry():
    def response(x, c):
        return np.where(abs(x - c) <= 1, c * (2 + x - c), 0)

    assert_array_equal(
        discretize_kernel([1, 2, 3, 4], response, bounds=(1, 3)),
        [[1, 1.5], [4, 6], [3, 4.5]],
    )


@pytest.mark.parametrize("threshold", [0, -1, np.inf, np.nan, True, [1]])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        discretize_kernel([1, 2], np.add, threshold=threshold)


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf, 1j])
def test_invalid_wing(bad):
    with pytest.raises(ValueError, match="amplitude"):
        discretize_kernel([1, 2], lambda x, c: np.where(x == c, 1, bad))


@pytest.mark.parametrize(
    "kernel,message",
    [
        (lambda x, c: 1.0, "one real"),
        (lambda x, c: x[:, None], "one real"),
        (lambda x, c: (x == c).astype(float), "No resolved"),
        (lambda x, c: (c > 1).astype(float), "integrated"),
        (lambda x, c: np.full_like(x, 1e308), "integrated"),
    ],
)
def test_invalid_response(kernel, message):
    with pytest.raises(ValueError, match=message):
        discretize_kernel([1, 3, 5], kernel)


@pytest.mark.parametrize(
    "grid", [np.linspace(0.6, 2.8, 81), np.geomspace(0.6, 2.8, 81)]
)
@pytest.mark.parametrize("bounds", [None, (15, 65)])
@pytest.mark.parametrize("threshold", [1e-5, 0.1])
def test_reference_discretization(reference_utils, grid, bounds, threshold):
    def response(x, c):
        return np.exp(-0.5 * ((x - c - 0.004) / (0.012 + 0.011 * c)) ** 2)

    expected = reference_utils["_fct_to_array"](
        response, grid, bounds or (0, len(grid)), threshold
    )
    actual = discretize_kernel(grid, response, bounds=bounds, threshold=threshold)
    assert_array_equal(actual, expected)


def test_synthetic_webb_kernel(reference_utils):
    trace = np.linspace(1, 2, 101)
    centers = trace[10:100:10]
    pixels = np.linspace(-2, 2, 17)
    wavelengths = np.tile(centers, (pixels.size, 1))
    profiles = np.exp(-0.5 * (pixels[:, None] / (0.4 + 0.1 * centers)) ** 2)
    kernel = reference_utils["WebbKernel"](wavelengths, profiles, trace[::-1], 5)
    grid = np.linspace(1.1, 1.9, 241)
    expected = reference_utils["_fct_to_array"](
        kernel, grid, (0, grid.size), kernel.min_value
    )
    actual = discretize_kernel(grid, kernel, threshold=kernel.min_value)
    assert_array_equal(actual, expected)


@pytest.mark.parametrize("bounds", [None, (1, 4), (4, 5)])
def test_identity_selection(bounds):
    grid = np.geomspace(0.6, 2.8, 5)
    matrix = convolution_matrix(grid, bounds=bounds)
    assert isinstance(matrix, csr_array)
    assert matrix.dtype == np.float64
    expected = grid[slice(*(bounds or (0, 5)))]
    assert matrix.nnz == expected.size
    assert_array_equal(matrix @ grid, expected)


def test_nonuniform_operator():
    grid = np.array([1, 2, 4, 7, 11])

    def nearest(x, c):
        return (abs(np.searchsorted(grid, x) - np.searchsorted(grid, c)) <= 1).astype(
            float
        )

    matrix = convolution_matrix(grid, nearest, bounds=(1, 4))
    expected = [
        [1 / 6, 1 / 2, 1 / 3, 0, 0],
        [0, 1 / 5, 1 / 2, 3 / 10, 0],
        [0, 0, 3 / 14, 1 / 2, 2 / 7],
    ]
    assert_allclose(matrix.toarray(), expected, rtol=1e-15)
    assert_allclose(matrix @ grid, [2.5, 4.5, 7.5], rtol=1e-15)


def test_asymmetric_compact_edges():
    weights = np.array([[99.0, 1, 2], [2, 3, 4], [3, 6, 99]])
    weights.flags.writeable = False
    matrix = convolution_matrix([1, 2, 9], weights)
    expected = [[2 / 5, 3 / 5, 0], [1 / 10, 3 / 10, 6 / 10], [0, 2 / 6, 4 / 6]]
    assert_allclose(matrix.toarray(), expected, rtol=1e-15)
    assert_allclose(matrix @ [0, 1, 0], [3 / 5, 3 / 10, 2 / 6], rtol=1e-15)
    assert_allclose(matrix @ np.ones(3), 1, rtol=1e-15)
    assert matrix.nnz == 7
    assert matrix.has_canonical_format


def test_wide_single_output():
    matrix = convolution_matrix([1, 2, 3], [[7], [1], [0], [3], [7]], bounds=(1, 2))
    assert_array_equal(matrix.toarray(), [[0.25, 0, 0.75]])
    assert matrix.nnz == 2


@pytest.mark.parametrize(
    "weights",
    [
        [1.0],
        np.ones((2, 3)),
        np.ones((3, 2)),
        np.ones((3, 3, 1)),
        [[1, -1, 1]],
        [[1, np.nan, 1]],
        [[1, np.inf, 1]],
        [[1, 1j, 1]],
        [[1, 1, 1], [0, 1, 1], [0, 1, 1]],
        np.zeros((1, 3)),
        np.full((3, 3), 1e308),
    ],
)
def test_invalid_compact_weights(weights):
    with pytest.raises(ValueError):
        convolution_matrix([1, 2, 3], weights)


@pytest.mark.parametrize("bounds", [None, (8, 60)])
@pytest.mark.parametrize("mode", ["identity", "callable", "compact"])
def test_matrix_reference(reference_utils, bounds, mode):
    grid = np.geomspace(0.6, 2.8, 71)
    a, b = bounds or (0, len(grid))

    def response(x, c):
        return np.exp(-0.5 * ((x - c - 0.005) / (0.025 * c)) ** 2)

    threshold = 0.03
    if mode == "identity":
        kernel, reference = None, np.array([1.0])
    elif mode == "compact":
        kernel = reference = reference_utils["_fct_to_array"](
            response, grid, (a, b), threshold
        )
    else:
        kernel = reference = response
    expected = reference_utils["get_c_matrix"](
        reference, grid, i_bounds=[a, b], thresh=threshold
    )
    matrix = convolution_matrix(grid, kernel, bounds=bounds, threshold=threshold)
    assert isinstance(matrix, csr_array)
    assert matrix.shape == (b - a, len(grid))
    assert_allclose(matrix.toarray(), expected.toarray(), rtol=2e-15, atol=0)
    assert_allclose(matrix @ np.ones(grid.size), 1, rtol=2e-15)
    if mode == "callable":
        compact = discretize_kernel(grid, response, bounds=bounds, threshold=threshold)
        assert_array_equal(
            matrix.toarray(), convolution_matrix(grid, compact, bounds=bounds).toarray()
        )


@pytest.mark.parametrize("kernel", [None, np.ones((3, 3)), np.add])
def test_compact_index_storage(kernel):
    matrix = convolution_matrix(np.arange(1.0, 6.0), kernel, bounds=(1, 4))
    assert matrix.indices.dtype == matrix.indptr.dtype == np.int32
    assert matrix.has_canonical_format
    matrix.check_format(full_check=True)


def test_index_overflow_boundary():
    from jwst_cal.experimental.atoca.convolution import _index_dtype

    limit = int(np.iinfo(np.int32).max)
    assert _index_dtype(limit, limit) is np.int32
    assert _index_dtype(limit + 1, 1) is np.int64
    assert _index_dtype(1, limit + 1) is np.int64


def test_wide_compact_both_edges():
    weights = np.asfortranarray(np.arange(1.0, 23.0).reshape(11, 2))
    original = weights.copy()
    matrix = convolution_matrix([1, 2, 4, 8], weights, bounds=(1, 3))
    expected = np.array([[9, 11, 13, 15], [8, 10, 12, 14]], dtype=float)
    assert_array_equal(matrix.toarray(), expected / expected.sum(axis=1, keepdims=True))
    assert_array_equal(weights, original)
