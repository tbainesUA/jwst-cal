import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

p = Path(__file__).with_name("saturation_stage1_edge.py")
spec = importlib.util.spec_from_file_location("sat_edge", p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.mark.parametrize("shape", [(2, 2), (3, 7), (8, 8), (1, 5)])
@pytest.mark.parametrize("radius", [0, 1, 2, 4, 9])
@pytest.mark.parametrize("inplace", [False, True])
def test_growth(shape, radius, inplace):
    rng = np.random.default_rng(123)
    a = rng.choice([0, 1, 2, 4, 6], size=shape).astype(np.uint32)
    old = a.copy()
    expected = a.copy()
    mask = (
        binary_dilation(
            (a & 2) != 0, structure=np.ones((2 * radius + 1,) * 2, bool), border_value=0
        )
        if radius
        else (a & 2) != 0
    )
    expected[mask] |= 2
    result = mod._adjacent_pixels(a, 2, radius, inplace)
    np.testing.assert_array_equal(a if inplace else result, expected)
    if not inplace:
        np.testing.assert_array_equal(a, old)
    else:
        assert result is None


@pytest.mark.parametrize("radius", [0, 1, 2])
def test_end_to_end(radius):
    data = np.zeros((1, 2, 3, 4), float) + 10
    data[0, 0, 0, 0] = 110
    gdq = np.zeros(data.shape, np.uint32)
    pdq = np.zeros((3, 4), np.uint32)
    sat = np.full((3, 4), 100.0)
    sdq = np.zeros((3, 4), np.uint32)
    flags = {"DO_NOT_USE": 1, "SATURATED": 2, "AD_FLOOR": 4, "NO_SAT_CHECK": 8}
    result = mod.flag_saturated_pixels(
        data, gdq, pdq, sat, sdq, 65535, flags, n_pix_grow_sat=radius
    )
    assert result[0].shape == data.shape
    assert result[0][0, 0, 0, 0] & 2
    assert result[0][0, 1, 0, 0] & 2
