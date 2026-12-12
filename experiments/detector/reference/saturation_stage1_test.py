import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "saturation_stage1", Path(__file__).with_name("saturation_stage1.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FLAGS = {"DO_NOT_USE": 1, "SATURATED": 2, "AD_FLOOR": 4, "NO_SAT_CHECK": 8}


def inputs(rank=2):
    data = np.array(
        [
            [
                [[10.0, 0.0, 10.0], [10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
                [[110.0, 10.0, 10.0], [10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
                [[90.0, 10.0, 10.0], [10.0, 10.0, 10.0], [10.0, 10.0, 10.0]],
            ]
        ]
    )
    gdq = np.zeros(data.shape, dtype=np.uint32)
    shape = data.shape[-2:] if rank == 2 else data.shape
    pdq = np.zeros(shape, dtype=np.uint32)
    sat = np.full(shape, 100.0, dtype=float)
    sdq = np.zeros(shape, dtype=np.uint32)
    return data, gdq, pdq, sat, sdq


@pytest.mark.parametrize("rank", [2, 4])
def test_reference_arrays_unchanged(rank):
    data, gdq, pdq, sat, sdq = inputs(rank)
    if rank == 2:
        sat[2, 2] = np.nan
    else:
        sat[:, :, 2, 2] = np.nan
    original_sat, original_sdq = sat.copy(), sdq.copy()
    result = mod.flag_saturated_pixels(
        data, gdq, pdq, sat, sdq, 65535, FLAGS, n_pix_grow_sat=0
    )
    np.testing.assert_array_equal(sat, original_sat)
    np.testing.assert_array_equal(sdq, original_sdq)
    assert np.all(result[1][..., 2, 2] & FLAGS["NO_SAT_CHECK"])
    assert np.all(result[0][0, 1:, 0, 0] & FLAGS["SATURATED"])
    assert result[0][0, 0, 0, 1] & (FLAGS["AD_FLOOR"] | FLAGS["DO_NOT_USE"]) == 5
    assert result[0][0, 1, 0, 1] == 0


@pytest.mark.parametrize("rank", [2, 4])
def test_original_equivalence(rank):
    original_path = Path(__file__).with_name("Pasted text.txt")
    orig = {}
    exec(compile(original_path.read_text(), str(original_path), "exec"), orig)
    args = inputs(rank)
    old_args = tuple(x.copy() for x in args)
    new_args = tuple(x.copy() for x in args)
    a = orig["flag_saturated_pixels"](*old_args, 65535, FLAGS, n_pix_grow_sat=0)
    b = mod.flag_saturated_pixels(*new_args, 65535, FLAGS, n_pix_grow_sat=0)
    for x, y in zip(a[:2], b[:2]):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("rank", [2, 4])
def test_read_pattern_equivalence(rank):
    original_path = Path(__file__).with_name("Pasted text.txt")
    orig = {}
    exec(compile(original_path.read_text(), str(original_path), "exec"), orig)
    args = inputs(rank)
    rp = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    a = orig["flag_saturated_pixels"](
        *(x.copy() for x in args), 65535, FLAGS, n_pix_grow_sat=0, read_pattern=rp
    )
    b = mod.flag_saturated_pixels(
        *(x.copy() for x in args), 65535, FLAGS, n_pix_grow_sat=0, read_pattern=rp
    )
    for x, y in zip(a[:2], b[:2]):
        np.testing.assert_array_equal(x, y)


def test_reject_mixed_dimensions():
    data, gdq, pdq, sat, sdq = inputs(2)
    with pytest.raises(ValueError, match="matching shapes"):
        mod.flag_saturated_pixels(
            data, gdq, pdq, np.broadcast_to(sat, data.shape), sdq, 65535, FLAGS
        )


def test_reject_bad_pattern():
    data, gdq, pdq, sat, sdq = inputs(2)
    with pytest.raises(ValueError, match="strictly increasing"):
        mod.flag_saturated_pixels(
            data, gdq, pdq, sat, sdq, 65535, FLAGS, read_pattern=[[1], [1], [3]]
        )
