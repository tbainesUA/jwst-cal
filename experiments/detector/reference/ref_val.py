import numpy as np


def _validate_saturation_inputs(
    data,
    gdq,
    pdq,
    sat_thresh,
    sat_dq,
):
    """Validate core array dimensions and compatibility."""

    if data.ndim != 4:
        raise ValueError("data must be 4-D (nint, ngroup, ny, nx)")

    if gdq.shape != data.shape:
        raise ValueError("gdq must have the same shape as data")

    if not np.issubdtype(data.dtype, np.number):
        raise TypeError("data must contain numeric values")

    if not np.issubdtype(gdq.dtype, np.unsignedinteger):
        raise TypeError("gdq must have an unsigned integer dtype")

    if not gdq.flags.writeable:
        raise ValueError("gdq must be writable")

    for name, array in (
        ("pdq", pdq),
        ("sat_thresh", sat_thresh),
        ("sat_dq", sat_dq),
    ):
        if array.ndim not in (2, 4):
            raise ValueError(f"{name} must be 2-D or 4-D")

        expected = data.shape[-2:] if array.ndim == 2 else data.shape

        if array.shape != expected:
            raise ValueError(f"{name} has shape {array.shape}; expected {expected}")

    if sat_thresh.shape != sat_dq.shape:
        raise ValueError("sat_thresh and sat_dq must have matching shapes")

    if not np.issubdtype(sat_thresh.dtype, np.number):
        raise TypeError("sat_thresh must contain numeric values")

    for name, array in (("pdq", pdq), ("sat_dq", sat_dq)):
        if not np.issubdtype(array.dtype, np.unsignedinteger):
            raise TypeError(f"{name} must have an unsigned integer dtype")
