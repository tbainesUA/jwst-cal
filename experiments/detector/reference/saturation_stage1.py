import logging

import numpy as np
from scipy import ndimage

log = logging.getLogger(__name__)


__all__ = ["flag_saturated_pixels"]


def flag_saturated_pixels(
    data,
    gdq,
    pdq,
    sat_thresh,
    sat_dq,
    atod_limit,
    dqflags,
    n_pix_grow_sat=1,
    zframe=None,
    read_pattern=None,
    bias=None,
):
    """
    Flag saturated pixels.

    Apply flagging for saturation based on threshold values stored in the
    saturation reference file data `sat_thresh` and A/D floor based on testing
    for 0 DN values. For A/D floor flagged groups, the DO_NOT_USE flag is also
    set.

    Some input arrays may be provided as 2-D arrays, intended to match
    all integrations and all groups, or 4-D arrays that may have different
    values for each integration and group.  4-D arrays are intended to support
    multi-striping modes which may sample different detector regions in
    each integration.

    Parameters
    ----------
    data : np.ndarray
        4-D science array (nint, ngroup, ny, nx).

    gdq : np.ndarray
        4-D group dq array (nint, ngroup, ny, nx).

    pdq : np.ndarray
        2-D pixel dq array matching the image dimensions (ny, nx).
        Alternately, a 4-D array may be provided,
        matching the data dimensions (nint, ngroup, ny, nx).

    sat_thresh : np.ndarray
        2-D pixel-wise threshold for saturation, matching the image
        dimensions (ny, nx). Alternately, a 4-D array may
        be provided, matching the data dimensions (nint, ngroup, ny, nx).

    sat_dq : np.ndarray
        Data quality flags associated with `sat_thresh`.

    atod_limit : int
        Hard DN limit of 16-bit A-to-D converter.

    dqflags : dict
        A dictionary with at least the following keywords:
        DO_NOT_USE, SATURATED, AD_FLOOR, NO_SAT_CHECK
        providing a mapping between flag names and their integer values.

    n_pix_grow_sat : int
        Number of pixels that each flagged saturated pixel should be 'grown',
        to account for charge spilling. Default is 1.

    zframe : np.ndarray
        The ZEROFRAME 3-D array.

    read_pattern : List[List[float or int]] or None
        The times or indices of the frames composing each group.

    bias : np.ndarray
        2-D superbias array (ny, nx) for use in group 2 saturation flagging
        for frame-averaged groups. Alternately, a 4-D array may
        be provided, matching the data dimensions (nint, ngroup, ny, nx).

    Returns
    -------
    gdq : np.ndarray
        Updated 4-D group dq array

    pdq : np.ndarray
        Updated pixel dq array
    """
    _validate_saturation_inputs(
        data,
        gdq,
        pdq,
        sat_thresh,
        sat_dq,
        atod_limit,
        dqflags,
        n_pix_grow_sat,
        zframe,
        read_pattern,
        bias,
    )
    nints, ngroups, nrows, ncols = data.shape
    dnu = int(dqflags["DO_NOT_USE"])
    saturated = int(dqflags["SATURATED"])
    ad_floor = int(dqflags["AD_FLOOR"])
    no_sat_check = int(dqflags["NO_SAT_CHECK"])

    # Work with private reference copies; the caller's arrays are read-only inputs.
    sat_thresh, sat_dq, no_sat_check_mask = _prepare_saturation_thresholds(
        sat_thresh,
        sat_dq,
        no_sat_check,
        atod_limit,
    )

    # If no bias is provided set it to zero
    if bias is None:
        bias = 0.0

    for ints in range(nints):
        # Work forward through the groups for initial pass at saturation

        # We want to flag saturation in all subsequent groups after
        # the one in which it was found.  Use this boolean array to
        # keep a running tally of pixels that have saturated.
        previously_saturated = np.zeros(shape=(nrows, ncols), dtype="bool")

        for group in range(ngroups):
            plane = data[ints, group, :, :]

            # for saturation, the flag is set in the current plane
            # and all following planes.

            # Update the running tally of all pixels that have ever
            # experienced saturation to account for this.
            if sat_thresh.ndim == 4:
                previously_saturated |= plane >= sat_thresh[ints, group, :, :]
            else:
                previously_saturated |= plane >= sat_thresh

            flagarray = (previously_saturated * saturated).astype(np.uint32)

            gdq[ints, group, :, :] |= flagarray

            # for A/D floor, the flag is only set of the current plane
            flaglowarray = ((plane <= 0) * (ad_floor | dnu)).astype(np.uint32)

            gdq[ints, group, :, :] |= flaglowarray

            del flagarray
            del flaglowarray

        # Work backward through the groups for a second pass at saturation
        # This is to flag things that actually saturated in prior groups but
        # were not obvious because of group averaging

        for group in range(ngroups - 2, -1, -1):
            plane = data[ints, group, :, :]
            thisdq = gdq[ints, group, :, :]
            nextdq = gdq[ints, group + 1, :, :]

            # Determine the dilution factor due to group averaging

            # No point in this step if the dilution factor is 1.  In
            # that case, there is no way that we would have missed
            # saturation before but flag it now, since the threshold
            # would be the same.

            if read_pattern is not None:
                # Single value dilution factor for this group
                dilution_factor = np.mean(read_pattern[group]) / read_pattern[group][-1]
                if dilution_factor == 1:
                    continue
                # Broadcast to array size
                dilution_factor = np.where(no_sat_check_mask, 1, dilution_factor)
            else:
                dilution_factor = 1
                continue

            # Find where this plane looks like it might saturate given
            # the dilution factor, *and* this group did not already get
            # flagged as saturated or do not use, *and* the next group
            # was flagged as saturated.  Result of the line below is a
            # boolean array.
            if sat_thresh.ndim == 4:
                partial_sat = (
                    (
                        plane
                        >= sat_thresh[ints, group, :, :]
                        * dilution_factor[ints, group, :, :]
                    )
                    & (thisdq & (saturated | dnu) == 0)
                    & (nextdq & saturated != 0)
                )
            else:
                partial_sat = (
                    (plane >= sat_thresh * dilution_factor)
                    & (thisdq & (saturated | dnu) == 0)
                    & (nextdq & saturated != 0)
                )

            flagarray = (partial_sat * saturated).astype(np.uint32)

            # Add them to the gdq array
            gdq[ints, group, :, :] |= flagarray

        # Add an additional pass to look for things saturating in the second group
        # that can be particularly tricky to identify
        if (read_pattern is not None) & (ngroups > 2):
            if not np.isscalar(bias) and bias.ndim == 4:
                bias_grp2 = bias[ints, 0, :, :]
            else:
                bias_grp2 = bias

            if sat_thresh.ndim == 4:
                sat_thresh_grp2 = sat_thresh[ints, 0, :, :]
            else:
                sat_thresh_grp2 = sat_thresh

            dq2 = gdq[ints, 1, :, :]
            dq3 = gdq[ints, 2, :, :]

            # Identify groups which we wouldn't expect to saturate by the third group,
            # on the basis of the first group
            scigp1 = data[ints, 0, :, :] - bias_grp2
            mask = (
                (scigp1 / np.mean(read_pattern[0])) * read_pattern[2][-1]
            ) + bias_grp2 < sat_thresh_grp2

            # Identify groups with suspiciously large values in the second group
            # by comparing the change between group 1 and 2 to the dynamic range between
            # the group 1 and saturation threshold.  Flag any differences sufficiently large
            # that they could come from a saturating event in the last frame of the group.
            scigp2 = data[ints, 1, :, :] - data[ints, 0, :, :]
            mask &= scigp2 > (sat_thresh_grp2 - data[ints, 0, :, :]) / len(
                read_pattern[1]
            )

            # Identify groups that are saturated in the third group but not yet flagged in the second
            gp3mask = (np.bitwise_and(dq3, saturated) != 0) & (
                np.bitwise_and(dq2, saturated) == 0
            )
            mask &= gp3mask

            # Flag the 2nd group for the pixels passing that gauntlet
            flagarray = (mask * saturated).astype(np.uint32)

            # Add them to the gdq array
            np.bitwise_or(gdq[ints, 1, :, :], flagarray, gdq[ints, 1, :, :])

        # flag any pixels that border saturated pixels (not A/D floor pix)
        if n_pix_grow_sat > 0:
            for group in range(ngroups):
                gdq_slice = gdq[ints, group, :, :]
                _adjacent_pixels(gdq_slice, saturated, n_pix_grow_sat, inplace=True)

        # Check ZEROFRAME.
        if zframe is not None:
            plane = zframe[ints, :, :]
            if sat_thresh.ndim == 4:
                thresh = sat_thresh[ints, 0, :, :]
            else:
                thresh = sat_thresh
            flagarray, flaglowarray = _plane_saturation(plane, thresh, dqflags)
            zdq = flagarray | flaglowarray
            if n_pix_grow_sat > 0:
                _adjacent_pixels(zdq, saturated, n_pix_grow_sat, inplace=True)
            plane[zdq != 0] = 0.0
            zframe[ints] = plane

    n_sat = np.any(np.any(np.bitwise_and(gdq, saturated), axis=0), axis=0).sum()
    log.info("Detected %i saturated pixels", n_sat)
    n_floor = np.any(np.any(np.bitwise_and(gdq, ad_floor), axis=0), axis=0).sum()
    log.info("Detected %i A/D floor pixels", n_floor)

    pdq = np.bitwise_or(pdq, sat_dq)

    return gdq, pdq, zframe


def _validate_saturation_inputs(
    data,
    gdq,
    pdq,
    sat_thresh,
    sat_dq,
    atod_limit,
    dqflags,
    n_pix_grow_sat,
    zframe,
    read_pattern,
    bias,
):
    """Validate the supported array contracts without modifying inputs."""
    arrays = {
        "data": data,
        "gdq": gdq,
        "pdq": pdq,
        "sat_thresh": sat_thresh,
        "sat_dq": sat_dq,
    }
    for name, array in arrays.items():
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name} must be a numpy.ndarray")

    if data.ndim != 4 or any(n == 0 for n in data.shape):
        raise ValueError("data must be a nonempty 4-D array (nint, ngroup, ny, nx)")
    if not np.issubdtype(data.dtype, np.number) or np.iscomplexobj(data):
        raise TypeError("data must have a real numeric dtype")
    if gdq.shape != data.shape:
        raise ValueError("gdq must have the same shape as data")
    if not np.issubdtype(gdq.dtype, np.unsignedinteger):
        raise TypeError("gdq must have an unsigned integer dtype")
    if not gdq.flags.writeable:
        raise ValueError("gdq must be writable")

    image_shape = data.shape[-2:]
    for name, array in (("sat_thresh", sat_thresh), ("sat_dq", sat_dq), ("pdq", pdq)):
        if array.ndim not in (2, 4):
            raise ValueError(f"{name} must be 2-D or 4-D")
        expected = image_shape if array.ndim == 2 else data.shape
        if array.shape != expected:
            raise ValueError(f"{name} must have shape {expected}")
    # The current implementation combines these arrays elementwise and
    # indexes the threshold/DQ mask together. No mixed-rank broadcasting.
    if sat_thresh.shape != sat_dq.shape or pdq.shape != sat_dq.shape:
        raise ValueError("sat_thresh, sat_dq and pdq must have matching shapes")
    if not np.issubdtype(sat_thresh.dtype, np.floating):
        raise TypeError("sat_thresh must have a floating-point dtype")
    for name, array in (("sat_dq", sat_dq), ("pdq", pdq)):
        if not np.issubdtype(array.dtype, np.unsignedinteger):
            raise TypeError(f"{name} must have an unsigned integer dtype")

    required = ("DO_NOT_USE", "SATURATED", "AD_FLOOR", "NO_SAT_CHECK")
    flags = []
    for name in required:
        if name not in dqflags:
            raise ValueError(f"Missing DQ flag: {name}")
        value = dqflags[name]
        if not isinstance(value, (int, np.integer)) or isinstance(
            value, (bool, np.bool_)
        ):
            raise TypeError(f"DQ flag {name} must be an integer")
        value = int(value)
        if value <= 0 or value & (value - 1):
            raise ValueError(f"DQ flag {name} must be a positive single bit")
        flags.append(value)
    if len(set(flags)) != len(flags):
        raise ValueError("DQ flags must use distinct bits")
    for name, dtype in (
        ("gdq", gdq.dtype),
        ("pdq", pdq.dtype),
        ("sat_dq", sat_dq.dtype),
    ):
        max_flag = max(flags[:3] if name == "gdq" else flags)
        if max_flag > np.iinfo(dtype).max:
            raise ValueError(f"DQ flags cannot be represented in {name}")

    if not isinstance(
        atod_limit, (int, float, np.integer, np.floating)
    ) or not np.isfinite(atod_limit):
        raise ValueError("atod_limit must be a finite number")
    if atod_limit + 1 <= atod_limit or not np.isfinite(atod_limit + 1):
        raise ValueError("atod_limit + 1 must be representable")
    if not isinstance(n_pix_grow_sat, (int, np.integer)) or isinstance(
        n_pix_grow_sat, (bool, np.bool_)
    ):
        raise TypeError("n_pix_grow_sat must be an integer")
    if n_pix_grow_sat < 0:
        raise ValueError("n_pix_grow_sat must be nonnegative")

    if zframe is not None:
        if not isinstance(zframe, np.ndarray) or zframe.shape != (
            data.shape[0],
            *image_shape,
        ):
            raise ValueError("zframe must have shape (nint, ny, nx)")
        if not np.issubdtype(zframe.dtype, np.number) or not zframe.flags.writeable:
            raise TypeError("zframe must be a writable numeric array")
    if bias is not None and not np.isscalar(bias):
        if not isinstance(bias, np.ndarray):
            raise TypeError("bias must be scalar or ndarray")
        if bias.shape not in (image_shape, data.shape):
            raise ValueError("bias must have shape (ny, nx) or data.shape")
        if not np.issubdtype(bias.dtype, np.number):
            raise TypeError("bias must be numeric")

    if read_pattern is not None:
        if len(read_pattern) != data.shape[1]:
            raise ValueError("read_pattern must contain one sequence per group")
        previous_last = -np.inf
        for group, frames in enumerate(read_pattern):
            times = np.asarray(frames)
            if (
                times.ndim != 1
                or times.size == 0
                or not np.issubdtype(times.dtype, np.number)
            ):
                raise ValueError(
                    f"read_pattern[{group}] must be a nonempty numeric 1-D sequence"
                )
            if not np.all(np.isfinite(times)) or times[-1] <= 0:
                raise ValueError(
                    f"read_pattern[{group}] must have finite times and a positive final time"
                )
            if np.any(np.diff(times) <= 0) or times[0] <= previous_last:
                raise ValueError(
                    "read_pattern times must be strictly increasing across groups"
                )
            previous_last = times[-1]


def _prepare_saturation_thresholds(sat_thresh, sat_dq, no_sat_check, atod_limit):
    """Return private reference copies and the effective NO_SAT_CHECK mask.

    Preserve the original comparison rule: NaN thresholds are disabled,
    and disabled thresholds are replaced with atod_limit + 1.
    """
    thresholds = sat_thresh.copy()
    reference_dq = sat_dq.copy()
    nan_mask = np.isnan(thresholds)
    reference_dq[nan_mask] |= no_sat_check
    no_check = (reference_dq & no_sat_check) != 0
    thresholds[no_check] = atod_limit + 1
    return thresholds, reference_dq, no_check


def _adjacent_pixels(plane_gdq, saturated, n_pix_grow_sat=1, inplace=False):
    """
    Flag pixels adjacent to saturated pixels.

    Parameters
    ----------
    plane_gdq : np.ndarray
        The data quality flags of the current.

    saturated : uint8
        The saturation flag.

    n_pix_grow_sat : int
        Number of pixels that each flagged saturated pixel should be 'grown',
        to account for charge spilling. Default is 1.

    inplace : bool
        Update plane_gdq in place, returning None?  Default False.

    Returns
    -------
    sat_pix : np.ndarray
        The saturated pixels in the current plane.
    """  # noqa: D205
    if n_pix_grow_sat < 0:
        raise ValueError("n_pix_grow_sat must be nonnegative")
    if plane_gdq.ndim != 2:
        raise ValueError("plane_gdq must be 2-D")

    result = plane_gdq if inplace else plane_gdq.copy()
    if n_pix_grow_sat == 0:
        return None if inplace else result

    # Square (Chebyshev) neighborhood, including image boundaries.
    sat_mask = (plane_gdq & saturated) != 0
    expanded = ndimage.maximum_filter(
        sat_mask, size=2 * n_pix_grow_sat + 1, mode="constant", cval=0
    )
    result[expanded] |= saturated
    return None if inplace else result


def _plane_saturation(plane, sat_thresh, dqflags):
    """
    Check a 2D plane for saturation and A/D floor.

    Parameters
    ----------
    plane : np.ndarray, 2D float
        The plane to check for saturation and A/D floor.

    sat_thresh : np.ndarray
        Pixel-wise threshold for saturation, same shape `data`.

    dqflags : dict
        A dictionary with at least the following keywords:
        DO_NOT_USE, SATURATED, AD_FLOOR, NO_SAT_CHECK

    Returns
    -------
    flagarray : np.ndarray, 2D uint32
        The saturation flag array.

    flaglowarray : np.ndarray, 2D uint32
        The A/D floor flag array.
    """  # noqa: D205
    donotuse = dqflags["DO_NOT_USE"]
    saturated = dqflags["SATURATED"]
    ad_floor = dqflags["AD_FLOOR"]

    flagarray = np.zeros(plane.shape, dtype=np.uint32)
    flaglowarray = np.zeros(plane.shape, dtype=np.uint32)

    # Update the 4D gdq array with the saturation flag.
    # check for saturation
    flagarray[:, :] = np.where(plane[:, :] >= sat_thresh, saturated, 0)

    # check for A/D floor
    flaglowarray[:, :] = np.where(plane[:, :] <= 0, ad_floor | donotuse, 0)

    return flagarray, flaglowarray


# from jwst.pipeline import Detector1Pipeline

# from jwst_cal.saturation.step import CustomSaturationStep


# class CustomDetector1Pipeline(Detector1Pipeline):
#     """Detector1Pipeline using our custom saturation algorithm."""

#     step_defs = {
#         **Detector1Pipeline.step_defs,
#         "saturation": CustomSaturationStep,
#     }
