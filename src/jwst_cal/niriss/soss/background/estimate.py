"""Empirical background estimators for dithered SOSS observations."""

import math
import warnings
from functools import cache

import numpy as np
from scipy import ndimage
from scipy.ndimage import generic_filter


def _nanmedian(values, axis=0):
    """Compute the median while suppressing all-NaN slice warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="All-NaN slice encountered",
            category=RuntimeWarning,
        )
        return np.nanmedian(values, axis=axis)


def _valid_samples(data, error, mask=None):
    """Identify valid measurements in an image stack."""
    data = np.asarray(data)
    error = np.asarray(error)

    if data.ndim != 3:
        raise ValueError("data must have shape (n_exposures, ny, nx).")

    if error.shape != data.shape:
        raise ValueError("error must match data.shape.")

    valid = np.isfinite(data) & np.isfinite(error) & (error > 0)

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)

        if mask.shape not in (data.shape, data.shape[1:]):
            raise ValueError("mask must match data.shape or data.shape[1:].")

        valid &= ~np.broadcast_to(mask, data.shape)

    return valid


def _combine_accepted(data, error, valid, accepted):
    """Combine accepted measurements using inverse-variance weighting."""
    accepted = accepted & valid

    safe_error = np.where(accepted, error, 1.0)
    weights = np.where(accepted, 1.0 / safe_error**2, 0.0)

    weight_sum = weights.sum(axis=0)

    numerator = (weights * np.where(accepted, data, 0.0)).sum(axis=0)

    background = np.full(data.shape[1:], np.nan, dtype=float)

    np.divide(numerator, weight_sum, out=background, where=weight_sum > 0)

    variance = np.full_like(background, np.nan)

    np.divide(1.0, weight_sum, out=variance, where=weight_sum > 0)

    n_valid = valid.sum(axis=0)
    n_accepted = accepted.sum(axis=0)

    return {
        "background": background,
        "nominal_uncertainty": np.sqrt(variance),
        "accepted_median": _nanmedian(np.where(accepted, data, np.nan)),
        "n_valid": n_valid,
        "n_accepted": n_accepted,
        "n_rejected": n_valid - n_accepted,
        "accepted": accepted,
    }


def median_sigma_clip(data, error, mask=None, sigma=3.0, maxiters=5):
    """Iteratively select samples consistent with the pixelwise median."""
    if sigma <= 0 or maxiters < 1:
        raise ValueError("Require sigma > 0 and maxiters >= 1.")

    data = np.asarray(data, dtype=float)
    error = np.asarray(error, dtype=float)

    valid = _valid_samples(data, error, mask=mask)

    accepted = valid.copy()

    for _ in range(maxiters):
        samples = np.where(accepted, data, np.nan)

        center = _nanmedian(samples)

        scatter = 1.4826022185 * _nanmedian(np.abs(samples - center[None, :, :]))

        uncertainty_floor = _nanmedian(np.where(accepted, error, np.nan))

        scale = np.fmax(scatter, uncertainty_floor)

        updated = accepted & (
            np.abs(data - center[None, :, :]) <= sigma * scale[None, :, :]
        )

        if np.array_equal(updated, accepted):
            break

        accepted = updated

    return _combine_accepted(data, error, valid, accepted)


def minimum_sigma_clip(data, error, mask=None, sigma=3.0):
    """Select measurements consistent with the minimum valid sample."""
    if sigma <= 0:
        raise ValueError("Require sigma > 0.")

    data = np.asarray(data, dtype=float)
    error = np.asarray(error, dtype=float)

    valid = _valid_samples(data, error, mask=mask)

    candidates = np.where(valid, data, np.inf)

    minimum_index = np.argmin(candidates, axis=0)
    index = minimum_index[None, :, :]

    minimum = np.take_along_axis(candidates, index, axis=0)[0]

    minimum_error = np.take_along_axis(np.where(valid, error, np.inf), index, axis=0)[0]

    has_data = valid.any(axis=0)

    minimum = np.where(has_data, minimum, 0.0)
    minimum_error = np.where(has_data, minimum_error, 1.0)

    difference_error = np.hypot(error, minimum_error[None, :, :])

    accepted = (
        valid
        & has_data[None, :, :]
        & (data - minimum[None, :, :] <= sigma * difference_error)
    )

    result = _combine_accepted(data, error, valid, accepted)

    result["minimum"] = np.where(has_data, minimum, np.nan)
    result["minimum_index"] = np.where(has_data, minimum_index, -1)

    return result


"""
Iterative masked low-order-statistic background estimator with bias correction.

For a stack of N dithered exposures, the background at each pixel is estimated
from the rank-k lowest *unmasked* sample (k=0 is the minimum). Because the
expected value of an order statistic of Gaussian draws is offset from the true
mean by a known multiple of sigma, that offset is subtracted:

    bg = x_(k:n) - E[z_(k:n)] * sigma

where n is the number of unmasked samples at that pixel and z_(k:n) is the k-th
smallest of n standard-normal draws. Sources are then detected against the
bias-corrected background, grown, added to the mask, and the estimate is
repeated until the mask stops changing.

Only numpy and the standard library are required.
"""


# --------------------------------------------------------------------------
# Order-statistic moments for a standard normal
# --------------------------------------------------------------------------
def _trapz(y, x):
    return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))


@cache
def order_stat_moments(n, k):
    """
    Mean and variance of the k-th smallest (0-indexed) of n standard-normal
    draws, via numerical integration of the order-statistic pdf.

    Examples (n=4): k=0 -> mean -1.0294, k=1 -> mean -0.2970.
    """
    if not (0 <= k < n):
        raise ValueError("need 0 <= k < n")
    x = np.linspace(-10.0, 10.0, 8001)
    erf = np.vectorize(math.erf)
    cdf = 0.5 * (1.0 + erf(x / math.sqrt(2.0)))
    pdf = np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)
    coef = math.factorial(n) / (math.factorial(k) * math.factorial(n - k - 1))
    f = coef * cdf**k * (1.0 - cdf) ** (n - k - 1) * pdf
    f /= _trapz(f, x)  # guard against small quadrature error
    mean = _trapz(x * f, x)
    var = _trapz((x - mean) ** 2 * f, x)
    return float(mean), float(var)


def _effective_rank(n_valid, rank):
    """Rank actually used when fewer than rank+1 samples are available.
    Capped at the median index so we never drift toward the contaminated top."""
    return np.minimum(rank, (n_valid - 1) // 2)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _robust_sigma_from_neighbors(img):
    """Per-image white-noise sigma from the MAD of pixel-to-pixel differences.
    Insensitive to smooth gradients and (mostly) to sparse sources."""
    d = np.concatenate(
        [
            (img[:, 1:] - img[:, :-1]).ravel(),
            (img[1:, :] - img[:-1, :]).ravel(),
        ]
    )
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan
    mad = np.median(np.abs(d - np.median(d)))
    return 1.4826 * mad / math.sqrt(2.0)


def _grow_mask(m, grow):
    """Binary dilation by a rectangular footprint using shifts (numpy only).
    grow = (gy, gx): half-widths in pixels along axis 0 (y) and axis 1 (x)."""
    gy, gx = int(grow[0]), int(grow[1])
    if gy == 0 and gx == 0:
        return m.copy()
    out = m.copy()
    ny, nx = m.shape
    for dy in range(-gy, gy + 1):
        for dx in range(-gx, gx + 1):
            if dy == 0 and dx == 0:
                continue
            ys = slice(max(dy, 0), ny + min(dy, 0))
            yd = slice(max(-dy, 0), ny + min(-dy, 0))
            xs = slice(max(dx, 0), nx + min(dx, 0))
            xd = slice(max(-dx, 0), nx + min(-dx, 0))
            out[yd, xd] |= m[ys, xs]
    return out


def _order_estimate(images, sig, bad, rank):
    """
    Bias-corrected rank-k estimate per pixel from unmasked samples.

    Returns bg, bg_sigma, n_valid, sig_pix (all 2-D). Pixels with no valid
    samples are NaN in bg and bg_sigma.
    """
    n_frames = images.shape[0]
    valid = ~bad
    n_valid = valid.sum(axis=0)

    srt = np.sort(np.where(valid, images, np.inf), axis=0)
    k_eff = _effective_rank(n_valid, rank)
    k_idx = np.clip(k_eff, 0, n_frames - 1)
    pick = np.take_along_axis(srt, k_idx[None], axis=0)[0]

    # Lookup tables indexed by n_valid (0..N); k derived from n via k_eff.
    bias_tab = np.zeros(n_frames + 1)
    var_tab = np.zeros(n_frames + 1)
    for n in range(1, n_frames + 1):
        k = int(min(rank, (n - 1) // 2))
        bias_tab[n], var_tab[n] = order_stat_moments(n, k)
    bias = bias_tab[n_valid]
    varf = var_tab[n_valid]

    # Per-pixel sigma: mean of the sigmas of the valid samples.
    with np.errstate(invalid="ignore", divide="ignore"):
        sig_pix = np.where(valid, sig, 0.0).sum(axis=0) / n_valid

    bg = pick - bias * sig_pix
    bg_sigma = np.sqrt(varf) * sig_pix

    none = n_valid == 0
    bg = np.where(none, np.nan, bg)
    bg_sigma = np.where(none, np.nan, bg_sigma)
    return bg, bg_sigma, n_valid, sig_pix


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
# def masked_order_stat_background(
#     images,
#     errors=None,
#     mask=None,
#     rank=0,
#     nsig_high=2.0,
#     nsig_low=5.0,
#     grow=(1, 1),
#     max_iter=6,
#     final="order",
#     fill_fallback=True,
#     verbose=False,
# ):
#     """
#     Estimate a 2-D sky background from a stack of dithered exposures.

#     Parameters
#     ----------
#     images : (N, ny, nx) array
#         Exposure stack, already on a common pixel grid and common flux scale.
#         (Dithered data must be background-level normalised, NOT shifted:
#         each pixel must see sky in the same detector frame.)
#     errors : (N, ny, nx) array, optional
#         1-sigma uncertainty per pixel (e.g. sqrt of VAR_RNOISE+VAR_POISSON).
#         If None, a per-exposure white-noise sigma is estimated from the MAD of
#         pixel-to-pixel differences.
#     mask : (N, ny, nx) bool array, optional
#         True = bad pixel (DQ flags, known trace footprint, etc.).
#     rank : int
#         0 = minimum, 1 = second-lowest, ... Falls back to a lower rank where
#         too few valid samples remain. rank=1 is more robust to spurious low
#         outliers but noisier-biased; with N=4, rank=0 or 1 is typical.
#     nsig_high, nsig_low : float
#         Clip thresholds on residual / sqrt(sigma^2 + sigma_bg^2). Tight on the
#         high side (sources are positive), loose on the low side.
#     grow : (gy, gx)
#         Half-widths in pixels used to dilate the source mask. Set the larger
#         value along the direction in which traces extend / wings spread.
#     max_iter : int
#         Maximum detect-mask-re-estimate iterations.
#     final : {"order", "mean"}
#         "order": final answer is the bias-corrected order statistic of the
#         unmasked samples. "mean": final answer is the plain mean of unmasked
#         samples (lower noise; relies on the mask being good).
#     fill_fallback : bool
#         Where every frame is masked, fall back to the order-statistic estimate
#         made with only the *input* mask (no source mask). Returned in
#         `fallback`. If False those pixels stay NaN.

#     Returns
#     -------
#     dict with keys
#         bg        (ny, nx)    background estimate
#         bg_err    (ny, nx)    approximate 1-sigma uncertainty on bg
#         mask      (N, ny, nx) final bad-pixel mask (input + detected sources)
#         n_valid   (ny, nx)    number of unmasked samples used per pixel
#         fallback  (ny, nx)    True where the fallback estimate was used
#         n_iter    int         iterations performed
#     """
#     images = np.asarray(images, dtype=float)
#     if images.ndim != 3:
#         raise ValueError("images must have shape (N, ny, nx)")
#     n_frames = images.shape[0]
#     if n_frames < 2:
#         raise ValueError("need at least 2 exposures")

#     bad0 = ~np.isfinite(images)
#     if mask is not None:
#         bad0 |= np.asarray(mask, dtype=bool)

#     if errors is not None:
#         errors = np.asarray(errors, dtype=float)
#         bad0 |= ~np.isfinite(errors) | (errors <= 0)
#         sig = np.where(bad0, np.nan, errors)
#     else:
#         s = np.array(
#             [
#                 _robust_sigma_from_neighbors(np.where(bad0[i], np.nan, images[i]))
#                 for i in range(n_frames)
#             ]
#         )
#         sig = np.broadcast_to(s[:, None, None], images.shape).copy()
#     sig = np.where(np.isfinite(sig), sig, 0.0)

#     if final not in ("order", "mean"):
#         raise ValueError("final must be 'order' or 'mean'")

#     bad = bad0.copy()
#     n_iter = 0
#     for it in range(max_iter):
#         n_iter = it + 1
#         bg, bg_sig, n_valid, _ = _order_estimate(images, sig, bad, rank)

#         resid = images - bg[None]
#         tot = np.sqrt(sig**2 + bg_sig[None] ** 2)
#         with np.errstate(invalid="ignore"):
#             flagged = (resid > nsig_high * tot) | (resid < -nsig_low * tot)
#         flagged &= ~bad0

#         new = np.empty_like(bad)
#         for i in range(n_frames):
#             new[i] = _grow_mask(flagged[i], grow)
#         new |= bad  # masks only grow -> guaranteed convergence

#         n_new = int(new.sum() - bad.sum())
#         if verbose:
#             print(
#                 f"iter {n_iter}: +{n_new} masked samples, "
#                 f"{int((new.all(axis=0)).sum())} pixels fully masked"
#             )
#         bad = new
#         if n_new == 0:
#             break

#     # ---- final estimate with the converged mask ----
#     bg_o, bg_sig_o, n_valid, sig_pix = _order_estimate(images, sig, bad, rank)

#     if final == "order":
#         bg, bg_err = bg_o, bg_sig_o
#     else:
#         valid = ~bad
#         with np.errstate(invalid="ignore", divide="ignore"):
#             bg = np.where(valid, images, 0.0).sum(axis=0) / n_valid
#             bg_err = sig_pix / np.sqrt(n_valid)
#         bg = np.where(n_valid == 0, np.nan, bg)
#         bg_err = np.where(n_valid == 0, np.nan, bg_err)

#     fallback = np.zeros(bg.shape, dtype=bool)
#     if fill_fallback:
#         holes = n_valid == 0
#         if holes.any():
#             bg_f, bg_sig_f, _, _ = _order_estimate(images, sig, bad0, rank)
#             bg = np.where(holes, bg_f, bg)
#             bg_err = np.where(holes, bg_sig_f, bg_err)
#             fallback = holes

#     return dict(
#         bg=bg,
#         bg_err=bg_err,
#         mask=bad,
#         n_valid=n_valid,
#         fallback=fallback,
#         n_iter=n_iter,
#     )


def detect_sources_hysteresis(
    significance,
    valid,
    high=4.0,
    low=2.0,
    grow=(2, 2),
):
    """
    Detect positive source contamination using hysteresis thresholding.

    Strong detections seed connected regions of weaker positive signal.
    Optional binary dilation expands the final source footprints.

    Parameters
    ----------
    significance : ndarray, shape (ny, nx)
        Residual significance image.
    valid : ndarray of bool
        Pixels eligible for source detection.
    high, low : float
        Positive significance thresholds, with high > low.
    grow : tuple of int
        Final binary dilation half-widths (y, x).

    Returns
    -------
    detected : ndarray of bool
        Final detected source mask.
    seeds : ndarray of bool
        High-confidence detections before propagation.
    """
    if not 0 < low < high:
        raise ValueError("Require 0 < low < high")

    seeds = (significance > high) & valid
    candidates = (significance > low) & valid

    # Grow seeds only through connected low-threshold candidates.
    structure = ndimage.generate_binary_structure(2, 2)

    detected = ndimage.binary_propagation(
        seeds,
        structure=structure,
        mask=candidates,
    )

    # Optional dilation of confirmed source footprints.
    gy, gx = grow

    if gy > 0 or gx > 0:
        footprint = np.ones(
            (2 * gy + 1, 2 * gx + 1),
            dtype=bool,
        )
        detected = ndimage.binary_dilation(
            detected,
            structure=footprint,
        )

    return detected, seeds


def masked_order_stat_background(
    images,
    errors=None,
    bad_mask=None,
    source_mask=None,
    rank=0,
    nsig_high=3.0,
    nsig_low=5.0,
    nsig_grow=2.0,
    grow=(2, 2),
    max_iter=6,
    final="mean",
    fill_method="nan",
    fill_size=3,
    verbose=False,
):
    """
    Estimate a 2-D sky background from dithered exposures using iterative,
    masked, bias-corrected order statistics.

    Parameters
    ----------
    images : ndarray, shape (N, ny, nx)
        Dithered exposures on a common detector grid and flux scale.
        Exposures must not be spatially aligned to their sources.
    errors : ndarray, optional
        Per-pixel 1-sigma uncertainties, same shape as images.
        If None, estimate a white-noise sigma for each exposure.
    bad_mask : ndarray of bool, optional
        Static bad-pixel mask, same shape as images. True = invalid.
        Never dilated or modified.
    source_mask : ndarray of bool, optional
        Initial source-contamination mask, same shape as images.
        True = contaminated. Preserved without dilation.
    rank : int, default 0
        Order-statistic rank (0 = minimum, 1 = second-lowest).
        Automatically reduced when fewer valid samples remain.
    nsig_high, nsig_low : float
        Positive and negative residual detection thresholds.
    grow : tuple of int, default (2, 2)
        Dilation half-widths (y, x) for newly detected sources.
    max_iter : int, default 6
        Maximum source-detection iterations.
    final : {"order", "mean"}
        Final background estimator after source masking.
    fill_method : {"nan", "median"}
        Method for pixels with no remaining valid samples.
        "nan" leaves them undefined.
        "median" fills from nearby finite background pixels.
    fill_size : int, default 3
        Odd spatial window size for local median filling.
    verbose : bool
        Print iteration diagnostics.

    Returns
    -------
    dict
        bg : ndarray
            Estimated sky background.
        bg_err : ndarray
            Approximate 1-sigma background uncertainty.
        bad_mask : ndarray
            Static invalid-pixel mask.
        source_mask : ndarray
            User-supplied source mask.
        detected_mask : ndarray
            Additional source contamination detected iteratively.
        n_valid : ndarray
            Number of valid exposure samples per pixel.
        filled : ndarray
            Pixels filled by local interpolation.
        n_iter : int
            Number of iterations performed.
    """
    images = np.asarray(images, dtype=float)

    if images.ndim != 3:
        raise ValueError("images must have shape (N, ny, nx)")

    n_frames = images.shape[0]

    if n_frames < 4:
        raise ValueError("at least 4 exposures are required")

    if not isinstance(rank, (int, np.integer)) or rank < 0 or rank >= n_frames:
        raise ValueError("rank must satisfy 0 <= rank < N")

    if final not in ("order", "mean"):
        raise ValueError("final must be 'order' or 'mean'")

    if fill_method not in ("nan", "median"):
        raise ValueError("fill_method must be 'nan' or 'median'")

    if fill_size < 1 or fill_size % 2 == 0:
        raise ValueError("fill_size must be a positive odd integer")

    if max_iter < 0:
        raise ValueError("max_iter must be nonnegative")

    # ---------------------------------------------------------------
    # 1. Initialize immutable input masks
    # ---------------------------------------------------------------
    def prepare_mask(value, name):
        if value is None:
            return np.zeros(images.shape, dtype=bool)

        value = np.asarray(value, dtype=bool)

        if value.shape != images.shape:
            raise ValueError(f"{name} must have shape {images.shape}")

        return value.copy()

    bad = prepare_mask(bad_mask, "bad_mask")
    source = prepare_mask(source_mask, "source_mask")

    bad |= ~np.isfinite(images)

    # ---------------------------------------------------------------
    # 2. Prepare uncertainties
    # ---------------------------------------------------------------
    if errors is not None:
        errors = np.asarray(errors, dtype=float)

        if errors.shape != images.shape:
            raise ValueError("errors must have the same shape as images")

        bad |= ~np.isfinite(errors) | (errors <= 0)
        sig = np.where(bad, 0.0, errors)

    else:
        s = np.array(
            [
                _robust_sigma_from_neighbors(np.where(bad[i], np.nan, images[i]))
                for i in range(n_frames)
            ]
        )

        if not np.all(np.isfinite(s) & (s > 0)):
            raise ValueError(
                "Could not estimate positive noise for every exposure; "
                "provide errors explicitly."
            )

        sig = np.broadcast_to(s[:, None, None], images.shape).copy()

        sig[bad] = 0.0

    # # ---------------------------------------------------------------
    # # 3. Iteratively detect source contamination
    # # ---------------------------------------------------------------
    detected = np.zeros(images.shape, dtype=bool)
    n_iter = 0

    for it in range(max_iter):
        n_iter = it + 1

        fit_mask = bad | source | detected

        bg, bg_sig, _, _ = _order_estimate(images, sig, fit_mask, rank)

        resid = images - bg[None]
        tot = np.sqrt(sig**2 + bg_sig[None] ** 2)

        with np.errstate(invalid="ignore", divide="ignore"):
            flagged = (resid > nsig_high * tot) | (resid < -nsig_low * tot)

        # Only search for new contamination among valid samples.
        flagged &= ~fit_mask
        flagged &= np.isfinite(resid) & (tot > 0)

        # Dilate only the newly detected source pixels.
        grown = np.stack([_grow_mask(flagged[i], grow) for i in range(n_frames)])

        # Preserve input masks; update detected sources only.
        updated = detected | (grown & ~bad & ~source)

        n_new = int(np.count_nonzero(updated & ~detected))

        if verbose:
            n_full = int(np.count_nonzero((bad | source | updated).all(axis=0)))
            print(
                f"iter {n_iter}: +{n_new} source-masked samples, "
                f"{n_full} fully masked pixels"
            )

        detected = updated

        if n_new == 0:
            break

    # ---------------------------------------------------------------
    # 3. Iteratively detect source contamination (hysteresis)
    # ---------------------------------------------------------------
    # detected = np.zeros(images.shape, dtype=bool)
    # n_iter = 0

    # for it in range(max_iter):
    #     n_iter = it + 1

    #     fit_mask = bad | source | detected

    #     bg, bg_sig, _, _ = _order_estimate(images, sig, fit_mask, rank)

    #     resid = images - bg[None]
    #     tot = np.sqrt(sig**2 + bg_sig[None] ** 2)

    #     with np.errstate(invalid="ignore", divide="ignore"):
    #         significance = resid / tot

    #     valid = ~fit_mask & np.isfinite(significance) & (tot > 0)

    #     new_detected = np.zeros_like(detected)
    #     n_seeds = 0

    #     for i in range(n_frames):
    #         mask_i, seeds_i = detect_sources_hysteresis(
    #             significance[i],
    #             valid[i],
    #             high=nsig_high,
    #             low=nsig_grow,
    #             grow=grow,
    #         )

    #         new_detected[i] = mask_i
    #         n_seeds += int(seeds_i.sum())

    #     # Never add bad pixels or supplied source-mask pixels
    #     # to the independently tracked detection mask.
    #     new_detected &= ~bad & ~source

    #     updated = detected | new_detected

    #     n_new = int(np.count_nonzero(updated & ~detected))

    #     if verbose:
    #         n_full = int(np.count_nonzero((bad | source | updated).all(axis=0)))
    #         print(
    #             f"iter {n_iter}: "
    #             f"{n_seeds} strong seeds, "
    #             f"+{n_new} source-masked samples, "
    #             f"{n_full} fully masked pixels"
    #         )

    #     detected = updated

    #     if n_new == 0:
    #         break

    # ---------------------------------------------------------------
    # 4. Final background estimate
    # ---------------------------------------------------------------
    fit_mask = bad | source | detected

    bg_o, bg_sig_o, n_valid, sig_pix = _order_estimate(images, sig, fit_mask, rank)

    if final == "order":
        bg = bg_o
        bg_err = bg_sig_o

    else:
        valid = ~fit_mask

        with np.errstate(invalid="ignore", divide="ignore"):
            bg = np.where(valid, images, 0.0).sum(axis=0) / n_valid

            bg_err = sig_pix / np.sqrt(n_valid)

        bg = np.where(n_valid > 0, bg, np.nan)
        bg_err = np.where(n_valid > 0, bg_err, np.nan)

    # ---------------------------------------------------------------
    # 5. Optional local median filling
    # ---------------------------------------------------------------
    filled = np.zeros(bg.shape, dtype=bool)

    if fill_method == "median":
        holes = n_valid == 0

        if np.any(holes):

            def finite_median(values):
                values = values[np.isfinite(values)]
                return np.median(values) if values.size else np.nan

            local = generic_filter(
                bg,
                finite_median,
                size=fill_size,
                mode="constant",
                cval=np.nan,
            )

            filled = holes & np.isfinite(local)
            bg[filled] = local[filled]

            # No reliable uncertainty is assigned to interpolated pixels.
            bg_err[filled] = np.nan

    return {
        "bg": bg,
        "bg_err": bg_err,
        "bad_mask": bad,
        "source_mask": source,
        "detected_mask": detected,
        "n_valid": n_valid,
        "filled": filled,
        "n_iter": n_iter,
    }


# examples
# res = masked_order_stat_background(
#     images[:, -256:, :],
#     errors=backgrounds[1].err[:, 0, -256:],
#     bad_mask=backgrounds[1].dq[:, 0, -256:] > 0,
#     source_mask=None,
#     rank=0,
#     nsig_high=2.5,
#     nsig_low=5.0,
#     nsig_grow=1.0,
#     grow=(1, 1),
#     max_iter=6,
#     final="mean",
#     fill_method="nan",
#     verbose=True,
# )

# bg = res["bg"]
