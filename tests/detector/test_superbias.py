import numpy as np

from jwst-cal.detector.superbias import estimate_reset_level


def test_reset_level_exact_ramps():
    times = np.arange(1, 6, dtype=float)

    intercepts = np.array([100.0, 102.0, 104.0])
    slopes = np.array([2.0, 3.0, 4.0])

    data = (
        intercepts[:, None, None, None]
        + slopes[:, None, None, None] * times[None, :, None, None]
    )

    data = np.broadcast_to(data, (3, 5, 4, 6))

    result = estimate_reset_level(data, times)

    np.testing.assert_allclose(result.bias, 102.0)
    np.testing.assert_allclose(result.intercepts[:, 0, 0], intercepts)
    np.testing.assert_allclose(result.slopes[:, 0, 0], slopes)

    assert result.bias.shape == (4, 6)
    assert result.intercepts.shape == (3, 4, 6)


def test_first_group_exclusion():
    times = np.arange(1, 6, dtype=float)

    data = 100.0 + 2.0 * times
    data[0] += 50.0

    data = data[None, :, None, None]

    result = estimate_reset_level(data, times, exclude_first_group=True)

    np.testing.assert_allclose(result.bias, 100.0)
    np.testing.assert_allclose(result.slopes, 2.0)


def test_all_masked_pixel():
    times = np.arange(1, 6, dtype=float)

    data = np.ones((3, 5, 2, 2))
    mask = np.zeros_like(data, dtype=bool)

    mask[:, :, 0, 0] = True

    result = estimate_reset_level(data, times, mask=mask)

    assert np.isnan(result.bias[0, 0])
    assert np.isnan(result.scatter[0, 0])
