import numpy as np

from jwst-cal.detector.ramp import fit_ramp


def test_exact_linear_ramp():
    times = np.arange(5, dtype=float)

    data = 100.0 + 2.5 * times[:, None, None]
    data = np.broadcast_to(data, (5, 4, 6))

    result = fit_ramp(data, times, return_residuals=True)

    np.testing.assert_allclose(result.slope, 2.5, atol=1e-12)
    np.testing.assert_allclose(result.intercept, 100.0, atol=1e-12)
    np.testing.assert_allclose(result.residuals, 0.0, atol=1e-12)


def test_masked_group():
    times = np.arange(5, dtype=float)
    data = np.array([10.0, 12.0, 100.0, 16.0, 18.0])
    data = data[:, None, None]

    mask = np.zeros_like(data, dtype=bool)
    mask[2] = True

    result = fit_ramp(data, times, mask=mask)

    np.testing.assert_allclose(result.slope, 2.0)
    np.testing.assert_allclose(result.intercept, 10.0)
    assert result.n_valid[0, 0] == 4


def test_insufficient_samples():
    times = np.arange(4, dtype=float)
    data = np.ones((4, 2, 2))

    mask = np.ones_like(data, dtype=bool)
    mask[0] = False

    result = fit_ramp(data, times, mask=mask)

    assert np.isnan(result.slope).all()
    assert np.isnan(result.intercept).all()


def test_multiple_integrations():
    times = np.arange(5, dtype=float)
    data = np.empty((2, 5, 3, 4))

    data[0] = 100.0 + 2.0 * times[:, None, None]
    data[1] = 200.0 + 4.0 * times[:, None, None]

    result = fit_ramp(data, times)

    assert result.slope.shape == (2, 3, 4)
    np.testing.assert_allclose(result.slope[0], 2.0)
    np.testing.assert_allclose(result.slope[1], 4.0)
