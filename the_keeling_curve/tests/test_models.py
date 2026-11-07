"""
Unit tests for Keeling model rungs on synthetic data with known ground-truth parameters.
Verifies exact parameter recovery and numerical stability.
"""

import numpy as np
import pytest
from keeling.models import LinearBaseline, DecadeLines, HarmonicPoly, ExponentialTrend


def test_linear_baseline_recovers_synthetic_parameters():
    """
    Test recovery of known synthetic linear slope and intercept:
    y(t) = 310.0 + 1.85 * (t - 1958.0)
    """
    t0 = 1958.0
    true_beta0 = 310.0
    true_beta1 = 1.85
    t = np.linspace(1958.0, 2015.0, 500)
    y_clean = true_beta0 + true_beta1 * (t - t0)

    model = LinearBaseline(t0=t0).fit(t, y_clean)
    params = model.get_params()

    assert np.isclose(params["beta_0"], true_beta0, atol=1e-6)
    assert np.isclose(params["beta_1_ppm_per_year"], true_beta1, atol=1e-6)
    assert np.isclose(params["train_rmse"], 0.0, atol=1e-6)
    assert np.isclose(params["r_squared"], 1.0, atol=1e-6)


def test_harmonic_poly_recovers_synthetic_coefficients():
    """
    Test recovery of known polynomial and harmonic parameters:
    y(t) = 315.0 + 1.20*(t-t0) + 0.015*(t-t0)^2 + 2.50*sin(2*pi*t) - 1.10*cos(2*pi*t)
                                                 - 0.40*sin(4*pi*t) + 0.60*cos(4*pi*t)
    """
    t0 = 1958.0
    t = np.linspace(1958.0, 2015.9, 694)
    dt = t - t0

    # True coefficients
    c_poly = [315.0, 1.20, 0.015]
    c_harm = [2.50, -1.10, -0.40, 0.60]  # sin_1, cos_1, sin_2, cos_2

    y_synthetic = (
        c_poly[0]
        + c_poly[1] * dt
        + c_poly[2] * (dt**2)
        + c_harm[0] * np.sin(2 * np.pi * t)
        + c_harm[1] * np.cos(2 * np.pi * t)
        + c_harm[2] * np.sin(4 * np.pi * t)
        + c_harm[3] * np.cos(4 * np.pi * t)
    )

    model = HarmonicPoly(degree=2, n_harmonics=2, t0=t0).fit(t, y_synthetic)
    coefs = model.coefficients

    assert np.isclose(coefs[0], c_poly[0], atol=1e-5)
    assert np.isclose(coefs[1], c_poly[1], atol=1e-5)
    assert np.isclose(coefs[2], c_poly[2], atol=1e-5)
    assert np.isclose(coefs[3], c_harm[0], atol=1e-5)
    assert np.isclose(coefs[4], c_harm[1], atol=1e-5)
    assert np.isclose(coefs[5], c_harm[2], atol=1e-5)
    assert np.isclose(coefs[6], c_harm[3], atol=1e-5)

    # Predictions match synthetic data
    preds = model.predict(t)
    assert np.allclose(preds, y_synthetic, atol=1e-5)

    # Trend and seasonality decomposition test
    trend = model.predict_trend(t)
    seasonal = model.predict_seasonal(t)
    assert np.allclose(trend + seasonal, preds, atol=1e-5)


def test_exponential_trend_recovers_synthetic_parameters():
    """
    Test recovery of known non-linear exponential parameters:
    y(t) = 260.0 + 55.0 * exp(0.018 * (t - t0)) + 2.5 * sin(2*pi*t) - 1.0 * cos(2*pi*t)
    """
    t0 = 1958.0
    true_c0 = 260.0
    true_a = 55.0
    true_r = 0.018
    t = np.linspace(1958.0, 2015.0, 600)
    dt = t - t0

    y_synthetic = (
        true_c0
        + true_a * np.exp(true_r * dt)
        + 2.5 * np.sin(2 * np.pi * t)
        - 1.0 * np.cos(2 * np.pi * t)
    )

    model = ExponentialTrend(n_harmonics=1, t0=t0).fit(t, y_synthetic, r_bounds=(0.010, 0.030))
    params = model.get_params()

    assert np.isclose(params["r_rate_per_year"], true_r, atol=1e-4)
    assert np.isclose(params["c0_baseline_ppm"], true_c0, atol=0.2)
    assert np.isclose(params["a_scale_ppm"], true_a, atol=0.2)
    assert np.isclose(params["train_rmse"], 0.0, atol=1e-3)


def test_decade_lines_estimates_increasing_slopes():
    """
    Test that DecadeLines identifies accelerating slope when given accelerating data.
    """
    t = np.linspace(1960.0, 2019.9, 720)
    # Accelerating growth: y(t) = 300 + 0.02 * (t - 1960)^2
    y = 300.0 + 0.02 * ((t - 1960.0)**2)

    model = DecadeLines().fit(t, y)
    summary = model.get_summary_df()
    slopes = summary["Slope (ppm/yr)"].tolist()

    # Slopes should be strictly increasing across decades
    for i in range(len(slopes) - 1):
        assert slopes[i] < slopes[i + 1], f"Decade {i} slope ({slopes[i]}) not < Decade {i+1} slope ({slopes[i+1]})"
