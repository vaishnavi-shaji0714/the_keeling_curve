"""
Forecasting, growth rate estimation, and uncertainty / error bar quantification to 2035.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd


def generate_forecast(
    model: Any,
    start_year: float = 2026.75,
    end_year: float = 2035.95,
    n_points_per_year: int = 12,
) -> pd.DataFrame:
    """
    Generate monthly forecast from end of observational record through Dec 2035.

    Returns
    -------
    pd.DataFrame with columns:
        ['t', 'date', 'predicted', 'trend', 'seasonal']
    """
    # Monthly steps: 1/12 year increments
    step = 1.0 / n_points_per_year
    t_vals = np.arange(start_year, end_year + step / 2, step)

    # Approximate month and year
    dates = []
    for t in t_vals:
        year = int(np.floor(t))
        month = int(np.clip(np.round((t - year) * 12 + 0.5), 1, 12))
        dates.append(pd.Timestamp(year=year, month=month, day=15))

    preds = model.predict(t_vals)
    trend = model.predict_trend(t_vals)
    if hasattr(model, "predict_seasonal"):
        seasonal = model.predict_seasonal(t_vals)
    else:
        seasonal = np.zeros_like(t_vals)

    return pd.DataFrame({
        "t": t_vals,
        "date": dates,
        "predicted": preds,
        "trend": trend,
        "seasonal": seasonal,
    })


def estimate_growth_rate(model: Any, target_year: float = 2026.7083) -> float:
    """
    Estimate instantaneous annual growth rate in ppm/year at a specific year.
    """
    if hasattr(model, "growth_rate"):
        rate = float(model.growth_rate(np.array([target_year]))[0])
    else:
        dt = 0.01
        p2 = model.predict_trend(np.array([target_year + dt]))[0]
        p1 = model.predict_trend(np.array([target_year - dt]))[0]
        rate = float((p2 - p1) / (2 * dt))
    return rate


def compute_prediction_intervals(
    model: Any,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """
    Compute rigorous prediction intervals / error bars for the forecast to 2035.

    Methodology:
    Combines:
    1. Base residual noise variance (sigma_res) from training data residuals.
    2. Empirical error horizon expansion rate (kappa) measured across the 10.75-year
       held-out validation period (2016-2026).
       sigma(h) = sqrt(sigma_res^2 + (kappa * h)^2)
       where h is the horizon in years beyond the training boundary (2016.0).
    3. Multiplied by z = 1.96 for 95% confidence bounds.
    """
    # 1. Base residual standard error on train
    t_tr = train_df["t"].to_numpy()
    y_tr = train_df["average"].to_numpy()
    res_tr = y_tr - model.predict(t_tr)
    sigma_res = float(np.std(res_tr, ddof=2))

    # 2. Calibration of error growth on held-out test data
    t_te = test_df["t"].to_numpy()
    y_te = test_df["average"].to_numpy()
    res_te = y_te - model.predict(t_te)
    
    # Horizon from end of training set (Dec 2015 / Jan 2016)
    t_train_end = 2016.0
    h_test = np.maximum(t_te - t_train_end, 0.1)
    # Estimate drift parameter: abs(res) / h
    error_slopes = np.abs(res_te) / h_test
    # 75th percentile empirical expansion rate (ppm / year of horizon)
    kappa = float(np.percentile(error_slopes, 75))

    # 3. Forecast bounds
    forecast_df = forecast_df.copy()
    h_forecast = np.maximum(forecast_df["t"].to_numpy() - t_train_end, 0.0)
    sigma_h = np.sqrt(sigma_res**2 + (kappa * h_forecast)**2)

    z = 1.96 if abs(confidence - 0.95) < 1e-4 else 2.576
    forecast_df["sigma"] = sigma_h
    forecast_df["ci_lower"] = forecast_df["predicted"] - z * sigma_h
    forecast_df["ci_upper"] = forecast_df["predicted"] + z * sigma_h
    forecast_df["error_bar_ppm"] = z * sigma_h

    return forecast_df
