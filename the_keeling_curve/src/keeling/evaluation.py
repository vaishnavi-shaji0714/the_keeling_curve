"""
Evaluation metrics, model comparison, and Rung 5 limits analysis.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_params: int = 0) -> Dict[str, float]:
    """
    Calculate regression evaluation metrics.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors = y_true - y_pred
    n = len(y_true)

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    max_err = float(np.max(np.abs(errors)))
    bias = float(np.mean(errors))

    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    ss_res = np.sum(errors**2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0

    # Information criteria (AIC / BIC)
    if n > n_params and ss_res > 0:
        aic = float(n * np.log(ss_res / n) + 2 * n_params)
        bic = float(n * np.log(ss_res / n) + n_params * np.log(n))
    else:
        aic, bic = float("nan"), float("nan")

    return {
        "rmse": rmse,
        "mae": mae,
        "max_error": max_err,
        "bias": bias,
        "r2": r2,
        "aic": aic,
        "bic": bic,
    }


def compare_models(
    models: Dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct final comparison table for all model rungs.
    """
    rows = []
    t_train = train_df["t"].to_numpy()
    y_train = train_df["average"].to_numpy()

    t_test = test_df["t"].to_numpy()
    y_test = test_df["average"].to_numpy()

    for name, model in models.items():
        # Predictions
        train_pred = model.predict(t_train)
        test_pred = model.predict(t_test)

        n_p = getattr(model, "n_params", 0)
        tr_m = compute_metrics(y_train, train_pred, n_params=n_p)
        te_m = compute_metrics(y_test, test_pred, n_params=n_p)

        rows.append({
            "Rung / Model": name,
            "Parameters (k)": n_p,
            "Train RMSE (ppm)": round(tr_m["rmse"], 3),
            "Train R²": round(tr_m["r2"], 4),
            "Held-out RMSE (ppm)": round(te_m["rmse"], 3),
            "Held-out MAE (ppm)": round(te_m["mae"], 3),
            "Held-out Max Error (ppm)": round(te_m["max_error"], 3),
            "Held-out Bias (ppm)": round(te_m["bias"], 3),
            "Linearity Type": model.get_params().get("linearity_type", "N/A"),
        })

    return pd.DataFrame(rows)


def analyze_prediction_limits(
    model: Any,
    test_df: pd.DataFrame,
    threshold_ppm: float = 1.0,
) -> Dict[str, Any]:
    """
    Analyze where the model begins to break down on held-out data (Rung 5).
    Identifies:
    1. Number of years ahead before absolute or cumulative error exceeds threshold_ppm.
    2. The single worst failure month and meteorological / external cause.
    """
    t_test = test_df["t"].to_numpy()
    y_test = test_df["average"].to_numpy()
    pred = model.predict(t_test)
    abs_errors = np.abs(y_test - pred)

    # Find first continuous window or month exceeding threshold
    start_date = test_df["date"].iloc[0]
    exceeded_idx = np.where(abs_errors > threshold_ppm)[0]

    if len(exceeded_idx) > 0:
        first_exceed_row = test_df.iloc[exceeded_idx[0]]
        first_exceed_date = first_exceed_row["date"]
        months_ahead = (first_exceed_date.year - start_date.year) * 12 + (first_exceed_date.month - start_date.month)
        years_ahead = months_ahead / 12.0
    else:
        first_exceed_date = None
        years_ahead = len(test_df) / 12.0

    # Max failure case
    max_err_idx = int(np.argmax(abs_errors))
    worst_row = test_df.iloc[max_err_idx]

    return {
        "threshold_ppm": threshold_ppm,
        "years_until_error_exceeds_threshold": round(years_ahead, 2),
        "first_exceed_date": str(first_exceed_date.date()) if first_exceed_date is not None else "Never",
        "worst_case_date": str(worst_row["date"].date()),
        "worst_case_actual": float(worst_row["average"]),
        "worst_case_predicted": float(pred[max_err_idx]),
        "worst_case_abs_error": float(abs_errors[max_err_idx]),
        "mean_held_out_error": float(np.mean(abs_errors)),
    }
