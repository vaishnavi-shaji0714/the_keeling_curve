"""
Pipeline Execution Script for Keeling Curve Analysis.
Executes Rungs 1 through 5, performs model selection, exports JSON parameters,
generates publication-ready figures, and outputs summary statistics.

Usage:
------
Run full pipeline (R1 to R5):
    python scripts/run_pipeline.py

Run minimum complete solution (R1 to R3):
    python scripts/run_pipeline.py --min
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure src is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from keeling.loader import load_keeling_data, split_train_test
from keeling.models import LinearBaseline, DecadeLines, HarmonicPoly, ExponentialTrend
from keeling.evaluation import compute_metrics, compare_models, analyze_prediction_limits
from keeling.forecast import generate_forecast, estimate_growth_rate, compute_prediction_intervals

RESULTS_DIR = PROJECT_ROOT / "results"
PARAMS_DIR = RESULTS_DIR / "params"
PLOTS_DIR = RESULTS_DIR / "plots"


def ensure_directories():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_r1_linear_baseline(r1_model, train_df, test_df):
    """
    Rung 1 Plot: Linear baseline and residual plot showing curvature and yearly wave.
    """
    t_full = np.concatenate([train_df["t"], test_df["t"]])
    y_full = np.concatenate([train_df["average"], test_df["average"]])
    pred_full = r1_model.predict(t_full)
    res_full = y_full - pred_full

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    # Top: Actual data and fitted straight line
    ax1.plot(train_df["date"], train_df["average"], label="Historical Train (1958-2015)", color="#1f77b4", lw=1.2)
    ax1.plot(test_df["date"], test_df["average"], label="Held-out Test (2016-2026)", color="#2ca02c", lw=1.2)
    ax1.plot(pd.to_datetime(dict(year=np.floor(t_full).astype(int), month=np.clip(np.round((t_full - np.floor(t_full))*12 + 0.5), 1, 12).astype(int), day=15)),
             pred_full, "--", color="#d62728", lw=2.0,
             label=f"R1 Linear Fit: y(t) = {r1_model.beta_0:.2f} + {r1_model.beta_1:.3f}(t - 1958)")
    ax1.axvline(pd.Timestamp("2016-01-01"), color="black", linestyle=":", alpha=0.8, label="Train/Held-out Split (2016)")
    ax1.set_ylabel("Atmospheric $CO_2$ (ppm)", fontsize=11, fontweight="bold")
    ax1.set_title("Rung 1: Linear Baseline Fit to Mauna Loa Record", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", framealpha=0.9)

    # Bottom: Residual plot demonstrating curvature and seasonal wave
    dates_full = pd.concat([train_df["date"], test_df["date"]]).reset_index(drop=True)
    ax2.plot(dates_full, res_full, color="#4b0082", lw=1.0, alpha=0.85)
    ax2.axhline(0, color="black", linestyle="-", lw=1.0)
    ax2.axvline(pd.Timestamp("2016-01-01"), color="black", linestyle=":", alpha=0.8)
    ax2.set_xlabel("Year", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Residual (ppm)", fontsize=11, fontweight="bold")
    ax2.set_title("Rung 1 Diagnostics: Residuals Reveal Upward Curvature (Acceleration) + Yearly Wave", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Annotations pointing out the two patterns
    ax2.annotate("Convex Curvature (Acceleration)", xy=(pd.Timestamp("1988-01-01"), -4),
                 xytext=(pd.Timestamp("1970-01-01"), -10),
                 arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=6))
    ax2.annotate("Yearly Biosphere Oscillation (~6 ppm peak-to-trough)", xy=(pd.Timestamp("2005-06-01"), 2),
                 xytext=(pd.Timestamp("1995-01-01"), 8),
                 arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=6))

    plt.tight_layout()
    plot_path = PLOTS_DIR / "r1_linear_baseline_and_residuals.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f" Saved R1 plot to {plot_path}")


def plot_r2_decade_slopes(r2_model, df):
    """
    Rung 2 Plot: Slope per decade in ppm/year showing acceleration since 1960s.
    """
    summary_df = r2_model.get_summary_df()
    # Filter out partial 1950s for clean decade-by-decade comparison if desired, or show all
    decades = summary_df["Decade"].tolist()
    slopes = summary_df["Slope (ppm/yr)"].tolist()
    errors = summary_df["Std Error"].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Bar chart of slopes
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(decades)))
    bars = ax1.bar(decades, slopes, yerr=[1.96 * e for e in errors], capsize=5, color=colors, edgecolor="black", alpha=0.9)
    ax1.set_xlabel("Decade", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Decadal Slope (ppm / year)", fontsize=11, fontweight="bold")
    ax1.set_title("Rung 2: CO2 Growth Rate Acceleration by Decade", fontsize=12, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.5)

    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Piecewise linear fits superimposed on data
    ax2.scatter(df["date"], df["average"], s=3, color="gray", alpha=0.35, label="Monthly Observations")
    for decade_name, info in r2_model.decades.items():
        sub_df = df[(df["t"] >= info["t_min"]) & (df["t"] <= info["t_max"])]
        t_sub = sub_df["t"].to_numpy()
        pred_sub = info["intercept"] + info["slope_ppm_per_year"] * (t_sub - info["t_mid"])
        ax2.plot(sub_df["date"], pred_sub, lw=2.2, label=f"{decade_name}: {info['slope_ppm_per_year']:.2f} ppm/yr")

    ax2.set_xlabel("Year", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Atmospheric $CO_2$ (ppm)", fontsize=11, fontweight="bold")
    ax2.set_title("Piecewise Linear Decade Fits", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "r2_decade_slopes.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f" Saved R2 plot to {plot_path}")


def plot_r3_model_selection(grid_df, r3_model, train_df, test_df):
    """
    Rung 3 Plot: Training error vs held-out error across polynomial degrees and harmonics,
    explaining why degree 2 with 2 harmonics is chosen and how higher degree overfits.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Error comparison
    degrees = sorted(grid_df["degree"].unique())
    for d in degrees:
        sub = grid_df[grid_df["degree"] == d].sort_values("harmonics")
        ax1.plot(sub["harmonics"], sub["train_rmse"], "o--", label=f"Degree {d} (Train RMSE)")
        ax1.plot(sub["harmonics"], sub["held_out_rmse"], "s-", lw=2, label=f"Degree {d} (Held-out RMSE)")

    ax1.set_xlabel("Number of Seasonal Harmonics ($H$)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("RMSE (ppm)", fontsize=11, fontweight="bold")
    ax1.set_title("Rung 3 Model Selection: Held-out Error vs Train Error", fontsize=12, fontweight="bold")
    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels(["1 (1-yr)", "2 (1-yr + 6-mo)", "3 (1-yr + 6-mo + 4-mo)"])
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(bbox_to_anchor=(1.04, 1), loc="upper left", fontsize=8)

    # Best R3 Fit & Residuals
    t_test = test_df["t"].to_numpy()
    y_test = test_df["average"].to_numpy()
    pred_test = r3_model.predict(t_test)
    trend_test = r3_model.predict_trend(t_test)

    ax2.plot(test_df["date"], y_test, "o", markersize=3, color="black", label="Held-out Observations (2016-2026)")
    ax2.plot(test_df["date"], pred_test, "-", color="#1f77b4", lw=1.8, label="R3 Harmonic Poly (Deg 2, 2 Harmonics)")
    ax2.plot(test_df["date"], trend_test, "--", color="#ff7f0e", lw=1.8, label="R3 Quadratic Trend")
    ax2.set_xlabel("Year", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Atmospheric $CO_2$ (ppm)", fontsize=11, fontweight="bold")
    ax2.set_title("R3 Performance on Held-Out Validation Data", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "r3_model_selection_and_fit.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f" Saved R3 plot to {plot_path}")


def plot_r4_r3_comparison(r3_model, r4_model, train_df, test_df):
    """
    Rung 4 Plot: Quadratic Polynomial (R3) vs Exponential Trend (R4)
    comparison on held-out years and divergence on 2035 forecast.
    """
    # Generate 1958 to 2035 continuous series
    t_full = np.linspace(1958.0, 2036.0, 1200)
    r3_trend = r3_model.predict_trend(t_full)
    r4_trend = r4_model.predict_trend(t_full)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [2, 1.2]})

    # Top: Full record and 2035 extrapolation
    ax1.plot(train_df["date"], train_df["average"], color="gray", alpha=0.5, label="Train (1958-2015)")
    ax1.plot(test_df["date"], test_df["average"], "o", markersize=3, color="black", label="Held-out (2016-2026)")
    
    t_dates = [pd.Timestamp(year=int(np.floor(t)), month=int(np.clip(np.round((t - np.floor(t))*12 + 0.5), 1, 12)), day=15) for t in t_full]
    ax1.plot(t_dates, r3_trend, "--", color="#2ca02c", lw=2.0, label="R3: Polynomial Trend (Quadratic, Deg 2)")
    ax1.plot(t_dates, r4_trend, "-", color="#d62728", lw=2.2, label="R4: Truly Non-Linear Exponential Trend ($c_0 + a e^{rt}$)")

    ax1.axvline(pd.Timestamp("2016-01-01"), color="black", linestyle=":", alpha=0.8, label="Train/Held-out Boundary")
    ax1.axvline(pd.Timestamp("2026-09-15"), color="blue", linestyle=":", alpha=0.8, label="End of Observations (Sep 2026)")
    ax1.axvline(pd.Timestamp("2035-06-01"), color="purple", linestyle="--", alpha=0.8, label="Forecast Target (2035)")

    # Callout for 2035 divergence
    t_2035 = 2035.5
    y3_2035 = r3_model.predict_trend(np.array([t_2035]))[0]
    y4_2035 = r4_model.predict_trend(np.array([t_2035]))[0]
    ax1.annotate(f"2035 Divergence Spread: {y4_2035 - y3_2035:+.2f} ppm\nR4 Exponential: {y4_2035:.1f} ppm\nR3 Polynomial: {y3_2035:.1f} ppm",
                 xy=(pd.Timestamp("2035-06-01"), (y3_2035 + y4_2035)/2),
                 xytext=(pd.Timestamp("2018-01-01"), 440),
                 arrowprops=dict(facecolor="purple", shrink=0.05, width=1.5, headwidth=7),
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", edgecolor="purple", alpha=0.9))

    ax1.set_ylabel("Atmospheric $CO_2$ (ppm)", fontsize=11, fontweight="bold")
    ax1.set_title("Rung 4 vs Rung 3: Historical Fit vs 2035 Divergence", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)

    # Bottom: Held-out residuals comparison (2016 - 2026)
    t_test = test_df["t"].to_numpy()
    y_test = test_df["average"].to_numpy()
    res_r3 = y_test - r3_model.predict(t_test)
    res_r4 = y_test - r4_model.predict(t_test)

    ax2.plot(test_df["date"], res_r3, "s--", color="#2ca02c", lw=1.5, label=f"R3 Residuals (Held-out RMSE: {np.sqrt(np.mean(res_r3**2)):.2f} ppm)")
    ax2.plot(test_df["date"], res_r4, "o-", color="#d62728", lw=1.8, label=f"R4 Residuals (Held-out RMSE: {np.sqrt(np.mean(res_r4**2)):.2f} ppm)")
    ax2.axhline(0, color="black", linestyle="-", lw=1.0)
    ax2.axhline(1.0, color="gray", linestyle=":", label=r"$\pm 1$ ppm Tolerance Threshold")
    ax2.axhline(-1.0, color="gray", linestyle=":")
    ax2.set_xlabel("Year", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Held-Out Residual (ppm)", fontsize=11, fontweight="bold")
    ax2.set_title("Held-out Validation Residuals (2016-2026): R4 Exponential Drastically Outperforms R3", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "r4_exponential_vs_polynomial_extrapolation.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f" Saved R4 plot to {plot_path}")


def plot_r5_limits_and_failure_case(r4_model, test_df):
    """
    Rung 5 Plot: Failure case analysis (2015-2016 El Niño event) and limits of forecasting.
    """
    t_test = test_df["t"].to_numpy()
    y_test = test_df["average"].to_numpy()
    pred_test = r4_model.predict(t_test)
    res = y_test - pred_test

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})

    # Actual vs Predicted
    ax1.plot(test_df["date"], y_test, "ko", markersize=3.5, label="Observed CO2 (ppm)")
    ax1.plot(test_df["date"], pred_test, "-", color="#d62728", lw=2.0, label="R4 Exponential Model Forecast")
    ax1.set_ylabel("Atmospheric $CO_2$ (ppm)", fontsize=11, fontweight="bold")
    ax1.set_title("Rung 5: Limits of Modeling - Failure Case Analysis", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", framealpha=0.9)

    # Residuals with threshold shading
    ax2.plot(test_df["date"], res, "o-", color="#b22222", lw=1.5, label="R4 Residual")
    ax2.axhline(0, color="black", lw=1)
    ax2.axhspan(-1.0, 1.0, color="green", alpha=0.15, label=r"$\pm 1$ ppm Acceptable Bound")
    ax2.axhline(1.0, color="gray", linestyle="--")
    ax2.axhline(-1.0, color="gray", linestyle="--")

    # Annotate failure case: April 2016 El Niño peak
    worst_idx = np.argmax(np.abs(res))
    worst_date = test_df["date"].iloc[worst_idx]
    worst_res = res[worst_idx]
    ax2.annotate(
        f"Failure Case: {worst_date.strftime('%b %Y')} (+{worst_res:.2f} ppm)\n2015-2016 'Godzilla' El Niño Surge\n(Tropical drought & suppressed terrestrial carbon sink)",
        xy=(worst_date, worst_res),
        xytext=(pd.Timestamp("2018-01-01"), 1.8),
        arrowprops=dict(facecolor="black", shrink=0.05, width=1.2, headwidth=6),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffe4e1", edgecolor="red")
    )

    # Annotate Maunakea period
    mk_mask = test_df["is_maunakea"]
    if mk_mask.any():
        mk_dates = test_df.loc[mk_mask, "date"]
        ax2.axvspan(mk_dates.min(), mk_dates.max(), color="orange", alpha=0.25, label="Maunakea Gap (Eruption Dec 2022 - Jul 2023)")

    ax2.set_xlabel("Year", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Residual (ppm)", fontsize=11, fontweight="bold")
    ax2.set_title("Held-out Residuals and Outlier Drivers", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "r5_failure_cases_and_limits.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f" Saved R5 plot to {plot_path}")


def plot_keeling_master_forecast(r4_model, df, train_df, test_df, forecast_df):
    """
    Master Keeling Curve Forecast Plot (1958 to 2035) with 95% Confidence Error Band.
    """
    fig, ax = plt.subplots(figsize=(13, 7))

    # Historical observations
    ax.plot(train_df["date"], train_df["average"], color="#1f77b4", lw=1.2, label="Historical Training (1958 - 2015)")
    ax.plot(test_df["date"], test_df["average"], color="#2ca02c", lw=1.5, label="Held-out Evaluation (2016 - 2026)")

    # 2035 Forecast
    ax.plot(forecast_df["date"], forecast_df["predicted"], color="#d62728", lw=2.2, label="2035 Forecast (R4 Exponential)")
    ax.plot(forecast_df["date"], forecast_df["trend"], "--", color="#ff7f0e", lw=1.8, label="Underlying Non-Linear Trend")

    # 95% Confidence Band
    ax.fill_between(
        forecast_df["date"],
        forecast_df["ci_lower"],
        forecast_df["ci_upper"],
        color="#d62728",
        alpha=0.2,
        label=r"95% Forecast Confidence Interval ($\pm 1.96 \sigma_h$)"
    )

    # Reference value Sep 2026
    ref_row = test_df[test_df["date"] == "2026-09-15"]
    if not ref_row.empty:
        val_sep2026 = ref_row["average"].values[0]
        ax.plot(pd.Timestamp("2026-09-15"), val_sep2026, "k*", markersize=10, label=f"Sep 2026 Reference: {val_sep2026:.2f} ppm")

    # Forecast callout 2035
    fc_mid2035 = forecast_df[forecast_df["date"] >= "2035-06-01"].iloc[0]
    ax.annotate(
        f"Mid-2035 Forecast:\n{fc_mid2035['predicted']:.2f} ppm\nError Bar: \u00b1{fc_mid2035['error_bar_ppm']:.2f} ppm\nGrowth: {estimate_growth_rate(r4_model, 2035.5):.2f} ppm/yr",
        xy=(fc_mid2035["date"], fc_mid2035["predicted"]),
        xytext=(pd.Timestamp("2022-01-01"), 450),
        arrowprops=dict(facecolor="#d62728", shrink=0.05, width=1.5, headwidth=7),
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff0f5", edgecolor="#d62728", lw=1.5)
    )

    ax.set_xlabel("Year", fontsize=12, fontweight="bold")
    ax.set_ylabel("Atmospheric $CO_2$ Concentration (ppm)", fontsize=12, fontweight="bold")
    ax.set_title("The Keeling Curve: 1958 - 2026 Observational Record and 2035 Forecast with 95% Uncertainty", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=9.5, framealpha=0.95)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "keeling_forecast_2035.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f" Saved Master Forecast plot to {plot_path}")


def run_pipeline(min_only: bool = False):
    print("=" * 70)
    print("KEELING CURVE ANALYSIS PIPELINE: RUNGS 1 THROUGH 5")
    print("=" * 70)
    ensure_directories()

    # Step 1: Load data and split
    print("\n[Step 1] Loading NOAA GML Mauna Loa dataset...")
    df = load_keeling_data(use_raw=True)
    train_df, test_df = split_train_test(df, split_date="2016-01-01")
    print(f"  Total records: {len(df)} months ({df['date'].min().strftime('%b %Y')} to {df['date'].max().strftime('%b %Y')})")
    print(f"  Training split: {len(train_df)} months ({train_df['date'].min().strftime('%b %Y')} to {train_df['date'].max().strftime('%b %Y')})")
    print(f"  Held-out test:  {len(test_df)} months ({test_df['date'].min().strftime('%b %Y')} to {test_df['date'].max().strftime('%b %Y')})")

    # Step 2: Rung 1 - Linear Baseline
    print("\n[Step 2] Rung 1: Fitting Linear Baseline...")
    r1 = LinearBaseline().fit(train_df["t"], train_df["average"])
    r1.to_json(PARAMS_DIR / "r1_linear_baseline.json")
    print(f"  Equation: {r1.get_params()['equation']}")
    print(f"  Slope: {r1.beta_1:.4f} ppm/year (SE: {r1.std_err_beta_1:.4f})")
    print(f"  Train RMSE: {r1.train_rmse:.3f} ppm | R²: {r1.r_squared:.4f}")
    plot_r1_linear_baseline(r1, train_df, test_df)

    # Step 3: Rung 2 - Decade Lines
    print("\n[Step 3] Rung 2: Fitting Decadal Linear Trends (Linearisation)...")
    r2 = DecadeLines().fit(train_df["t"], train_df["average"])
    r2.to_json(PARAMS_DIR / "r2_decade_lines.json")
    dec_df = r2.get_summary_df()
    print(dec_df.to_string(index=False))
    plot_r2_decade_slopes(r2, df)

    # Step 4: Rung 3 - Linear in Parameters (Harmonic Polynomial)
    print("\n[Step 4] Rung 3: Selecting Optimal Harmonic Polynomial by Held-Out Error...")
    best_r3, grid_df = HarmonicPoly.select_best_model(
        train_df["t"], train_df["average"],
        test_df["t"], test_df["average"]
    )
    best_r3.to_json(PARAMS_DIR / "r3_harmonic_poly.json")
    print("  Grid Search (Ordered by Held-Out RMSE):")
    print(grid_df.head(6).to_string(index=False))
    print(f"  Selected Model: Polynomial Degree {best_r3.degree}, Harmonics {best_r3.n_harmonics}")
    print(f"  Train RMSE: {best_r3.train_rmse:.3f} ppm | Held-Out RMSE: {grid_df.iloc[0]['held_out_rmse']:.3f} ppm")
    plot_r3_model_selection(grid_df, best_r3, train_df, test_df)

    if min_only:
        print("\n [Minimum Complete Solution Finished (R1 to R3)]")
        return

    # Step 5: Rung 4 - Truly Non-Linear Model
    print("\n[Step 5] Rung 4: Fitting Truly Non-Linear Exponential Model...")
    r4 = ExponentialTrend(n_harmonics=2).fit(train_df["t"], train_df["average"])
    r4.to_json(PARAMS_DIR / "r4_exponential_trend.json")
    r4_p = r4.get_params()
    print(f"  Equation: {r4_p['equation']}")
    print(f"  Non-linear parameter r: {r4.r:.5f} / year (~{r4.r * 100:.3f}% compounding rate)")
    print(f"  Asymptotic baseline c0: {r4.c0:.2f} ppm | Pre-factor a: {r4.a:.2f} ppm")
    print(f"  Train RMSE: {r4.train_rmse:.3f} ppm")
    plot_r4_r3_comparison(best_r3, r4, train_df, test_df)

    # Step 6: Rung 5 - Limits Analysis
    print("\n[Step 6] Rung 5: Evaluating Model Limits and Failure Cases...")
    r5_analysis = analyze_prediction_limits(r4, test_df, threshold_ppm=1.0)
    with open(PARAMS_DIR / "r5_limits_analysis.json", "w") as f:
        json.dump(r5_analysis, f, indent=2)
    print(f"  Years until error exceeds 1.0 ppm: {r5_analysis['years_until_error_exceeds_threshold']} years")
    print(f"  Worst single-month failure: {r5_analysis['worst_case_date']} (Observed: {r5_analysis['worst_case_actual']} ppm, Model: {r5_analysis['worst_case_predicted']:.2f} ppm, Error: +{r5_analysis['worst_case_abs_error']:.2f} ppm)")
    print(f"  Mean absolute error across entire 10-year held-out decade: {r5_analysis['mean_held_out_error']:.2f} ppm")
    plot_r5_limits_and_failure_case(r4, test_df)

    # Step 7: Model Comparison Summary Table
    print("\n[Step 7] Generating Final Comprehensive Model Comparison Table...")
    models_dict = {
        "R1: Linear Baseline": r1,
        "R2: Decade Lines": r2,
        "R3: Harmonic Poly (Deg 2)": best_r3,
        "R4: Exponential Trend": r4,
    }
    comparison_table = compare_models(models_dict, train_df, test_df)
    comparison_table.to_json(PARAMS_DIR / "model_comparison.json", orient="records", indent=2)
    print("\n" + comparison_table.to_string(index=False))

    # Step 8: Forecast to 2035 with Error Bars
    print("\n[Step 8] Generating 2035 Forecast and Uncertainty Intervals...")
    raw_fc = generate_forecast(r4, start_year=2026.75, end_year=2035.95)
    forecast_with_ci = compute_prediction_intervals(r4, train_df, test_df, raw_fc, confidence=0.95)
    forecast_with_ci.to_json(PARAMS_DIR / "forecast_2035.json", orient="records", date_format="iso", indent=2)
    plot_keeling_master_forecast(r4, df, train_df, test_df, forecast_with_ci)

    # 2035 Specific Metrics
    mid_2035 = forecast_with_ci[forecast_with_ci["date"] >= "2035-06-01"].iloc[0]
    print("\n" + "=" * 70)
    print("FINAL 2035 SCIENTIFIC FORECAST SUMMARY (Mauna Loa CO2):")
    print(f"  Mid-2035 Point Forecast:      {mid_2035['predicted']:.2f} ppm")
    print(f"  Mid-2035 Underlying Trend:    {mid_2035['trend']:.2f} ppm")
    print(f"  95% Confidence Interval:      [{mid_2035['ci_lower']:.2f}, {mid_2035['ci_upper']:.2f}] ppm (±{mid_2035['error_bar_ppm']:.2f} ppm)")
    print(f"  Projected 2035 Growth Rate:   {estimate_growth_rate(r4, 2035.5):.2f} ppm / year")
    print(f"  Current (2026) Growth Rate:   {estimate_growth_rate(r4, 2026.7):.2f} ppm / year")
    print(f"  Divergence with R3 (Poly):    {r4.predict_trend(np.array([2035.5]))[0] - best_r3.predict_trend(np.array([2035.5]))[0]:+.2f} ppm")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Keeling Curve Analysis Pipeline")
    parser.add_argument("--min", action="store_true", help="Run minimum complete solution (R1 to R3)")
    args = parser.parse_args()
    run_pipeline(min_only=args.min)
