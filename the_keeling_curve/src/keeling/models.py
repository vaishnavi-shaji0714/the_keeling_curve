"""
Model implementations for Keeling Curve Analysis.
Rungs 1 to 4:
- LinearBaseline: R1
- DecadeLines: R2
- HarmonicPoly: R3 (linear in parameters)
- ExponentialTrend: R4 (truly non-linear)
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, curve_fit


class BaseModel:
    """Base interface for Keeling Curve models."""

    def fit(self, t: np.ndarray, y: np.ndarray) -> "BaseModel":
        raise NotImplementedError

    def predict(self, t: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_trend(self, t: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def get_params(self) -> Dict[str, Any]:
        raise NotImplementedError

    def to_json(self, filepath: str | Path) -> None:
        """Save fitted parameters to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.get_params(), f, indent=2)


class LinearBaseline(BaseModel):
    """
    Rung 1: Linear Baseline Model.
    y(t) = beta_0 + beta_1 * (t - t0)

    Linearity:
    Linear in its input variable t, and linear in parameters beta_0, beta_1.
    Constant annual increment beta_1 across all years.
    """

    def __init__(self, t0: float = 1958.0):
        self.t0 = float(t0)
        self.beta_0: Optional[float] = None
        self.beta_1: Optional[float] = None  # slope in ppm / year
        self.std_err_beta_1: Optional[float] = None
        self.r_squared: Optional[float] = None
        self.train_rmse: Optional[float] = None
        self.n_params: int = 2

    def fit(self, t: np.ndarray, y: np.ndarray) -> "LinearBaseline":
        t = np.asarray(t, dtype=float)
        y = np.asarray(y, dtype=float)
        dt = t - self.t0
        X = np.column_stack([np.ones_like(dt), dt])
        
        # OLS estimation
        coef, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
        self.beta_0 = float(coef[0])
        self.beta_1 = float(coef[1])

        # Residuals and standard error
        y_pred = X @ coef
        res = y - y_pred
        n = len(y)
        dof = n - 2
        variance = np.sum(res**2) / dof
        XtX_inv = np.linalg.inv(X.T @ X)
        self.std_err_beta_1 = float(np.sqrt(variance * XtX_inv[1, 1]))
        
        ss_tot = np.sum((y - np.mean(y))**2)
        ss_res = np.sum(res**2)
        self.r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
        self.train_rmse = float(np.sqrt(np.mean(res**2)))
        return self

    def predict(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return self.beta_0 + self.beta_1 * (t - self.t0)

    def predict_trend(self, t: np.ndarray) -> np.ndarray:
        return self.predict(t)

    def growth_rate(self, t: np.ndarray) -> np.ndarray:
        """Constant annual slope in ppm/year."""
        t = np.asarray(t, dtype=float)
        return np.full_like(t, self.beta_1)

    def get_params(self) -> Dict[str, Any]:
        return {
            "model_rung": "R1_LinearBaseline",
            "linearity_type": "Linear in input t and parameters (beta_0, beta_1)",
            "t0": self.t0,
            "beta_0": self.beta_0,
            "beta_1_ppm_per_year": self.beta_1,
            "std_err_beta_1": self.std_err_beta_1,
            "r_squared": self.r_squared,
            "train_rmse": self.train_rmse,
            "num_parameters": self.n_params,
            "equation": f"y(t) = {self.beta_0:.3f} + {self.beta_1:.4f} * (t - {self.t0})",
        }


class DecadeLines(BaseModel):
    """
    Rung 2: Piecewise Linear Model per Decade.
    Fits a separate straight line y(t) = alpha_d + beta_d * (t - t_mid)
    for each decade (1960s, 1970s, 1980s, 1990s, 2000s, 2010s, 2020s).

    Linearity:
    Locally linear within each decade; reveals acceleration of growth rate over time.
    """

    def __init__(self):
        self.decades: Dict[str, Dict[str, Any]] = {}
        self.latest_decade: Optional[str] = None
        self.n_params: int = 0

    def fit(self, t: np.ndarray, y: np.ndarray) -> "DecadeLines":
        t = np.asarray(t, dtype=float)
        y = np.asarray(y, dtype=float)
        df = pd.DataFrame({"t": t, "y": y})
        df["decade"] = (df["t"] // 10 * 10).astype(int)

        self.decades = {}
        for decade_start, group in df.groupby("decade"):
            decade_name = f"{int(decade_start)}s"
            t_grp = group["t"].to_numpy()
            y_grp = group["y"].to_numpy()
            
            t_mid = float(np.mean(t_grp))
            dt = t_grp - t_mid
            X = np.column_stack([np.ones_like(dt), dt])
            
            coef, *_ = np.linalg.lstsq(X, y_grp, rcond=None)
            intercept, slope = float(coef[0]), float(coef[1])
            
            # Compute slope standard error
            y_pred = X @ coef
            res = y_grp - y_pred
            dof = max(len(y_grp) - 2, 1)
            var = np.sum(res**2) / dof
            XtX_inv = np.linalg.inv(X.T @ X)
            se_slope = float(np.sqrt(var * XtX_inv[1, 1]))

            self.decades[decade_name] = {
                "decade_start": int(decade_start),
                "decade_end": int(decade_start) + 9,
                "n_samples": len(group),
                "t_min": float(np.min(t_grp)),
                "t_max": float(np.max(t_grp)),
                "t_mid": t_mid,
                "intercept": intercept,
                "slope_ppm_per_year": slope,
                "stderr_slope": se_slope,
                "ci_95_lower": slope - 1.96 * se_slope,
                "ci_95_upper": slope + 1.96 * se_slope,
                "rmse": float(np.sqrt(np.mean(res**2))),
            }
            self.latest_decade = decade_name

        self.n_params = len(self.decades) * 2
        return self

    def predict(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        preds = np.zeros_like(t)
        
        # Sort decade start years
        dec_starts = sorted([info["decade_start"] for info in self.decades.values()])
        
        for i, val in enumerate(t):
            dec_val = int(val // 10 * 10)
            dec_key = f"{dec_val}s"
            if dec_key in self.decades:
                info = self.decades[dec_key]
            elif dec_val < dec_starts[0]:
                info = self.decades[f"{dec_starts[0]}s"]
            else:
                info = self.decades[f"{dec_starts[-1]}s"]

            preds[i] = info["intercept"] + info["slope_ppm_per_year"] * (val - info["t_mid"])
        return preds

    def predict_trend(self, t: np.ndarray) -> np.ndarray:
        return self.predict(t)

    def get_summary_df(self) -> pd.DataFrame:
        """Return a clean DataFrame of decade slopes."""
        rows = []
        for name, d in sorted(self.decades.items()):
            rows.append({
                "Decade": name,
                "Years Covered": f"{d['t_min']:.1f} - {d['t_max']:.1f}",
                "N Months": d["n_samples"],
                "Slope (ppm/yr)": round(d["slope_ppm_per_year"], 3),
                "Std Error": round(d["stderr_slope"], 3),
                "95% CI": f"[{d['ci_95_lower']:.3f}, {d['ci_95_upper']:.3f}]",
                "RMSE (ppm)": round(d["rmse"], 3),
            })
        return pd.DataFrame(rows)

    def get_params(self) -> Dict[str, Any]:
        return {
            "model_rung": "R2_DecadeLines",
            "linearity_type": "Piecewise linear per decade",
            "decades": self.decades,
            "num_parameters": self.n_params,
        }


class HarmonicPoly(BaseModel):
    """
    Rung 3: Linear in Parameters Model.
    Polynomial trend of degree p + H harmonics (1-year and 1/2-year periods):
    y(t) = sum_{k=0}^p beta_k (t - t0)^k + sum_{j=1}^H [a_j sin(2 pi j t) + b_j cos(2 pi j t)]

    Linearity:
    Non-linear in time t, but strictly LINEAR IN ITS PARAMETERS theta = [beta, a, b].
    Can be solved analytically via linear least squares in closed form with no local minima.
    """

    def __init__(self, degree: int = 2, n_harmonics: int = 2, t0: float = 1958.0):
        self.degree = int(degree)
        self.n_harmonics = int(n_harmonics)
        self.t0 = float(t0)
        self.coefficients: Optional[np.ndarray] = None
        self.feature_names: List[str] = []
        self.n_params: int = (self.degree + 1) + 2 * self.n_harmonics
        self.train_rmse: Optional[float] = None
        self.r_squared: Optional[float] = None

    def _build_design_matrix(self, t: np.ndarray) -> np.ndarray:
        dt = t - self.t0
        cols = []
        names = []
        # Polynomial trend terms
        for k in range(self.degree + 1):
            cols.append(dt**k)
            names.append(f"poly_{k}" if k > 0 else "intercept")

        # Seasonal harmonic terms (period T = 1.0 year)
        for j in range(1, self.n_harmonics + 1):
            cols.append(np.sin(2.0 * np.pi * j * t))
            names.append(f"sin_{j}yr" if j == 1 else f"sin_{j}_harm")
            cols.append(np.cos(2.0 * np.pi * j * t))
            names.append(f"cos_{j}yr" if j == 1 else f"cos_{j}_harm")

        self.feature_names = names
        return np.column_stack(cols)

    def fit(self, t: np.ndarray, y: np.ndarray) -> "HarmonicPoly":
        t = np.asarray(t, dtype=float)
        y = np.asarray(y, dtype=float)
        X = self._build_design_matrix(t)
        
        # Analytical least squares
        coef, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
        self.coefficients = coef
        
        y_pred = X @ coef
        res = y - y_pred
        self.train_rmse = float(np.sqrt(np.mean(res**2)))
        ss_tot = np.sum((y - np.mean(y))**2)
        ss_res = np.sum(res**2)
        self.r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
        return self

    def predict(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        X = self._build_design_matrix(t)
        return X @ self.coefficients

    def predict_trend(self, t: np.ndarray) -> np.ndarray:
        """Trend component only (polynomial terms, excluding harmonics)."""
        t = np.asarray(t, dtype=float)
        dt = t - self.t0
        trend = np.zeros_like(dt)
        for k in range(self.degree + 1):
            trend += self.coefficients[k] * (dt**k)
        return trend

    def predict_seasonal(self, t: np.ndarray) -> np.ndarray:
        """Seasonal component only (sine and cosine harmonics)."""
        t = np.asarray(t, dtype=float)
        seasonal = np.zeros_like(t)
        idx = self.degree + 1
        for j in range(1, self.n_harmonics + 1):
            sin_term = self.coefficients[idx] * np.sin(2.0 * np.pi * j * t)
            cos_term = self.coefficients[idx + 1] * np.cos(2.0 * np.pi * j * t)
            seasonal += sin_term + cos_term
            idx += 2
        return seasonal

    def growth_rate(self, t: np.ndarray) -> np.ndarray:
        """
        Instantaneous growth rate of the trend in ppm/year:
        d(trend)/dt = sum_{k=1}^p k * beta_k * (t - t0)^(k - 1)
        """
        t = np.asarray(t, dtype=float)
        dt = t - self.t0
        rate = np.zeros_like(dt)
        for k in range(1, self.degree + 1):
            rate += k * self.coefficients[k] * (dt**(k - 1))
        return rate

    def get_params(self) -> Dict[str, Any]:
        coef_dict = {}
        for name, val in zip(self.feature_names, self.coefficients):
            coef_dict[name] = float(val)

        return {
            "model_rung": "R3_HarmonicPoly",
            "linearity_type": "Linear in parameters (basis expansion)",
            "degree": self.degree,
            "n_harmonics": self.n_harmonics,
            "t0": self.t0,
            "num_parameters": len(self.coefficients),
            "coefficients": coef_dict,
            "train_rmse": self.train_rmse,
            "r_squared": self.r_squared,
        }

    @classmethod
    def select_best_model(
        cls,
        t_train: np.ndarray,
        y_train: np.ndarray,
        t_val: np.ndarray,
        y_val: np.ndarray,
        max_degree: int = 4,
        max_harmonics: int = 3,
        t0: float = 1958.0,
    ) -> Tuple["HarmonicPoly", pd.DataFrame]:
        """
        Select polynomial degree and harmonic count by HELD-OUT / validation error,
        as explicitly required by PRD Rung 3.

        Returns
        -------
        best_model : HarmonicPoly
        grid_results : pd.DataFrame
        """
        records = []
        best_model = None
        min_held_out_rmse = float("inf")

        for d in range(1, max_degree + 1):
            for h in range(1, max_harmonics + 1):
                model = cls(degree=d, n_harmonics=h, t0=t0)
                model.fit(t_train, y_train)

                train_rmse = model.train_rmse
                val_pred = model.predict(t_val)
                val_rmse = float(np.sqrt(np.mean((y_val - val_pred)**2)))
                n_params = (d + 1) + 2 * h

                records.append({
                    "degree": d,
                    "harmonics": h,
                    "n_params": n_params,
                    "train_rmse": round(train_rmse, 4),
                    "held_out_rmse": round(val_rmse, 4),
                    "difference": round(val_rmse - train_rmse, 4),
                })

                if val_rmse < min_held_out_rmse:
                    min_held_out_rmse = val_rmse
                    best_model = model

        results_df = pd.DataFrame(records).sort_values("held_out_rmse").reset_index(drop=True)
        return best_model, results_df


class ExponentialTrend(BaseModel):
    """
    Rung 4: Truly Non-Linear Model.
    y(t) = c_0 + a * exp(r * (t - t0)) + sum_{j=1}^H [a_j sin(2 pi j t) + b_j cos(2 pi j t)]

    Linearity:
    TRULY NON-LINEAR because the rate parameter 'r' appears inside an exponent:
    d(y)/dr = a * (t - t0) * exp(r * (t - t0)), which depends non-linearly on r.
    Cannot be represented as X @ theta with a fixed design matrix.

    Optimization Method:
    Profile Least Squares (Separable Non-linear Least Squares).
    For any trial value of r, the remaining parameters [c_0, a, a_j, b_j] are conditional-linear
    and solved exactly via least squares. We optimize r via bounded 1D minimization,
    guaranteeing global convergence without sensitivity to initial conditions.
    """

    def __init__(self, n_harmonics: int = 2, t0: float = 1958.0):
        self.n_harmonics = int(n_harmonics)
        self.t0 = float(t0)
        self.r: Optional[float] = None
        self.c0: Optional[float] = None
        self.a: Optional[float] = None
        self.harmonic_coefs: Optional[np.ndarray] = None
        self.train_rmse: Optional[float] = None
        self.r_squared: Optional[float] = None
        self.n_params: int = 2 + 1 + 2 * self.n_harmonics  # c0, a, r + 2*H

    def _conditional_design_matrix(self, t: np.ndarray, r: float) -> np.ndarray:
        dt = t - self.t0
        cols = [
            np.ones_like(dt),       # c0 (asymptote/baseline)
            np.exp(r * dt),         # a * exp(r * dt)
        ]
        for j in range(1, self.n_harmonics + 1):
            cols.append(np.sin(2.0 * np.pi * j * t))
            cols.append(np.cos(2.0 * np.pi * j * t))
        return np.column_stack(cols)

    def fit(self, t: np.ndarray, y: np.ndarray, r_bounds: Tuple[float, float] = (0.005, 0.060)) -> "ExponentialTrend":
        t = np.asarray(t, dtype=float)
        y = np.asarray(y, dtype=float)

        # Profile sum of squared errors objective function
        def objective(r_val: float) -> float:
            X = self._conditional_design_matrix(t, r_val)
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ coef
            return float(np.sum(res**2))

        # Golden section / Brent search for optimal r
        res = minimize_scalar(objective, bounds=r_bounds, method="bounded")
        best_r = float(res.x)
        self.r = best_r

        # Solve for conditional linear parameters at optimal r
        X_opt = self._conditional_design_matrix(t, self.r)
        coef, *_ = np.linalg.lstsq(X_opt, y, rcond=None)

        self.c0 = float(coef[0])
        self.a = float(coef[1])
        self.harmonic_coefs = coef[2:]

        y_pred = X_opt @ coef
        residuals = y - y_pred
        self.train_rmse = float(np.sqrt(np.mean(residuals**2)))
        ss_tot = np.sum((y - np.mean(y))**2)
        ss_res = np.sum(residuals**2)
        self.r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
        return self

    def predict(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        X = self._conditional_design_matrix(t, self.r)
        linear_coefs = np.concatenate([[self.c0, self.a], self.harmonic_coefs])
        return X @ linear_coefs

    def predict_trend(self, t: np.ndarray) -> np.ndarray:
        """Non-linear exponential trend only."""
        t = np.asarray(t, dtype=float)
        dt = t - self.t0
        return self.c0 + self.a * np.exp(self.r * dt)

    def predict_seasonal(self, t: np.ndarray) -> np.ndarray:
        """Seasonal harmonics only."""
        t = np.asarray(t, dtype=float)
        seasonal = np.zeros_like(t)
        idx = 0
        for j in range(1, self.n_harmonics + 1):
            sin_term = self.harmonic_coefs[idx] * np.sin(2.0 * np.pi * j * t)
            cos_term = self.harmonic_coefs[idx + 1] * np.cos(2.0 * np.pi * j * t)
            seasonal += sin_term + cos_term
            idx += 2
        return seasonal

    def growth_rate(self, t: np.ndarray) -> np.ndarray:
        """
        Instantaneous growth rate of trend in ppm/year:
        d(trend)/dt = a * r * exp(r * (t - t0))
        """
        t = np.asarray(t, dtype=float)
        dt = t - self.t0
        return self.a * self.r * np.exp(self.r * dt)

    def get_params(self) -> Dict[str, Any]:
        seasonal_dict = {}
        idx = 0
        for j in range(1, self.n_harmonics + 1):
            seasonal_dict[f"sin_{j}"] = float(self.harmonic_coefs[idx])
            seasonal_dict[f"cos_{j}"] = float(self.harmonic_coefs[idx + 1])
            idx += 2

        return {
            "model_rung": "R4_ExponentialTrend",
            "linearity_type": "Truly Non-Linear (exponential rate parameter r)",
            "t0": self.t0,
            "c0_baseline_ppm": self.c0,
            "a_scale_ppm": self.a,
            "r_rate_per_year": self.r,
            "n_harmonics": self.n_harmonics,
            "seasonal_harmonics": seasonal_dict,
            "num_parameters": self.n_params,
            "train_rmse": self.train_rmse,
            "r_squared": self.r_squared,
            "equation": f"y(t) = {self.c0:.2f} + {self.a:.2f} * exp({self.r:.5f} * (t - {self.t0})) + seasonality",
        }
