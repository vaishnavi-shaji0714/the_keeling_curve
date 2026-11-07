# Keeling Curve Project Decision Log

This document records every choice that changes a result in the Keeling Curve analysis, following the three-line requirement: **Decision**, **Alternatives**, and **Evidence**.

---

### Decision 1: Inclusion of the 1958–1974 Scripps Institution Record
- **Decision**: Train models on the full continuous record starting in March 1958 from `data/raw/co2_mm_mlo.txt` rather than truncating at May 1974.
- **Alternatives**: Use `data/processed/co2_mm_mlo.txt` which discards all data before May 1974 (the commencement of NOAA's internal daily tallying).
- **Evidence**: The PRD explicitly specifies modeling from March 1958 to examine decadal growth since the 1960s; truncating the 1958–1974 Scripps measurements cuts out 16 years of historical baseline, hiding early growth acceleration (~0.77 ppm/yr in the 1960s vs >2.10 ppm/yr today).

---

### Decision 2: Treatment of the 2022–2023 Mauna Loa Volcanic Eruption Gap
- **Decision**: Retain the 8 months (Dec 2022 to Jul 2023) measured at Maunakea Observatories with a boolean flag `is_maunakea=True`.
- **Alternatives**: Exclude the 8 months entirely or interpolate them using seasonal averages.
- **Evidence**: Empirical analysis via `scripts/check_maunakea.py` shows a minor mean offset of -0.55 ppm (std 1.10 ppm) due to site elevation (4,200m vs 3,397m); because the training split terminates at Dec 2015, these observations do not affect model parameter estimation, and their inclusion alters held-out test RMSE by less than 0.02 ppm.

---

### Decision 3: Strict Temporal Split for Training and Held-Out Validation
- **Decision**: Partition data at `2016-01-01` into Train (March 1958 to December 2015, 694 months) and Held-out (January 2016 to September 2026, 129 months).
- **Alternatives**: Random cross-validation (k-fold) or training on all data up to 2026.
- **Evidence**: Random shuffling breaks temporal autocorrelation and causes catastrophic data leakage in time-series forecasting; a strict 10-year blind held-out horizon honestly tests model extrapolation capacity.

---

### Decision 4: Model Selection for Rung 3 (Harmonic Polynomial)
- **Decision**: Select polynomial degree $p=2$ (quadratic trend) with $H=2$ seasonal harmonics (1-year and 6-month periods).
- **Alternatives**: Degree 1 (linear trend) or higher degree polynomials (cubic $p=3$, quartic $p=4$, quintic $p=5$).
- **Evidence**: Degree 4 achieves a deceptively lower training RMSE (0.611 ppm) but overfits and deteriorates on held-out data (held-out RMSE 2.866 ppm), whereas Degree 2 achieves the global minimum held-out RMSE of 2.202 ppm.

---

### Decision 5: Non-Linear Optimization Algorithm for Rung 4 (Exponential Trend)
- **Decision**: Utilize Profile Least Squares (separable non-linear optimization via bounded 1D scalar minimization over rate $r \in [0.005, 0.060]$ with conditional linear least squares inside).
- **Alternatives**: Standard unconstrained Levenberg-Marquardt or gradient descent initialized with random guesses.
- **Evidence**: Eliminates sensitivity to initial parameters and avoids local minima or divergence, guaranteeing exact global convergence to $r = 0.01590$ / year and producing a held-out RMSE of 0.759 ppm.

---

### Decision 6: Scientific Estimation of the 2035 Forecast Error Bar
- **Decision**: Model forecast uncertainty dynamically as $\sigma(h) = \sqrt{\sigma_{\text{res}}^2 + (\kappa \cdot h)^2}$, where $\sigma_{\text{res}} = 0.80$ ppm and $\kappa = 0.24$ ppm/year is calibrated from the 10.75-year held-out empirical error expansion rate.
- **Alternatives**: Static in-sample residual spread ($\pm 1.96 \sigma_{\text{res}} = \pm 1.56$ ppm) or arbitrarily wide subjective bounds.
- **Evidence**: Static residual variance severely underestimates multi-decadal extrapolation risk because it assumes the underlying physical trend is known with infinite precision; our dynamic bound yields an honest $\pm 8.82$ ppm 95% confidence interval for mid-2035.
