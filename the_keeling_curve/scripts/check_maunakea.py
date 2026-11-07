"""
Analysis of the Maunakea Observatory Gap Months (Dec 2022 - Jul 2023).
Following the Mauna Loa volcanic eruption on Nov 29, 2022, measurements were temporarily
relocated to Maunakea Observatories (21 miles north, higher altitude).
This script assesses whether Maunakea observations show systematic bias.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from keeling.loader import load_keeling_data

df = load_keeling_data(use_raw=True, handle_maunakea="include")

# 1. Local window around the gap (2019 to 2026)
w = df[(df["date"] >= "2019-01-01") & (df["date"] <= "2026-09-30")].copy()
t = w["t"].to_numpy()
t0 = t - 2023.0

# 2. Design matrix: quadratic trend + yearly sine/cosine
def X(t0):
    return np.column_stack([
        np.ones_like(t0),
        t0,
        t0**2,
        np.sin(2 * np.pi * t0),
        np.cos(2 * np.pi * t0)
    ])

ok = ~w["is_maunakea"].to_numpy()
coef, *_ = np.linalg.lstsq(X(t0[ok]), w["average"].to_numpy()[ok], rcond=None)
w["fit"] = X(t0) @ coef
w["resid"] = w["average"] - w["fit"]

# 3. Compare residuals
r_ok = w.loc[ok, "resid"]
r_mk = w.loc[~ok, "resid"]
print(f"Other months (Mauna Loa): mean {r_ok.mean():+.2f}  std {r_ok.std():.2f} ppm")
print(f"Maunakea months:          mean {r_mk.mean():+.2f}  std {r_mk.std():.2f} ppm")
print(f"Difference (Maunakea - Mauna Loa): {r_mk.mean() - r_ok.mean():+.2f} ppm")

# 4. Plots
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(w["date"][ok], w["average"][ok], "o", markersize=4, label="Mauna Loa Observatory", color="#1f77b4")
ax[0].plot(w["date"][~ok], w["average"][~ok], "s", markersize=6, color="red", label="Maunakea Observatories (Dec 2022 - Jul 2023)")
ax[0].plot(w["date"], w["fit"], "-", color="black", lw=1.5, label="Local Harmonic Fit (without Maunakea)")
ax[0].set_ylabel("CO2 (ppm)", fontsize=11, fontweight="bold")
ax[0].set_title("Maunakea Gap Analysis: Local Fit vs Volcanic Eruption Relocation", fontsize=12, fontweight="bold")
ax[0].grid(True, linestyle="--", alpha=0.5)
ax[0].legend(loc="upper left")

ax[1].axhline(0, color="gray", lw=1)
ax[1].plot(w["date"][ok], w["resid"][ok], "o", markersize=4, color="#1f77b4")
ax[1].plot(w["date"][~ok], w["resid"][~ok], "s", markersize=6, color="red", label=f"Maunakea bias: {r_mk.mean() - r_ok.mean():+.2f} ppm")
ax[1].set_ylabel("Residual (ppm)", fontsize=11, fontweight="bold")
ax[1].set_xlabel("Date", fontsize=11, fontweight="bold")
ax[1].grid(True, linestyle="--", alpha=0.5)
ax[1].legend(loc="upper left")

plt.tight_layout()
out_path = PROJECT_ROOT / "results" / "plots" / "maunakea_check.png"
plt.savefig(out_path, dpi=180)
plt.close()
print(f"Saved Maunakea comparison plot to {out_path}")
