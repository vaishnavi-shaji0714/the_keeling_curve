"""
Keeling Curve Modeling Package
==============================
Modeling atmospheric CO2 from Mauna Loa (1958 - 2026) and forecasting to 2035.
Covers Rungs 1 through 5 of the Keeling Curve PRD.
"""

from .loader import load_keeling_data, split_train_test
from .models import LinearBaseline, DecadeLines, HarmonicPoly, ExponentialTrend
from .evaluation import compute_metrics, compare_models
from .forecast import generate_forecast, estimate_growth_rate, compute_prediction_intervals

__all__ = [
    "load_keeling_data",
    "split_train_test",
    "LinearBaseline",
    "DecadeLines",
    "HarmonicPoly",
    "ExponentialTrend",
    "compute_metrics",
    "compare_models",
    "generate_forecast",
    "estimate_growth_rate",
    "compute_prediction_intervals",
]
