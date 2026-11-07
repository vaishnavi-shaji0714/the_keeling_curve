"""
Data loader for NOAA Global Monitoring Laboratory Mauna Loa CO2 record.
"""

from pathlib import Path
from typing import Optional, Tuple, Literal
import numpy as np
import pandas as pd

# Default project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "co2_mm_mlo.txt"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "co2_mm_mlo.txt"

COLUMN_NAMES = [
    "year",
    "month",
    "decimal_date",
    "average",
    "deseasonalized",
    "ndays",
    "sdev",
    "unc",
]


def load_keeling_data(
    filepath: Optional[str | Path] = None,
    use_raw: bool = True,
    handle_maunakea: Literal["include", "exclude", "flag"] = "include",
) -> pd.DataFrame:
    """
    Load and clean monthly atmospheric CO2 observations from Mauna Loa.

    Parameters
    ----------
    filepath : str or Path, optional
        Path to data file. If None, uses RAW_DATA_PATH (or PROCESSED_DATA_PATH if use_raw=False).
    use_raw : bool, default True
        If filepath is None, selects whether to load the raw (from 1958) or processed file.
    handle_maunakea : {"include", "exclude", "flag"}, default "include"
        How to handle the eruption gap months (Dec 2022 - Jul 2023) measured at Maunakea:
        - "include": Keep values with `is_maunakea=True` flag column.
        - "exclude": Remove the 8 Maunakea months.
        - "flag": Synonym for "include", emphasizing logging and flagging.

    Returns
    -------
    pd.DataFrame
        DataFrame with cleaned columns, datetime 'date', 'is_maunakea' boolean flag,
        and continuous 't' (decimal date).
    """
    if filepath is None:
        target_path = RAW_DATA_PATH if use_raw else PROCESSED_DATA_PATH
    else:
        target_path = Path(filepath)

    if not target_path.exists():
        raise FileNotFoundError(f"Data file not found at: {target_path}")

    # Read data skipping NOAA comments
    df = pd.read_csv(
        target_path,
        comment="#",
        sep=r"\s+",
        names=COLUMN_NAMES,
        header=None,
    )

    # Convert numeric fields
    for col in ["year", "month", "ndays"]:
        df[col] = df[col].astype(int)
    for col in ["decimal_date", "average", "deseasonalized", "sdev", "unc"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace NOAA missing value sentinel (-99.99 or < 0) for CO2 measurements with NaN
    df.loc[df["average"] < 0, "average"] = np.nan
    df.loc[df["deseasonalized"] < 0, "deseasonalized"] = np.nan

    # Drop any missing monthly average rows
    df = df.dropna(subset=["average"]).copy()

    # Construct standard mid-month timestamp and time coordinate
    df["date"] = pd.to_datetime(
        dict(year=df["year"], month=df["month"], day=15)
    )
    # Decimal time coordinate t: exact fractional year
    df["t"] = df["decimal_date"].astype(float)

    # Flag Maunakea observations (Dec 2022 to Jul 2023 inclusive)
    # Eruption paused Mauna Loa on Nov 29, 2022 and resumed July 2023.
    df["is_maunakea"] = (df["date"] >= "2022-12-01") & (df["date"] <= "2023-07-31")

    if handle_maunakea == "exclude":
        df = df[~df["is_maunakea"]].copy()

    df = df.sort_values("t").reset_index(drop=True)
    return df


def split_train_test(
    df: pd.DataFrame,
    split_date: str = "2016-01-01",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the Keeling dataset into training and held-out test partitions.

    PRD Specification:
    - Train: March 1958 to December 2015
    - Held-out: January 2016 to latest available month (Sep 2026)

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Keeling DataFrame.
    split_date : str, default "2016-01-01"
        Date threshold dividing train and held-out records.

    Returns
    -------
    train_df, test_df : Tuple[pd.DataFrame, pd.DataFrame]
    """
    threshold = pd.to_datetime(split_date)
    train_df = df[df["date"] < threshold].copy().reset_index(drop=True)
    test_df = df[df["date"] >= threshold].copy().reset_index(drop=True)

    if train_df.empty:
        raise ValueError(f"Training split is empty for split date {split_date}")
    if test_df.empty:
        raise ValueError(f"Held-out test split is empty for split date {split_date}")

    return train_df, test_df
