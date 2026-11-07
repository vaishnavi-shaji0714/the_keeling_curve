"""
Unit tests for data loader.
Verifies loading, column schema, train/test split, and Maunakea handling.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from keeling.loader import load_keeling_data, split_train_test, RAW_DATA_PATH, PROCESSED_DATA_PATH


def test_loader_loads_raw_file_schema():
    """Test 1: Verify data loader parses columns, types, and chronological order."""
    df = load_keeling_data(use_raw=True)
    expected_cols = [
        "year",
        "month",
        "decimal_date",
        "average",
        "deseasonalized",
        "ndays",
        "sdev",
        "unc",
        "date",
        "t",
        "is_maunakea",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing expected column: {col}"

    assert len(df) > 800, "Expected > 800 monthly records in raw file"
    assert df["year"].min() == 1958, "Observations should begin in 1958"
    assert df["month"].iloc[0] == 3, "Observations should begin in March 1958"
    assert df["t"].is_monotonic_increasing, "Time series must be strictly monotonic"
    assert not df["average"].isna().any(), "CO2 average column must not have NaNs"


def test_train_heldout_split_boundaries():
    """Test 2: Verify train/held-out split strictly adheres to PRD date bounds."""
    df = load_keeling_data(use_raw=True)
    train_df, test_df = split_train_test(df, split_date="2016-01-01")

    # PRD Requirement: Train Mar 1958 to Dec 2015; Held out Jan 2016 to latest
    assert train_df["date"].max() <= pd.Timestamp("2015-12-31"), "Train set leaked into 2016"
    assert train_df["date"].min() == pd.Timestamp("1958-03-15"), "Train set should start Mar 1958"
    assert test_df["date"].min() >= pd.Timestamp("2016-01-01"), "Test set must begin in Jan 2016"

    # Train and test must be disjoint and together equal the total dataset
    assert len(train_df) + len(test_df) == len(df)
    assert len(set(train_df["t"]).intersection(set(test_df["t"]))) == 0


def test_maunakea_gap_flagging_and_exclusion():
    """Test 3: Verify Maunakea eruption gap months (Dec 2022 to Jul 2023) handling."""
    df_included = load_keeling_data(use_raw=True, handle_maunakea="include")
    assert "is_maunakea" in df_included.columns
    # Gap is 8 months: Dec 2022 through Jul 2023
    assert df_included["is_maunakea"].sum() == 8, "Expected exactly 8 Maunakea observation months"

    # Exclude mode should drop exactly those 8 rows
    df_excluded = load_keeling_data(use_raw=True, handle_maunakea="exclude")
    assert len(df_excluded) == len(df_included) - 8
    assert df_excluded["is_maunakea"].sum() == 0


def test_loader_handles_processed_file():
    """Test 4: Verify loader functions on processed file as well."""
    if PROCESSED_DATA_PATH.exists():
        df_proc = load_keeling_data(use_raw=False)
        assert len(df_proc) > 600
        assert df_proc["year"].min() == 1974
        assert not df_proc["average"].isna().any()
