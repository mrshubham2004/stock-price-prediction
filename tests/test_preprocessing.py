"""Unit Tests for Data Preprocessing."""

import pytest
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from src.data.data_preprocessing import (
    check_missing_values, remove_outliers_iqr, time_series_split
)


@pytest.fixture
def clean_df():
    n = 500
    dates = pd.date_range('2020-01-01', periods=n, freq='B')
    return pd.DataFrame({
        'Date': dates,
        'Open': np.random.uniform(2000, 3000, n),
        'High': np.random.uniform(2100, 3100, n),
        'Low': np.random.uniform(1900, 2900, n),
        'Close': np.random.uniform(2000, 3000, n),
        'Volume': np.random.randint(1_000_000, 10_000_000, n)
    })


def test_missing_values_filled(clean_df):
    df_with_nan = clean_df.copy()
    df_with_nan.loc[5:10, 'Close'] = np.nan
    result = check_missing_values(df_with_nan)
    assert result['Close'].isna().sum() == 0


def test_time_series_split_ratio(clean_df):
    train, test = time_series_split(clean_df, test_size=0.2)
    total = len(train) + len(test)
    assert total == len(clean_df)
    assert abs(len(test) / total - 0.2) < 0.01


def test_time_series_split_temporal_order(clean_df):
    train, test = time_series_split(clean_df, test_size=0.2)
    # All train dates must come before test dates
    assert train['Date'].max() < test['Date'].min()


def test_outlier_removal(clean_df):
    df_with_outlier = clean_df.copy()
    df_with_outlier.loc[50, 'Close'] = 999999  # Extreme outlier
    result = remove_outliers_iqr(df_with_outlier, 'Close')
    assert 999999 not in result['Close'].values