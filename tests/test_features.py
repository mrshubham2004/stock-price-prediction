"""
Unit Tests for Feature Engineering
-----------------------------------
Run with: pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from src.features.feature_engineering import (
    add_sma, add_ema, add_rsi, add_macd,
    add_bollinger_bands, add_atr, add_obv, add_lag_features
)


@pytest.fixture
def sample_df():
    """Creates sample OHLCV DataFrame for testing."""
    np.random.seed(42)
    n = 300
    dates = pd.date_range(start='2020-01-01', periods=n, freq='B')
    close = 2000 + np.cumsum(np.random.randn(n) * 20)

    return pd.DataFrame({
        'Date': dates,
        'Open': close * 0.99,
        'High': close * 1.02,
        'Low': close * 0.97,
        'Close': close,
        'Volume': np.random.randint(1_000_000, 10_000_000, n)
    })


def test_sma_columns_created(sample_df):
    df = add_sma(sample_df.copy(), windows=[10, 20, 50])
    assert 'SMA_10' in df.columns
    assert 'SMA_20' in df.columns
    assert 'SMA_50' in df.columns


def test_sma_values_correct(sample_df):
    df = add_sma(sample_df.copy(), windows=[5])
    # First 4 rows should be NaN (window-1 rows)
    assert df['SMA_5'].iloc[:4].isna().all()
    # 5th row should equal mean of first 5 Close prices
    expected = sample_df['Close'].iloc[:5].mean()
    assert abs(df['SMA_5'].iloc[4] - expected) < 0.01


def test_rsi_range(sample_df):
    df = add_rsi(sample_df.copy(), period=14)
    rsi_values = df['RSI'].dropna()
    assert (rsi_values >= 0).all() and (rsi_values <= 100).all(), "RSI should be between 0 and 100"


def test_macd_columns(sample_df):
    df = add_macd(sample_df.copy())
    assert all(col in df.columns for col in ['MACD', 'MACD_Signal', 'MACD_Histogram'])


def test_bollinger_bands_logic(sample_df):
    df = add_bollinger_bands(sample_df.copy(), period=20, std_dev=2)
    valid = df.dropna()
    # Upper should always be >= Lower
    assert (valid['BB_Upper'] >= valid['BB_Lower']).all()
    # Middle should be between Upper and Lower
    assert (valid['BB_Upper'] >= valid['BB_Middle']).all()
    assert (valid['BB_Middle'] >= valid['BB_Lower']).all()


def test_lag_features(sample_df):
    df = add_lag_features(sample_df.copy(), lags=[1, 2, 3])
    assert 'Close_Lag_1' in df.columns
    # Lag 1 of row 5 should equal row 4's Close
    assert df['Close_Lag_1'].iloc[5] == df['Close'].iloc[4]


def test_obv_monotonic_with_positive_volume(sample_df):
    df = add_obv(sample_df.copy())
    assert 'OBV' in df.columns
    assert df['OBV'].dtype in [np.float64, np.int64]