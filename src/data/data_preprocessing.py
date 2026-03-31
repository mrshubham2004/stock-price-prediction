"""
Data Preprocessing Module
--------------------------
Handles:
- Missing value treatment
- Outlier detection (IQR method)
- Data validation
- Train/test splitting (time-aware — NO random shuffle for time series)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os
import joblib
from src.utils.logger import get_logger

logger = get_logger(__name__)


def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Reports and handles missing values."""
    missing = df.isnull().sum()
    if missing.any():
        logger.warning(f"Missing values found:\n{missing[missing > 0]}")
        # Forward fill for time series (better than dropping rows)
        df = df.ffill().bfill()
        logger.info("Missing values filled using forward fill strategy")
    else:
        logger.info("No missing values found")
    return df


def remove_outliers_iqr(df: pd.DataFrame, column: str, factor: float = 3.0) -> pd.DataFrame:
    """
    Removes extreme outliers using IQR method.
    Uses factor=3.0 (lenient) to avoid removing genuine price spikes.
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR

    before = len(df)
    df = df[(df[column] >= lower) & (df[column] <= upper)]
    removed = before - len(df)

    if removed > 0:
        logger.warning(f"Removed {removed} outlier rows from column '{column}'")
    return df


def time_series_split(df: pd.DataFrame, test_size: float = 0.2):
    """
    Splits data chronologically — IMPORTANT for time series.
    Never use random split for stock data (it causes data leakage).

    Returns:
        train_df, test_df
    """
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    logger.info(f"Train set: {len(train_df)} rows ({train_df['Date'].min()} to {train_df['Date'].max()})")
    logger.info(f"Test set:  {len(test_df)} rows  ({test_df['Date'].min()} to {test_df['Date'].max()})")

    return train_df, test_df


def scale_features(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list, save_dir: str = "models"):
    """
    Scales features using MinMaxScaler.
    CRITICAL: Fit only on training data, then transform both train and test.
    This prevents look-ahead bias.
    """
    os.makedirs(save_dir, exist_ok=True)
    scaler = MinMaxScaler(feature_range=(0, 1))

    train_scaled = train_df.copy()
    test_scaled = test_df.copy()

    train_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_scaled[feature_cols] = scaler.transform(test_df[feature_cols])

    # Save scaler for future use (inverse transform predictions)
    scaler_path = os.path.join(save_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    return train_scaled, test_scaled, scaler


def preprocess_pipeline(df: pd.DataFrame, test_size: float = 0.2, save_path: str = None):
    """Full preprocessing pipeline."""
    logger.info("Starting preprocessing pipeline...")

    df = check_missing_values(df)
    df = remove_outliers_iqr(df, column='Close', factor=3.0)
    df = df.sort_values('Date').reset_index(drop=True)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info(f"Processed data saved to: {save_path}")

    train_df, test_df = time_series_split(df, test_size=test_size)
    logger.info("Preprocessing pipeline completed succcessfully")

    return df, train_df, test_df