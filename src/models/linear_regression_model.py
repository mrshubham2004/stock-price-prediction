"""
Linear Regression Model
-----------------------
Baseline model — simple but interpretable.
We use it to establish a performance benchmark.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
from src.utils.logger import get_logger

logger = get_logger(__name__)


def prepare_features_for_sklearn(df: pd.DataFrame, target: str = 'Close'):
    """
    Prepares X and y — excludes raw OHLC columns and lag features
    to prevent data leakage in Linear Regression and Random Forest.

    Lag features like Close_Lag_1 ≈ Close (today), causing LR to
    trivially learn 'tomorrow = today' → perfect but useless scores.

    We keep only TRUE predictive signals:
    - Technical indicators (RSI, MACD, Bollinger, ATR, OBV etc.)
    - Volume
    - Derived features (returns, volatility, candlestick patterns)
    """
    # Columns that cause leakage — too directly related to target
    leakage_cols = [
        'Date', target,
        'Open', 'High', 'Low',          # raw OHLC (future info at prediction time)
        'Close_Lag_1', 'Close_Lag_2',   # yesterday's price ≈ today's price
        'Close_Lag_3', 'Close_Lag_5',   # still very high correlation
        'Close_Lag_10',
        'BB_Upper', 'BB_Lower',          # derived directly from Close
        'BB_Middle',
        'SMA_10', 'SMA_20',              # short SMAs heavily track Close
        'EMA_12',
    ]

    feature_cols = [c for c in df.columns if c not in leakage_cols]

    X = df[feature_cols].values
    y = df[target].values

    return X, y, feature_cols


def train_linear_regression(X_train, y_train, save_dir: str = "models"):
    """Trains Linear Regression model and saves it."""
    logger.info("Training Linear Regression model...")
    
    model = LinearRegression(fit_intercept=True)
    model.fit(X_train, y_train)
    
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "linear_regression.pkl")
    joblib.dump(model, model_path)
    logger.info(f"Linear Regression model saved to {model_path}")
    
    return model


def load_linear_regression(model_path: str = "models/linear_regression.pkl"):
    """Loads saved Linear Regression model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


def get_feature_importance(model, feature_cols: list) -> pd.DataFrame:
    """Returns coefficient-based feature importance."""
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', key=abs, ascending=False)
    return importance_df