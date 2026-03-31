"""
Random Forest Model
-------------------
Predicts absolute Close price using only non-leaking features.
Uses MinMaxScaler to normalize features before training —
this helps RF handle the wide price range (1000 to 3000 INR).
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
from src.utils.logger import get_logger

logger = get_logger(__name__)

# These are the ONLY features RF should use
# Excludes raw OHLC and lag features (leakage)
# Excludes long SMAs (EMA_26, SMA_50, SMA_200) that track price too closely
RF_FEATURES = [
    'Volume',
    'RSI',
    'MACD', 'MACD_Signal', 'MACD_Histogram',
    'BB_Width', 'BB_Percent',
    'ATR',
    'OBV',
    'Daily_Return',
    'Volatility_10d', 'Volatility_30d',
    'Price_vs_52W_High', 'Price_vs_52W_Low',
    'Candle_Body', 'Upper_Shadow', 'Lower_Shadow', 'Is_Bullish',
]


def prepare_rf_features(df: pd.DataFrame, target: str = 'Close'):
    """
    Uses only pure technical indicator features.
    No raw price columns, no lag features, no long-window SMAs.
    These are signals a trader would use — not derived from Close directly.
    """
    # Only keep features that actually exist in df
    feature_cols = [f for f in RF_FEATURES if f in df.columns]

    X = df[feature_cols].values
    y = df[target].values

    logger.info(f"RF using {len(feature_cols)} features: {feature_cols}")
    return X, y, feature_cols


def train_random_forest(X_train, y_train, config: dict, save_dir: str = "models"):
    """Trains Random Forest with scaling."""
    rf_cfg = config['models']['random_forest']

    logger.info("Training Random Forest model...")
    logger.info(f"Hyperparameters: {rf_cfg}")

    # Scale features — RF is not scale-invariant for feature importance
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = RandomForestRegressor(
        n_estimators=rf_cfg['n_estimators'],
        max_depth=rf_cfg['max_depth'],
        min_samples_split=rf_cfg['min_samples_split'],
        min_samples_leaf=rf_cfg.get('min_samples_leaf', 2),
        max_features=rf_cfg.get('max_features', 'sqrt'),
        random_state=rf_cfg['random_state'],
        n_jobs=rf_cfg['n_jobs']
    )
    model.fit(X_train_scaled, y_train)

    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(model, os.path.join(save_dir, "random_forest.pkl"))
    joblib.dump(scaler, os.path.join(save_dir, "rf_scaler.pkl"))
    logger.info(f"Random Forest model saved to: {save_dir}")

    return model, scaler


def get_feature_importance(model, feature_cols: list) -> pd.DataFrame:
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).reset_index(drop=True)
    logger.info(f"Top 5 important features:\n{importance_df.head()}")
    return importance_df


def walk_forward_validation(df: pd.DataFrame, target: str,
                             config: dict, n_splits: int = 5):
    """Walk-forward validation with pure indicator features."""
    logger.info(f"Running walk-forward validation with {n_splits} splits...")

    feature_cols = [f for f in RF_FEATURES if f in df.columns]
    X = df[feature_cols].values
    y = df[target].values

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_scores = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        scaler = MinMaxScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        model = RandomForestRegressor(
            n_estimators=config['models']['random_forest']['n_estimators'],
            max_depth=config['models']['random_forest']['max_depth'],
            random_state=42, n_jobs=-1
        )
        model.fit(X_tr_s, y_tr)
        preds = model.predict(X_te_s)

        rmse = np.sqrt(np.mean((y_te - preds) ** 2))
        mape = np.mean(np.abs((y_te - preds) / y_te)) * 100
        fold_scores.append({
            'Fold': fold + 1,
            'RMSE': round(rmse, 2),
            'MAPE': round(mape, 2)
        })
        logger.info(f"Fold {fold+1} — RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")

    return pd.DataFrame(fold_scores)


def load_random_forest(model_path: str = "models/random_forest.pkl"):
    return joblib.load(model_path)