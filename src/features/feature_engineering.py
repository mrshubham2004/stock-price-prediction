"""
Feature Engineering Module
---------------------------
Creates technical indicators that traders actually use.
These features give our ML models real financial signals.

Indicators included:
- SMA (Simple Moving Average)      → Trend direction
- EMA (Exponential Moving Average) → Trend with more recent weight
- RSI (Relative Strength Index)    → Momentum / overbought-oversold
- MACD                             → Trend + momentum
- Bollinger Bands                  → Volatility
- ATR (Average True Range)         → Volatility measurement
- OBV (On-Balance Volume)          → Volume-based trend
- Lag features                     → Past price patterns
- Price returns                    → Percentage change signals
"""

import pandas as pd
import numpy as np
from src.utils.logger import get_logger

logger = get_logger(__name__)


def add_sma(df: pd.DataFrame, windows: list) -> pd.DataFrame:
    """Simple Moving Averages."""
    for w in windows:
        df[f'SMA_{w}'] = df['Close'].rolling(window=w).mean()
    logger.info(f"Added SMA features: {windows}")
    return df


def add_ema(df: pd.DataFrame, windows: list) -> pd.DataFrame:
    """Exponential Moving Averages — gives more weight to recent prices."""
    for w in windows:
        df[f'EMA_{w}'] = df['Close'].ewm(span=w, adjust=False).mean()
    logger.info(f"Added EMA features: {windows}")
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Relative Strength Index (RSI).
    RSI > 70 → Overbought (likely to fall)
    RSI < 30 → Oversold (likely to rise)
    """
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    logger.info("Added RSI feature")
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """
    MACD = EMA(12) - EMA(26)
    Signal line = EMA(9) of MACD
    Histogram = MACD - Signal
    """
    ema_fast = df['Close'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['Close'].ewm(span=slow, adjust=False).mean()

    df['MACD'] = ema_fast - ema_slow
    df['MACD_Signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    logger.info("Added MACD features")
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20, std_dev: float = 2) -> pd.DataFrame:
    """
    Bollinger Bands:
    Middle Band = SMA(20)
    Upper Band  = Middle + 2*std
    Lower Band  = Middle - 2*std
    %B shows where price is within the bands (0-1 range)
    """
    df['BB_Middle'] = df['Close'].rolling(window=period).mean()
    rolling_std = df['Close'].rolling(window=period).std()
    df['BB_Upper'] = df['BB_Middle'] + std_dev * rolling_std
    df['BB_Lower'] = df['BB_Middle'] - std_dev * rolling_std
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
    df['BB_Percent'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
    logger.info("Added Bollinger Bands features")
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Average True Range — measures market volatility.
    High ATR = high volatility = risky period.
    """
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()

    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = true_range.ewm(span=period, adjust=False).mean()
    logger.info("Added ATR feature")
    return df


def add_obv(df: pd.DataFrame) -> pd.DataFrame:
    """
    On-Balance Volume (OBV).
    Rising OBV = buying pressure (bullish signal)
    Falling OBV = selling pressure (bearish signal)
    """
    direction = df['Close'].diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    df['OBV'] = (direction * df['Volume']).cumsum()
    logger.info("Added OBV feature")
    return df


def add_lag_features(df: pd.DataFrame, lags: list, column: str = 'Close') -> pd.DataFrame:
    """
    Lag features: past N-day prices.
    Gives the model memory of recent price history.
    """
    for lag in lags:
        df[f'{column}_Lag_{lag}'] = df[column].shift(lag)
    logger.info(f"Added lag features for lags: {lags}")
    return df


def add_price_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Daily return and rolling volatility."""
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility_10d'] = df['Daily_Return'].rolling(10).std()
    df['Volatility_30d'] = df['Daily_Return'].rolling(30).std()

    # Price relative to recent highs/lows
    df['Price_vs_52W_High'] = df['Close'] / df['Close'].rolling(252).max()
    df['Price_vs_52W_Low'] = df['Close'] / df['Close'].rolling(252).min()
    logger.info("Added price return features")
    return df


def add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Simple candlestick-based features."""
    df['Candle_Body'] = (df['Close'] - df['Open']).abs()
    df['Upper_Shadow'] = df['High'] - df[['Open', 'Close']].max(axis=1)
    df['Lower_Shadow'] = df[['Open', 'Close']].min(axis=1) - df['Low']
    df['Is_Bullish'] = (df['Close'] > df['Open']).astype(int)
    logger.info("Added candlestick pattern features")
    return df


def build_features(df: pd.DataFrame, config: dict, save_path: str = None) -> pd.DataFrame:
    """
    Master function — applies all feature engineering steps.

    Args:
        df: Preprocessed OHLCV DataFrame
        config: Configuration dict from config.yaml
        save_path: Optional path to save feature DataFrame

    Returns:
        DataFrame with all engineered features
    """
    logger.info("Starting feature engineering pipeline...")

    feat_cfg = config['features']

    df = add_sma(df, windows=feat_cfg['sma_windows'])
    df = add_ema(df, windows=feat_cfg['ema_windows'])
    df = add_rsi(df, period=feat_cfg['rsi_period'])
    df = add_macd(df, fast=feat_cfg['macd_fast'], slow=feat_cfg['macd_slow'], signal=feat_cfg['macd_signal'])
    df = add_bollinger_bands(df, period=feat_cfg['bollinger_period'], std_dev=feat_cfg['bollinger_std'])
    df = add_atr(df, period=feat_cfg['atr_period'])
    df = add_obv(df)
    df = add_lag_features(df, lags=feat_cfg['lags'])
    df = add_price_returns(df)
    df = add_candlestick_patterns(df)

    # Drop NaN rows created by rolling windows
    original_len = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(f"Dropped {original_len - len(df)} rows with NaN (from rolling windows)")
    logger.info(f"Final feature set: {df.shape[1]} columns, {df.shape[0]} rows")

    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info(f"Feature data saved to: {save_path}")

    return df