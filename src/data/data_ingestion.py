"""
Data Ingestion Module
---------------------
Downloads historical RELIANCE stock data from Yahoo Finance
and saves it as a raw CSV file.

Why Yahoo Finance?
- Free, no API key required
- Provides OHLCV data (Open, High, Low, Close, Volume)
- Supports NSE stocks with .NS suffix
"""

import yfinance as yf
import pandas as pd
import os
from src.utils.logger import get_logger
from src.utils.config_loader import load_yaml_config

logger = get_logger(__name__)


def download_stock_data(
    ticker: str,
    start_date: str,
    end_date: str,
    save_path: str
) -> pd.DataFrame:
    """
    Downloads stock data from Yahoo Finance.

    Args:
        ticker: Stock ticker symbol (e.g., 'RELIANCE.NS')
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        save_path: Path to save the raw CSV

    Returns:
        DataFrame with OHLCV data
    """
    logger.info(f"Downloading data for {ticker} from {start_date} to {end_date}")

    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date, end=end_date)

    if df.empty:
        raise ValueError(f"No data downloaded for ticker: {ticker}")

    # Reset index so Date becomes a column
    df.reset_index(inplace=True)
    df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)

    # Keep only essential OHLCV columns
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

    logger.info(f"Downloaded {len(df)} rows | Date range: {df['Date'].min()} to {df['Date'].max()}")

    # Save raw data
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info(f"Raw data saved to: {save_path}")

    return df


def load_raw_data(file_path: str) -> pd.DataFrame:
    """Loads raw CSV data from disk."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    df = pd.read_csv(file_path, parse_dates=['Date'])
    logger.info(f"Loaded {len(df)} rows from {file_path}")
    return df


if __name__ == "__main__":
    config = load_yaml_config()
    df = download_stock_data(
        ticker=config['data']['ticker'],
        start_date=config['data']['start_date'],
        end_date=config['data']['end_date'],
        save_path=config['data']['raw_data_path']
    )
    print(df.head())
    print(f"\nData shape: {df.shape}")
    print(f"\nColumn info:\n{df.dtypes}")