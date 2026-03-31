"""
Master script to run the complete data pipeline.
Run this first to download and preprocess all data.

Usage:
    python src/data/make_dataset.py
"""

from src.data.data_ingestion import download_stock_data
from src.data.data_preprocessing import preprocess_pipeline
from src.features.feature_engineering import build_features
from src.utils.config_loader import load_yaml_config
from src.utils.helpers import create_project_dirs
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    logger.info("Starting data pipeline...")
    create_project_dirs()

    config = load_yaml_config()

    # Step 1: Download raw data
    raw_df = download_stock_data(
        ticker=config['data']['ticker'],
        start_date=config['data']['start_date'],
        end_date=config['data']['end_date'],
        save_path=config['data']['raw_data_path']
    )

    # Step 2: Preprocess
    processed_df, train_df, test_df = preprocess_pipeline(
        df=raw_df,
        test_size=config['data']['test_size'],
        save_path=config['data']['processed_data_path']
    )

    # Step 3: Feature engineering
    feature_df = build_features(
        df=processed_df,
        config=config,
        save_path=config['data']['feature_data_path']
    )

    logger.info(f"\nData pipeline complete!")
    logger.info(f"Raw data: {len(raw_df)} rows")
    logger.info(f"Feature data: {feature_df.shape[0]} rows, {feature_df.shape[1]} columns")
    logger.info(f"Features created: {feature_df.shape[1] - 7} technical indicators")

    return feature_df


if __name__ == "__main__":
    main()