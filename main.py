"""
main.py — Entry point for the full ML pipeline.
============================================================
Runs the complete pipeline:
  1. Data download & preprocessing
  2. Feature engineering
  3. Train all models (Linear Regression, Random Forest, LSTM)
  4. Evaluate & compare models
  5. Generate all visualizations
  6. Save reports

Usage:
    python main.py
============================================================
"""
# Suppress TensorFlow warnings — cosmetic only, does not affect results
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'        # Hide TF C++ logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'        # Hide oneDNN notice

import warnings
warnings.filterwarnings('ignore')

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from src.utils.config_loader import load_yaml_config
from src.utils.logger import get_logger
from src.utils.helpers import create_project_dirs, save_metrics_report, print_section
from src.data.data_ingestion import download_stock_data, load_raw_data
from src.data.data_preprocessing import preprocess_pipeline, time_series_split
from src.features.feature_engineering import build_features
from src.models.linear_regression_model import (
    prepare_features_for_sklearn, train_linear_regression
)
from src.models.random_forest_model import (
    train_random_forest, get_feature_importance, walk_forward_validation
)
from src.models.evaluate import calculate_metrics, compare_models, save_predictions
from src.visualization.plots import (
    plot_stock_history, plot_technical_indicators,
    plot_model_predictions, plot_feature_importance,
    plot_metrics_comparison
)

logger = get_logger(__name__)


def main():
    # ─── Setup ────────────────────────────────────────────
    print_section("RELIANCE Stock Price Prediction — Full ML Pipeline")
    create_project_dirs()
    config = load_yaml_config()

    # ─── Step 1: Data Ingestion ───────────────────────────
    print_section("Step 1: Data Ingestion")
    raw_path = config['data']['raw_data_path']

    if os.path.exists(raw_path):
        logger.info("Raw data already exists, loading from disk...")
        raw_df = load_raw_data(raw_path)
    else:
        raw_df = download_stock_data(
            ticker=config['data']['ticker'],
            start_date=config['data']['start_date'],
            end_date=config['data']['end_date'],
            save_path=raw_path
        )

    # ─── Step 2: Feature Engineering ─────────────────────
    print_section("Step 2: Feature Engineering")
    feat_path = config['data']['feature_data_path']

    if os.path.exists(feat_path):
        logger.info("Feature data exists, loading from disk...")
        feature_df = pd.read_csv(feat_path, parse_dates=['Date'])
    else:
        processed_df, _, _ = preprocess_pipeline(
            df=raw_df,
            test_size=config['data']['test_size'],
            save_path=config['data']['processed_data_path']
        )
        feature_df = build_features(processed_df, config, save_path=feat_path)

    logger.info(f"Feature set: {feature_df.shape[0]} rows × {feature_df.shape[1]} columns")

    # ─── Step 3: EDA Visualizations ──────────────────────
    print_section("Step 3: Visualizations (EDA)")
    fig_dir = config['paths']['figures_dir']
    plot_stock_history(feature_df, save_dir=fig_dir)
    plot_technical_indicators(feature_df, save_dir=fig_dir)

    # ─── Step 4: Train/Test Split ─────────────────────────
    print_section("Step 4: Train/Test Split")
    train_df, test_df = time_series_split(feature_df, test_size=config['data']['test_size'])

    target = config['features']['target_column']
    X_train, y_train, feat_cols = prepare_features_for_sklearn(train_df, target=target)
    X_test, y_test, _ = prepare_features_for_sklearn(test_df, target=target)
    dates_test = test_df['Date'].values
    dates_train = train_df['Date'].values

    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

    all_metrics = []
    all_predictions = {}

    # ─── Step 5: Linear Regression ───────────────────────
    print_section("Step 5: Linear Regression")
    lr_model = train_linear_regression(X_train, y_train, save_dir="models")
    lr_preds = lr_model.predict(X_test)
    lr_metrics = calculate_metrics(y_test, lr_preds, "Linear Regression")
    all_metrics.append(lr_metrics)
    all_predictions['Linear Regression'] = lr_preds

    # ─── Step 6: Random Forest ────────────────────────────────────
    print_section("Step 6: Random Forest")

    from src.models.random_forest_model import (
        train_random_forest, get_feature_importance,
        walk_forward_validation, prepare_rf_features
    )

    # Prepare leakage-free features
    X_train_rf, y_train_rf, feat_cols_rf = prepare_rf_features(train_df, target=target)
    X_test_rf,  y_test_rf,  _            = prepare_rf_features(test_df,  target=target)

    # Train (returns model + scaler)
    rf_model, rf_scaler = train_random_forest(X_train_rf, y_train_rf, config)

    # Scale test features using SAME scaler fitted on train
    X_test_rf_scaled = rf_scaler.transform(X_test_rf)
    rf_preds = rf_model.predict(X_test_rf_scaled)

    rf_metrics = calculate_metrics(y_test_rf, rf_preds, "Random Forest")
    all_metrics.append(rf_metrics)
    all_predictions['Random Forest'] = rf_preds

    # Feature importance chart
    importance_df = get_feature_importance(rf_model, feat_cols_rf)
    plot_feature_importance(importance_df, save_dir=fig_dir)

    # Walk-forward validation
    logger.info("Running walk-forward validation for Random Forest...")
    wf_results = walk_forward_validation(feature_df, target, config)
    logger.info(f"\nWalk-Forward Results:\n{wf_results.to_string()}")
    wf_results.to_csv("reports/walk_forward_validation.csv", index=False)

    # ─── Step 7: LSTM ─────────────────────────────────────
    print_section("Step 7: LSTM (Deep Learning)")
    try:
        from sklearn.preprocessing import MinMaxScaler
        from src.models.lstm_model import create_sequences, train_lstm

        seq_len = config['models']['lstm']['sequence_length']

        # Scale only Close price for LSTM
        close_scaler = MinMaxScaler(feature_range=(0, 1))
        train_close = close_scaler.fit_transform(train_df[['Close']])
        full_close = close_scaler.transform(feature_df[['Close']])

        # Create sequences
        split_idx = len(train_df)
        X_lstm_train, y_lstm_train = create_sequences(full_close[:split_idx], seq_len)
        X_lstm_test, y_lstm_test = create_sequences(full_close[split_idx - seq_len:], seq_len)

        val_split = int(len(X_lstm_train) * 0.9)
        X_val, y_val = X_lstm_train[val_split:], y_lstm_train[val_split:]
        X_lstm_train, y_lstm_train = X_lstm_train[:val_split], y_lstm_train[:val_split]

        lstm_model, history = train_lstm(
            X_lstm_train, y_lstm_train, X_val, y_val, config
        )

        lstm_preds_scaled = lstm_model.predict(X_lstm_test)
        lstm_preds = close_scaler.inverse_transform(lstm_preds_scaled).flatten()
        y_test_lstm = close_scaler.inverse_transform(y_lstm_test.reshape(-1, 1)).flatten()

        lstm_metrics = calculate_metrics(y_test_lstm, lstm_preds, "LSTM")
        all_metrics.append(lstm_metrics)
        all_predictions['LSTM'] = lstm_preds

        from src.visualization.plots import plot_lstm_training_history
        plot_lstm_training_history(history, save_dir=fig_dir)

        logger.info("LSTM training complete successfully")

    except ImportError:
        logger.warning("TensorFlow not installed — skipping LSTM. Run: pip install tensorflow")
    except Exception as e:
        logger.error(f"LSTM training failed: {e}")

    # ─── Step 8: Compare Models ───────────────────────────
    print_section("Step 8: Model Comparison")
    comparison_df = compare_models(all_metrics)
    print(f"\n{comparison_df.to_string()}")
    comparison_df.to_csv("reports/model_comparison.csv")
    plot_metrics_comparison(comparison_df, save_dir=fig_dir)

    # ─── Step 9: Save Predictions & Reports ───────────────
    print_section("Step 9: Save Results")
    save_predictions(
        dates=dates_test,
        y_true=y_test,
        predictions_dict={k: v for k, v in all_predictions.items() if k != 'LSTM'},
        save_path=config['evaluation']['predictions_path']
    )

    plot_model_predictions(
        dates_test=dates_test,
        y_test=y_test,
        predictions={k: v for k, v in all_predictions.items() if k != 'LSTM'},
        dates_train=dates_train,
        y_train=y_train,
        save_dir=fig_dir
    )

    save_metrics_report(all_metrics)

    print_section("Pipeline Complete!")
    logger.info("All results saved to reports/")
    logger.info("All charts saved to reports/figures/")
    logger.info("All models saved to models/")


if __name__ == "__main__":
    main()