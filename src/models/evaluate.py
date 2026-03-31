"""
Model Evaluation Module
------------------------
Calculates and compares performance metrics for all models.

Metrics used:
- MAE  (Mean Absolute Error)      → Average prediction error in ₹
- RMSE (Root Mean Square Error)   → Penalizes large errors more
- MAPE (Mean Absolute Percentage) → Error as % (easy to interpret)
- R²   (R-squared)               → How well model explains variance (1.0 = perfect)
"""

import numpy as np
import pandas as pd
import os
from src.utils.logger import get_logger

logger = get_logger(__name__)


def mean_absolute_percentage_error(y_true, y_pred):
    """MAPE — avoids division by zero."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_metrics(y_true, y_pred, model_name: str = "Model") -> dict:
    """Calculates all evaluation metrics for a model."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = mean_absolute_percentage_error(y_true, y_pred)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    metrics = {
        'Model': model_name,
        'MAE (INR)': round(mae, 2),
        'RMSE (INR)': round(rmse, 2),
        'MAPE (%)': round(mape, 2),
        'R² Score': round(r2, 4)
    }

    logger.info(f"\n{'='*50}")
    logger.info(f"Evaluation Results — {model_name}")
    logger.info(f"{'='*50}")
    for k, v in metrics.items():
        if k != 'Model':
            print(f"  {k}: {v}")   # print() is always UTF-8 safe
            logger.info("  %s: %s", k, v)

    return metrics


def compare_models(results_list: list) -> pd.DataFrame:
    """
    Creates a comparison table of all models.

    Args:
        results_list: List of metric dicts from calculate_metrics()

    Returns:
        DataFrame with model comparison
    """
    comparison_df = pd.DataFrame(results_list)
    comparison_df = comparison_df.set_index('Model')

    logger.info(f"\nModel Comparison:\n{comparison_df.to_string()}")
    return comparison_df


def save_predictions(dates, y_true, predictions_dict: dict, save_path: str):
    """Saves all model predictions to a CSV file."""
    results_df = pd.DataFrame({'Date': dates, 'Actual_Close': y_true})

    for model_name, preds in predictions_dict.items():
        results_df[f'Predicted_{model_name}'] = preds

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    results_df.to_csv(save_path, index=False)
    logger.info(f"Predictions saved to: {save_path}")
    return results_df