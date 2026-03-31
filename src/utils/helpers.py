"""
Helper utilities — miscellaneous functions used across the project.
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_project_dirs():
    """Creates all required project directories."""
    dirs = [
        'data/raw', 'data/processed', 'data/external',
        'models', 'reports/figures', 'logs', 'config'
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logger.info("Project directories created sucessfully")


def save_metrics_report(metrics_list: list, save_path: str = "reports/metrics_report.json"):
    """Saves evaluation metrics as a JSON report."""
    report = {
        'timestamp': datetime.now().isoformat(),
        'stock': 'RELIANCE.NS',
        'models': metrics_list
    }
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=4)
    logger.info(f"Metrics report saved to: {save_path}")


def print_section(title: str):
    """Prints a formatted section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")