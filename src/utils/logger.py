"""
Custom logger utility for the Stock Price Prediction project.
Logs to both console and a file for easy debugging.
Works in both Windows terminal AND Jupyter Notebook.
"""

import logging
import os
import sys
import io
from datetime import datetime


def get_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    """
    Creates and returns a configured logger.
    Compatible with Windows terminal and Jupyter Notebook.

    Args:
        name: Logger name (usually __name__)
        log_dir: Directory to save log files

    Returns:
        Configured logging.Logger instance
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid adding duplicate handlers
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ── Console Handler ───────────────────────────────────────
    # Jupyter Notebook stdout has no .buffer attribute
    # Terminal stdout has .buffer attribute
    if hasattr(sys.stdout, 'buffer'):
        # Running in normal Windows terminal
        stream = io.TextIOWrapper(
            sys.stdout.buffer,
            encoding='utf-8',
            errors='replace'
        )
        console_handler = logging.StreamHandler(stream)
    else:
        # Running inside Jupyter Notebook
        console_handler = logging.StreamHandler(sys.stdout)

    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ── File Handler ──────────────────────────────────────────
    try:
        log_filename = os.path.join(
            log_dir,
            f"project_{datetime.now().strftime('%Y%m%d')}.log"
        )
        file_handler = logging.FileHandler(log_filename, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception:
        # If log file can't be created, just use console
        pass

    return logger