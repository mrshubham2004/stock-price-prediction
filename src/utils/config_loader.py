"""
Utility to load YAML and JSON configuration files.
"""

import yaml
import json
import os
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_yaml_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from a YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Configuration loaded from: {config_path}")
    return config


def load_json_params(params_path: str = "config/params.json") -> dict:
    """Load parameters from a JSON file."""
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"Params file not found: {params_path}")
    
    with open(params_path, "r") as f:
        params = json.load(f)
    
    logger.info(f"Parameters loaded from: {params_path}")
    return params