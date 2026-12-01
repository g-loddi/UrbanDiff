"""
Configuration management module for loading and accessing model settings.
"""
import json
import os
from typing import Dict, Any

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "model_config.json")


def load_config(config_path: str | None = None) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to the configuration JSON file
        
    Returns:
        Dictionary containing all configurations
    """
    resolved_path = config_path or DEFAULT_CONFIG_PATH
    if not os.path.isabs(resolved_path):
        resolved_path = os.path.join(REPO_ROOT, resolved_path)

    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")
    
    with open(resolved_path, 'r') as f:
        config = json.load(f)
    
    return config


def get_insee_csv_cities(insee_dir: str | None = None) -> list[str]:
    """Return city names inferred from CSV filenames in data/insee_data."""
    if insee_dir is None:
        repo_root = os.path.dirname(os.path.abspath(__file__))
        insee_dir = os.path.join(repo_root, "data", "insee_data")

    if not os.path.isdir(insee_dir):
        return []

    cities = []
    for name in os.listdir(insee_dir):
        if not name.lower().endswith(".csv"):
            continue
        city = os.path.splitext(name)[0]
        if city:
            cities.append(city)
    return sorted(set(cities))


def get_city_dims() -> Dict[str, tuple[int, int]]:
    """Return city dims from dataset_config.city_dims in model_config.json."""
    dims = DATASET_CONFIG.get('city_dims', None)
    if not isinstance(dims, dict) or not dims:
        raise ValueError("Missing required dataset_config.city_dims in model_config.json")

    parsed: Dict[str, tuple[int, int]] = {}
    for city, rc in dims.items():
        if not isinstance(rc, (list, tuple)) or len(rc) != 2:
            raise ValueError(f"Invalid city_dims entry for '{city}': expected [rows, cols]")
        parsed[str(city)] = (int(rc[0]), int(rc[1]))

    return parsed

# Load configurations at module level
try:
    CONFIG = load_config()
    MODEL_CONFIGS = CONFIG['model_configs']
    TRAINING_CONFIG = CONFIG['training_config']
    VALIDATION_CONFIG = CONFIG.get('validation_config', {})
    DATASET_CONFIG = CONFIG['dataset_config']
except Exception as e:
    print(f"Error loading configuration: {e}")
    # Provide default configurations if loading fails
    CONFIG = {}
    MODEL_CONFIGS = {}
    TRAINING_CONFIG = {}
    VALIDATION_CONFIG = {}
    DATASET_CONFIG = {}

__all__ = [
    'CONFIG',
    'MODEL_CONFIGS',
    'TRAINING_CONFIG',
    'VALIDATION_CONFIG',
    'DATASET_CONFIG',
    'DEFAULT_CONFIG_PATH',
    'load_config',
    'get_city_dims',
    'get_insee_csv_cities',
]
