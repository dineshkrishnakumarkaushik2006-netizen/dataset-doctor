
from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_CONFIG = {
    "project": {
        "name": "Dataset Doctor",
        "version": "0.1.0",
    },
    "dataset": {
        "raw_dir": "datasets/raw",
        "processed_dir": "datasets/processed",
        "quarantine_dir": "datasets/quarantine",
    },
    "validation": {
        "timestamp_tolerance": 0.001,
        "missing_value_threshold": 0.0,
    },
    "processing": {
        "workers": 4,
        "batch_size": 100,
    },
}


def load_config(config_path: str | None = None) -> dict:
    if config_path is None:
        return DEFAULT_CONFIG.copy()

    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Configuration not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    return config
