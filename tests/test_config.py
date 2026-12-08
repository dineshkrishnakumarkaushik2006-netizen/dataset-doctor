
from dataset_doctor.config import load_config


def test_default_config():
    config = load_config()

    assert config["project"]["name"] == "Dataset Doctor"
    assert config["project"]["version"] == "0.1.0"


def test_dataset_directories():
    config = load_config()

    assert "raw_dir" in config["dataset"]
    assert "processed_dir" in config["dataset"]
    assert "quarantine_dir" in config["dataset"]


def test_validation_config():
    config = load_config()

    assert config["validation"]["timestamp_tolerance"] > 0
