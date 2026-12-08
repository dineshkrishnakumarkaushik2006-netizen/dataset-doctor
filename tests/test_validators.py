
import numpy as np

from dataset_doctor.validators.timestamps import validate_timestamps
from dataset_doctor.validators.frames import validate_frame_indices
from dataset_doctor.validators.values import validate_numeric_values
from dataset_doctor.validators.schema import validate_schema


def test_detect_irregular_timestamps():
    issues = validate_timestamps(
        [0.0, 0.1, 0.2, 0.5],
        expected_fps=10,
        tolerance=0.001,
    )

    assert any(
        issue["type"] == "irregular_intervals"
        for issue in issues
    )


def test_detect_duplicate_timestamps():
    issues = validate_timestamps(
        [0.0, 0.1, 0.1, 0.2]
    )

    assert any(
        issue["type"] == "duplicate_timestamps"
        for issue in issues
    )


def test_detect_missing_frames():
    issues = validate_frame_indices(
        [0, 1, 2, 4, 5]
    )

    assert any(
        issue["type"] == "missing_frame_indices"
        for issue in issues
    )


def test_detect_duplicate_frames():
    issues = validate_frame_indices(
        [0, 1, 2, 2, 3]
    )

    assert any(
        issue["type"] == "duplicate_frame_indices"
        for issue in issues
    )


def test_detect_nan_values():
    issues = validate_numeric_values(
        [1.0, np.nan, 3.0],
        "observation.state",
    )

    assert any(
        issue["type"] == "nan_values"
        for issue in issues
    )


def test_detect_infinite_values():
    issues = validate_numeric_values(
        [1.0, np.inf, 3.0],
        "action",
    )

    assert any(
        issue["type"] == "infinite_values"
        for issue in issues
    )


def test_detect_missing_columns():
    issues = validate_schema([
        "episode_index",
        "frame_index",
        "action",
    ])

    assert issues[0]["type"] == "missing_columns"
