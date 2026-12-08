
import numpy as np

from dataset_doctor.validators.sensors import (
    validate_sensor_signal,
)


def test_detect_frozen_sensor():
    signal = [
        [100, 200],
        [102, 201],
        [104, 202],
        [105, 203],
        [105, 203],
        [105, 203],
        [105, 203],
        [105, 203],
        [105, 203],
        [105, 203],
        [105, 203],
        [105, 203],
        [105, 203],
    ]

    issues = validate_sensor_signal(
        signal,
        "observation.state",
        min_run_length=10,
    )

    assert any(
        issue["type"] == "potential_frozen_sensor"
        for issue in issues
    )


def test_detect_frozen_dimension_only():
    signal = [
        [100, 200],
        [102, 200],
        [104, 200],
        [106, 200],
        [108, 200],
        [110, 200],
        [112, 200],
        [114, 200],
        [116, 200],
        [118, 200],
    ]

    issues = validate_sensor_signal(
        signal,
        "observation.state",
        min_run_length=10,
    )

    assert len(issues) == 1
    assert issues[0]["dimension"] == 1


def test_healthy_changing_sensor():
    signal = [
        [100, 200],
        [102, 202],
        [104, 204],
        [106, 206],
        [108, 208],
        [110, 210],
        [112, 212],
        [114, 214],
        [116, 216],
        [118, 218],
    ]

    issues = validate_sensor_signal(
        signal,
        "observation.state",
        min_run_length=10,
    )

    assert issues == []


def test_short_constant_sequence_is_ignored():
    signal = [
        [100, 200],
        [102, 201],
        [105, 202],
        [105, 202],
        [105, 202],
        [105, 202],
        [105, 202],
    ]

    issues = validate_sensor_signal(
        signal,
        "observation.state",
        min_run_length=10,
    )

    assert issues == []


def test_nan_breaks_frozen_sequence():
    signal = [
        100,
        100,
        100,
        100,
        100,
        np.nan,
        100,
        100,
        100,
        100,
        100,
    ]

    issues = validate_sensor_signal(
        signal,
        "test_sensor",
        min_run_length=10,
    )

    assert issues == []


def test_invalid_frame_count():
    signal = [100, 101, 102]

    try:
        validate_sensor_signal(
            signal,
            "test_sensor",
            frame_indices=[0, 1],
        )
    except ValueError:
        return

    raise AssertionError(
        "Expected ValueError for mismatched frame indices"
    )
