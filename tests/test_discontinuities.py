
import numpy as np
import pytest

from dataset_doctor.validators.discontinuities import (
    validate_discontinuities,
)


def test_detects_sudden_position_jump():

    values = np.array([
        [100, 100],
        [102, 101],
        [104, 102],
        [106, 103],
        [300, 350],
        [110, 105],
        [112, 106],
    ])

    issues = validate_discontinuities(
        values,
        feature_name="observation.state",
    )

    assert len(issues) >= 1
    assert all(
        issue["type"] == "sudden_discontinuity"
        for issue in issues
    )


def test_detects_action_spike():

    actions = np.array([
        [1, 1],
        [2, 2],
        [3, 3],
        [4, 4],
        [100, 100],
        [5, 5],
        [6, 6],
    ])

    issues = validate_discontinuities(
        actions,
        feature_name="action",
    )

    assert len(issues) >= 1


def test_healthy_signal_has_no_issues():

    values = np.array([
        [10, 10],
        [11, 11],
        [12, 12],
        [13, 13],
        [14, 14],
        [15, 15],
    ])

    issues = validate_discontinuities(
        values,
        feature_name="observation.state",
    )

    assert issues == []


def test_empty_signal():

    issues = validate_discontinuities(
        [],
        feature_name="action",
    )

    assert issues == []


def test_handles_nan_values():

    values = np.array([
        [10, 10],
        [11, 11],
        [np.nan, np.nan],
        [13, 13],
        [14, 14],
    ])

    issues = validate_discontinuities(
        values,
        feature_name="observation.state",
    )

    assert isinstance(issues, list)


def test_frame_index_mismatch():

    values = np.array([
        [1, 1],
        [2, 2],
        [3, 3],
    ])

    with pytest.raises(ValueError):
        validate_discontinuities(
            values,
            feature_name="action",
            frame_indices=[0, 1],
        )


def test_rejects_non_increasing_frames():

    values = np.array([
        [1, 1],
        [2, 2],
        [3, 3],
    ])

    with pytest.raises(ValueError):
        validate_discontinuities(
            values,
            feature_name="action",
            frame_indices=[0, 2, 1],
        )


def test_rejects_invalid_threshold():

    with pytest.raises(ValueError):
        validate_discontinuities(
            [[1, 1], [2, 2], [3, 3]],
            feature_name="action",
            z_threshold=0,
        )
