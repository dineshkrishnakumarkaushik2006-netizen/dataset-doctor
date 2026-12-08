
import numpy as np
import pytest

from dataset_doctor.validators.episode_sync import (
    match_timestamps_one_to_one,
)


def test_perfect_timestamp_alignment():
    timestamps = [0.0, 0.1, 0.2, 0.3]

    result = match_timestamps_one_to_one(
        timestamps,
        timestamps,
        tolerance_seconds=0.001,
    )

    assert result["matched_sample_count"] == 4
    assert result["match_rate"] == 1.0
    assert result["unmatched_reference_count"] == 0
    assert result["unmatched_stream_count"] == 0


def test_constant_offset_within_tolerance():
    reference = [0.0, 0.1, 0.2, 0.3]
    stream = [0.005, 0.105, 0.205, 0.305]

    result = match_timestamps_one_to_one(
        reference,
        stream,
        tolerance_seconds=0.01,
    )

    assert result["matched_sample_count"] == 4
    assert result["median_offset_seconds"] == pytest.approx(0.005)


def test_applies_configured_stream_offset():
    reference = [0.0, 0.1, 0.2]
    stream = [0.5, 0.6, 0.7]

    result = match_timestamps_one_to_one(
        reference,
        stream,
        tolerance_seconds=0.001,
        stream_offset_seconds=-0.5,
    )

    assert result["matched_sample_count"] == 3
    assert result["median_offset_seconds"] == pytest.approx(0.0)


def test_stream_sample_cannot_be_reused():
    reference = [1.0, 1.01]
    stream = [1.005]

    result = match_timestamps_one_to_one(
        reference,
        stream,
        tolerance_seconds=0.02,
    )

    assert result["matched_sample_count"] == 1
    assert result["unmatched_reference_count"] == 1


def test_reports_unmatched_robot_samples():
    reference = [0.0, 0.1, 0.2, 0.3]
    stream = [0.0, 0.1, 0.3]

    result = match_timestamps_one_to_one(
        reference,
        stream,
        tolerance_seconds=0.005,
    )

    assert result["matched_sample_count"] == 3
    assert result["unmatched_reference_indices"] == [2]


def test_extra_video_frames_are_not_reused():
    reference = [0.0, 0.1, 0.2]
    stream = [
        0.0,
        0.033,
        0.066,
        0.1,
        0.133,
        0.166,
        0.2,
    ]

    result = match_timestamps_one_to_one(
        reference,
        stream,
        tolerance_seconds=0.01,
    )

    assert result["matched_sample_count"] == 3
    assert result["unmatched_stream_count"] == 4


def test_estimates_clock_drift():
    reference = np.linspace(0.0, 100.0, 101)
    drift_rate = 50e-6
    stream = reference * (1.0 + drift_rate)

    result = match_timestamps_one_to_one(
        reference,
        stream,
        tolerance_seconds=0.01,
    )

    assert result["matched_sample_count"] == 101
    assert result["drift_ppm"] == pytest.approx(
        50.0,
        abs=1.0,
    )


def test_empty_timestamp_arrays():
    result = match_timestamps_one_to_one([], [])

    assert result["matched_sample_count"] == 0
    assert result["match_rate"] == 0.0
    assert result["median_offset_seconds"] is None


def test_rejects_non_increasing_reference_timestamps():
    with pytest.raises(ValueError):
        match_timestamps_one_to_one(
            [0.0, 0.2, 0.1],
            [0.0, 0.1, 0.2],
        )


def test_rejects_non_finite_stream_timestamps():
    with pytest.raises(ValueError):
        match_timestamps_one_to_one(
            [0.0, 0.1],
            [0.0, float("nan")],
        )


def test_rejects_negative_tolerance():
    with pytest.raises(ValueError):
        match_timestamps_one_to_one(
            [0.0],
            [0.0],
            tolerance_seconds=-0.01,
        )


def test_rejects_non_one_dimensional_input():
    with pytest.raises(ValueError):
        match_timestamps_one_to_one(
            [[0.0, 0.1]],
            [0.0, 0.1],
        )
