
import numpy as np
import pytest

from dataset_doctor.validators.video import analyze_frame_sequence


def make_frame(value, size=32):
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_empty_video_sequence():
    result = analyze_frame_sequence([], [])

    assert result["frame_count"] == 0
    assert result["duplicate_frame_count"] == 0
    assert result["frozen_segment_count"] == 0


def test_detects_exact_duplicate_frames():
    frames = [
        make_frame(10),
        make_frame(10),
        make_frame(50),
        make_frame(90),
    ]

    timestamps = [0.0, 0.1, 0.2, 0.3]

    result = analyze_frame_sequence(
        frames,
        timestamps,
        expected_fps=10,
    )

    assert result["duplicate_frame_count"] == 1
    assert result["duplicate_frame_indices"] == [1]


def test_detects_frozen_video_segment():
    frames = [make_frame(value) for value in [10, 20, 30]]
    frames.extend([make_frame(30) for _ in range(12)])

    timestamps = [i / 10 for i in range(len(frames))]

    result = analyze_frame_sequence(
        frames,
        timestamps,
        expected_fps=10,
        frozen_run_length=5,
    )

    assert result["frozen_segment_count"] >= 1


def test_detects_potential_dropped_frame():
    frames = [make_frame(value) for value in [10, 20, 30, 40]]

    timestamps = [0.0, 0.1, 0.2, 0.5]

    result = analyze_frame_sequence(
        frames,
        timestamps,
        expected_fps=10,
    )

    issue_types = {
        issue["type"] for issue in result["timestamp_issues"]
    }

    assert "potential_dropped_frame" in issue_types


def test_detects_duplicate_timestamp():
    frames = [make_frame(value) for value in [10, 20, 30]]
    timestamps = [0.0, 0.1, 0.1]

    result = analyze_frame_sequence(
        frames,
        timestamps,
        expected_fps=10,
    )

    issue_types = {
        issue["type"] for issue in result["timestamp_issues"]
    }

    assert "duplicate_timestamp" in issue_types


def test_detects_backwards_timestamp():
    frames = [make_frame(value) for value in [10, 20, 30]]
    timestamps = [0.0, 0.2, 0.1]

    result = analyze_frame_sequence(
        frames,
        timestamps,
        expected_fps=10,
    )

    issue_types = {
        issue["type"] for issue in result["timestamp_issues"]
    }

    assert "backwards_timestamp" in issue_types


def test_detects_invalid_timestamp():
    frames = [make_frame(value) for value in [10, 20, 30]]
    timestamps = [0.0, float("nan"), 0.2]

    result = analyze_frame_sequence(
        frames,
        timestamps,
        expected_fps=10,
    )

    issue_types = {
        issue["type"] for issue in result["timestamp_issues"]
    }

    assert "invalid_timestamp" in issue_types


def test_rejects_mismatched_frame_and_timestamp_counts():
    with pytest.raises(ValueError):
        analyze_frame_sequence(
            [make_frame(10)],
            [],
        )
