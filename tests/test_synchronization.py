
import numpy as np
import pytest

from dataset_doctor.validators.synchronization import (
    validate_stream_alignment,
)


def test_detects_constant_clock_offset():

    reference = np.arange(0, 2, 0.1)
    camera = reference + 0.01

    issues = validate_stream_alignment(
        reference,
        camera,
        stream_name="camera",
        tolerance_seconds=0.02,
    )

    summary = issues[-1]

    assert summary["type"] == "synchronization_summary"
    assert summary["median_offset_seconds"] == pytest.approx(
        0.01
    )
    assert summary["misaligned_samples"] == 0


def test_detects_timestamp_misalignment():

    reference = np.arange(0, 2, 0.1)
    camera = reference + 0.1

    issues = validate_stream_alignment(
        reference,
        camera,
        stream_name="camera",
        tolerance_seconds=0.02,
    )

    misalignment_issues = [
        issue for issue in issues
        if issue["type"] == "timestamp_misalignment"
    ]

    assert len(misalignment_issues) > 0


def test_estimates_clock_drift():

    reference = np.arange(0, 10, 0.1)

    camera = (
        reference
        + 0.005
        + reference * 0.00005
    )

    issues = validate_stream_alignment(
        reference,
        camera,
        stream_name="camera",
        tolerance_seconds=0.02,
    )

    summary = issues[-1]

    assert summary["drift_ppm"] == pytest.approx(
        50,
        abs=0.1,
    )


def test_rejects_empty_stream():

    with pytest.raises(ValueError):
        validate_stream_alignment(
            [],
            [0.0, 0.1],
        )


def test_rejects_non_finite_timestamps():

    with pytest.raises(ValueError):
        validate_stream_alignment(
            [0.0, np.nan, 0.2],
            [0.0, 0.1, 0.2],
        )


def test_rejects_non_increasing_timestamps():

    with pytest.raises(ValueError):
        validate_stream_alignment(
            [0.0, 0.2, 0.1],
            [0.0, 0.1, 0.2],
        )


def test_rejects_negative_tolerance():

    with pytest.raises(ValueError):
        validate_stream_alignment(
            [0.0, 0.1, 0.2],
            [0.0, 0.1, 0.2],
            tolerance_seconds=-0.01,
        )


def test_healthy_synchronized_stream():

    reference = np.arange(0, 2, 0.1)
    camera = reference.copy()

    issues = validate_stream_alignment(
        reference,
        camera,
        tolerance_seconds=0.02,
    )

    summary = issues[-1]

    assert summary["misaligned_samples"] == 0
    assert summary["max_absolute_error_seconds"] == 0
