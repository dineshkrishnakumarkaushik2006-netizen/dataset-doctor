
import numpy as np


def validate_timestamps(
    timestamps,
    expected_fps=None,
    tolerance=0.001,
):
    timestamps = np.asarray(timestamps, dtype=float)

    issues = []

    if timestamps.size == 0:
        return [{
            "type": "empty_timestamps",
            "severity": "error",
            "message": "No timestamps available",
        }]

    if not np.all(np.isfinite(timestamps)):
        invalid_count = int(
            np.sum(~np.isfinite(timestamps))
        )

        issues.append({
            "type": "invalid_timestamps",
            "severity": "error",
            "count": invalid_count,
            "message": "Timestamps contain NaN or infinity",
        })

        timestamps = timestamps[np.isfinite(timestamps)]

    if timestamps.size < 2:
        return issues

    differences = np.diff(timestamps)

    duplicate_count = int(np.sum(differences == 0))
    backwards_count = int(np.sum(differences < 0))

    if duplicate_count:
        issues.append({
            "type": "duplicate_timestamps",
            "severity": "warning",
            "count": duplicate_count,
            "message": "Duplicate timestamps detected",
        })

    if backwards_count:
        issues.append({
            "type": "non_monotonic_timestamps",
            "severity": "error",
            "count": backwards_count,
            "message": "Timestamps move backwards",
        })

    if expected_fps is not None and expected_fps > 0:
        expected_interval = 1.0 / expected_fps

        valid_differences = differences[differences > 0]

        irregular = np.abs(
            valid_differences - expected_interval
        ) > tolerance

        irregular_count = int(np.sum(irregular))

        if irregular_count:
            issues.append({
                "type": "irregular_intervals",
                "severity": "warning",
                "count": irregular_count,
                "expected_interval": expected_interval,
                "message": "Unexpected timestamp intervals detected",
            })

    return issues
