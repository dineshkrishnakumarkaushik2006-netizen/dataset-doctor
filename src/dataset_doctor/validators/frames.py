
import numpy as np


def validate_frame_indices(frame_indices):
    frame_indices = np.asarray(frame_indices)

    issues = []

    if frame_indices.size == 0:
        return [{
            "type": "empty_frame_indices",
            "severity": "error",
            "message": "No frame indices available",
        }]

    if not np.issubdtype(frame_indices.dtype, np.integer):
        if not np.all(np.isfinite(frame_indices)):
            return [{
                "type": "invalid_frame_indices",
                "severity": "error",
                "message": "Frame indices contain invalid values",
            }]

        if not np.all(frame_indices == np.floor(frame_indices)):
            return [{
                "type": "invalid_frame_indices",
                "severity": "error",
                "message": "Frame indices must be integers",
            }]

        frame_indices = frame_indices.astype(int)

    if np.any(frame_indices < 0):
        issues.append({
            "type": "negative_frame_indices",
            "severity": "error",
            "count": int(np.sum(frame_indices < 0)),
            "message": "Negative frame indices detected",
        })

    unique_indices, counts = np.unique(
        frame_indices,
        return_counts=True,
    )

    duplicate_count = int(np.sum(counts > 1))

    if duplicate_count:
        issues.append({
            "type": "duplicate_frame_indices",
            "severity": "error",
            "count": duplicate_count,
            "message": "Duplicate frame indices detected",
        })

    expected = np.arange(
        unique_indices.min(),
        unique_indices.max() + 1,
    )

    missing = np.setdiff1d(expected, unique_indices)

    if missing.size:
        issues.append({
            "type": "missing_frame_indices",
            "severity": "warning",
            "count": int(missing.size),
            "missing_indices": missing.tolist()[:20],
            "message": "Missing frame indices detected",
        })

    return issues
