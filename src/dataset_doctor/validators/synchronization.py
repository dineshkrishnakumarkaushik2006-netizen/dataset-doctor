
import numpy as np


def validate_stream_alignment(
    reference_timestamps,
    stream_timestamps,
    stream_name="video",
    tolerance_seconds=0.02,
):
    """
    Compare two timestamp streams using nearest-neighbour
    timestamp matching.

    reference_timestamps:
        Primary stream, for example robot-state timestamps.

    stream_timestamps:
        Secondary stream, for example camera-frame timestamps.

    tolerance_seconds:
        Maximum acceptable absolute timestamp difference.

    Returns a list of synchronization issues.
    """

    reference = np.asarray(
        reference_timestamps,
        dtype=float,
    )

    stream = np.asarray(
        stream_timestamps,
        dtype=float,
    )

    if reference.ndim != 1 or stream.ndim != 1:
        raise ValueError("Timestamp streams must be 1D")

    if len(reference) == 0 or len(stream) == 0:
        raise ValueError("Timestamp streams cannot be empty")

    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference timestamps must be finite")

    if not np.all(np.isfinite(stream)):
        raise ValueError("Stream timestamps must be finite")

    if np.any(np.diff(reference) <= 0):
        raise ValueError(
            "Reference timestamps must be strictly increasing"
        )

    if np.any(np.diff(stream) <= 0):
        raise ValueError(
            "Stream timestamps must be strictly increasing"
        )

    if tolerance_seconds < 0:
        raise ValueError("Tolerance cannot be negative")

    # Find the nearest secondary timestamp for every
    # reference timestamp.
    positions = np.searchsorted(stream, reference)

    left = np.clip(positions - 1, 0, len(stream) - 1)
    right = np.clip(positions, 0, len(stream) - 1)

    left_error = np.abs(reference - stream[left])
    right_error = np.abs(reference - stream[right])

    use_right = right_error < left_error

    matched_indices = np.where(
        use_right,
        right,
        left,
    )

    matched_timestamps = stream[matched_indices]

    # Positive offset means the secondary stream is later.
    offsets = matched_timestamps - reference

    issues = []

    absolute_errors = np.abs(offsets)

    for i, error in enumerate(absolute_errors):

        if error > tolerance_seconds:
            issues.append({
                "type": "timestamp_misalignment",
                "severity": "warning",
                "stream": stream_name,
                "reference_index": int(i),
                "reference_timestamp": float(reference[i]),
                "matched_timestamp": float(
                    matched_timestamps[i]
                ),
                "absolute_error_seconds": float(error),
                "tolerance_seconds": float(
                    tolerance_seconds
                ),
            })

    # Estimate global clock offset.
    median_offset = float(np.median(offsets))

    # Estimate timing drift using linear regression.
    if len(reference) >= 3:

        slope, intercept = np.polyfit(
            reference,
            offsets,
            1,
        )

        drift_seconds_per_second = float(slope)

        predicted_offsets = (
            slope * reference + intercept
        )

        residuals = offsets - predicted_offsets

        drift_ppm = drift_seconds_per_second * 1_000_000

    else:
        drift_seconds_per_second = 0.0
        drift_ppm = 0.0
        residuals = offsets - median_offset

    issues.append({
        "type": "synchronization_summary",
        "severity": "info",
        "stream": stream_name,
        "reference_samples": int(len(reference)),
        "stream_samples": int(len(stream)),
        "matched_samples": int(len(reference)),
        "median_offset_seconds": median_offset,
        "max_absolute_error_seconds": float(
            np.max(absolute_errors)
        ),
        "mean_absolute_error_seconds": float(
            np.mean(absolute_errors)
        ),
        "drift_seconds_per_second": (
            drift_seconds_per_second
        ),
        "drift_ppm": float(drift_ppm),
        "alignment_tolerance_seconds": float(
            tolerance_seconds
        ),
        "misaligned_samples": int(
            np.sum(absolute_errors > tolerance_seconds)
        ),
        "mean_drift_residual_seconds": float(
            np.mean(np.abs(residuals))
        ),
    })

    return issues
