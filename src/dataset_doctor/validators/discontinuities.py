
import numpy as np


def validate_discontinuities(
    values,
    feature_name,
    frame_indices=None,
    z_threshold=8.0,
):
    """
    Detect unusually large consecutive changes in a
    robot state or action signal using robust statistics.

    Each row represents one frame.
    Each column represents one signal dimension.
    """

    array = np.asarray(values, dtype=float)

    if array.size == 0:
        return []

    if array.ndim == 1:
        array = array.reshape(-1, 1)

    if array.ndim != 2:
        raise ValueError("values must be a 1D or 2D array")

    if z_threshold <= 0:
        raise ValueError("z_threshold must be positive")

    if frame_indices is None:
        frames = np.arange(len(array))
    else:
        frames = np.asarray(frame_indices)

        if len(frames) != len(array):
            raise ValueError(
                "frame_indices length must match values"
            )

        if not np.issubdtype(frames.dtype, np.number):
            raise ValueError("frame_indices must be numeric")

        if not np.all(np.isfinite(frames)):
            raise ValueError("frame_indices must be finite")

        if np.any(np.diff(frames) <= 0):
            raise ValueError(
                "frame_indices must be strictly increasing"
            )

    if len(array) < 3:
        return []

    # Only compare consecutive rows with finite values.
    valid_pairs = (
        np.all(np.isfinite(array[:-1]), axis=1)
        & np.all(np.isfinite(array[1:]), axis=1)
    )

    frame_deltas = np.diff(frames)

    # Calculate displacement per frame.
    movements = np.linalg.norm(
        np.diff(array, axis=0),
        axis=1,
    ) / frame_deltas

    valid_movements = movements[valid_pairs]

    if len(valid_movements) < 3:
        return []

    median = float(np.median(valid_movements))

    mad = float(
        np.median(np.abs(valid_movements - median))
    )

    # MAD is a robust estimate of variation.
    robust_sigma = 1.4826 * mad

    # Prevent a zero threshold when most movements are identical.
    epsilon = np.finfo(float).eps * max(1.0, abs(median))

    threshold = median + max(
        z_threshold * robust_sigma,
        epsilon,
    )

    issues = []

    for i, movement in enumerate(movements):

        if not valid_pairs[i]:
            continue

        if movement > threshold:
            issues.append({
                "type": "sudden_discontinuity",
                "severity": "warning",
                "feature": feature_name,
                "start_frame": int(frames[i]),
                "end_frame": int(frames[i + 1]),
                "movement_per_frame": float(movement),
                "median_movement": median,
                "threshold": float(threshold),
                "message": (
                    f"Unusually large movement detected "
                    f"in {feature_name}"
                ),
            })

    return issues
