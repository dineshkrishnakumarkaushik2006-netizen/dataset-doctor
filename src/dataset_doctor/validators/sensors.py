
import numpy as np


def validate_sensor_signal(
    values,
    feature_name,
    frame_indices=None,
    min_run_length=10,
    atol=1e-9,
):
    """
    Detect long consecutive runs of unchanged sensor values.

    Parameters
    ----------
    values:
        One-dimensional or two-dimensional numerical signal.
        Shape examples:
            (frames,)
            (frames, dimensions)

    feature_name:
        Name of the feature being inspected.

    frame_indices:
        Optional frame indices corresponding to the rows.

    min_run_length:
        Minimum number of consecutive samples with the same
        value required to report a potential frozen signal.

    atol:
        Absolute tolerance used to compare consecutive values.

    Returns
    -------
    list:
        Detected potential frozen-signal issues.
    """

    array = np.asarray(values, dtype=float)

    issues = []

    if array.size == 0:
        return [{
            "type": "empty_sensor_signal",
            "severity": "error",
            "feature": feature_name,
            "message": "Sensor signal contains no values",
        }]

    if array.ndim == 1:
        array = array.reshape(-1, 1)

    if array.ndim != 2:
        return [{
            "type": "invalid_sensor_shape",
            "severity": "error",
            "feature": feature_name,
            "message": "Sensor signal must be one or two dimensional",
        }]

    if min_run_length < 2:
        raise ValueError("min_run_length must be at least 2")

    if atol < 0:
        raise ValueError("atol cannot be negative")

    frame_indices = (
        np.arange(len(array))
        if frame_indices is None
        else np.asarray(frame_indices)
    )

    if len(frame_indices) != len(array):
        raise ValueError(
            "frame_indices length must match signal length"
        )

    for dimension in range(array.shape[1]):

        signal = array[:, dimension]

        start = 0
        longest_run = 0
        longest_start = None
        longest_end = None

        for i in range(1, len(signal) + 1):

            same_value = (
                i < len(signal)
                and np.isfinite(signal[i])
                and np.isfinite(signal[i - 1])
                and np.isclose(
                    signal[i],
                    signal[i - 1],
                    rtol=0.0,
                    atol=atol,
                )
            )

            if same_value:
                continue

            run_length = i - start

            if run_length > longest_run:
                longest_run = run_length
                longest_start = start
                longest_end = i - 1

            start = i

        if longest_run >= min_run_length:

            issues.append({
                "type": "potential_frozen_sensor",
                "severity": "warning",
                "feature": feature_name,
                "dimension": dimension,
                "run_length": int(longest_run),
                "start_frame": int(
                    frame_indices[longest_start]
                ),
                "end_frame": int(
                    frame_indices[longest_end]
                ),
                "frozen_value": float(
                    signal[longest_start]
                ),
                "message": (
                    f"{feature_name} dimension {dimension} "
                    f"contains a constant sequence of "
                    f"{longest_run} samples"
                ),
            })

    return issues
