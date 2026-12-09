
from copy import deepcopy

import numpy as np
import pandas as pd


FAULT_PLAN = [
    {
        "episode_index": 0,
        "fault_type": "timestamp_jump",
        "description": "Introduces a sudden timestamp jump.",
    },
    {
        "episode_index": 1,
        "fault_type": "dropped_frame",
        "description": "Removes one frame from an episode.",
    },
    {
        "episode_index": 2,
        "fault_type": "frozen_sensor",
        "description": "Freezes robot state values for the second half.",
    },
    {
        "episode_index": 3,
        "fault_type": "action_spike",
        "description": "Introduces an extreme robot action.",
    },
    {
        "episode_index": 4,
        "fault_type": "nan_corruption",
        "description": "Inserts NaN into a robot state measurement.",
    },
    {
        "episode_index": 5,
        "fault_type": "duplicate_frame",
        "description": "Duplicates a frame index.",
    },
]


SUPPORTED_FAULTS = {
    "timestamp_jump",
    "dropped_frame",
    "frozen_sensor",
    "action_spike",
    "nan_corruption",
    "duplicate_frame",
}


def _get_episode_rows(dataframe, episode_index):
    """Return the row indices for an episode in frame order."""
    if "episode_index" not in dataframe.columns:
        raise ValueError("episode_index column is missing")

    rows = dataframe.index[
        dataframe["episode_index"] == episode_index
    ].tolist()

    if len(rows) < 3:
        raise ValueError(
            f"Episode {episode_index} must contain at least 3 rows"
        )

    if "frame_index" in dataframe.columns:
        rows.sort(
            key=lambda index: dataframe.at[index, "frame_index"]
        )

    return rows



def _get_vector(dataframe, row_index, column):
    """Read a vector while preserving its original NumPy dtype."""
    if column not in dataframe.columns:
        raise ValueError(f"Required column is missing: {column}")

    value = dataframe.at[row_index, column]

    vector = np.asarray(value).copy()

    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(
            f"{column} must contain a non-empty one-dimensional vector"
        )

    if not np.issubdtype(vector.dtype, np.number):
        raise ValueError(f"{column} must contain numeric values")

    return vector


def _set_vector(dataframe, row_index, column, vector):
    """Preserve the original vector dtype when replacing a cell."""
    original = np.asarray(dataframe.at[row_index, column])

    updated = np.asarray(
        vector,
        dtype=original.dtype,
    )

    dataframe.at[row_index, column] = updated



def inject_fault(dataframe, episode_index, fault_type):
    """
    Inject one controlled fault into a copied DataFrame.

    Returns:
        corrupted_dataframe, ground_truth_record
    """
    if fault_type not in SUPPORTED_FAULTS:
        raise ValueError(
            f"Unsupported fault type: {fault_type}"
        )

    corrupted = dataframe.copy(deep=True)

    rows = _get_episode_rows(
        corrupted,
        episode_index,
    )

    middle_position = len(rows) // 2
    target_row = rows[middle_position]

    details = {}

    if fault_type == "timestamp_jump":
        if "timestamp" not in corrupted.columns:
            raise ValueError("timestamp column is missing")

        original = float(
            corrupted.at[target_row, "timestamp"]
        )

        corrupted.at[target_row, "timestamp"] = original + 0.75

        details = {
            "target_row": int(target_row),
            "original_timestamp": original,
            "injected_timestamp": original + 0.75,
            "jump_seconds": 0.75,
        }

    elif fault_type == "dropped_frame":
        if "frame_index" not in corrupted.columns:
            raise ValueError("frame_index column is missing")

        original_frame = int(
            corrupted.at[target_row, "frame_index"]
        )

        corrupted = corrupted.drop(index=target_row)

        details = {
            "removed_frame_index": original_frame,
            "removed_row": int(target_row),
        }

    elif fault_type == "frozen_sensor":
        column = "observation.state"

        initial_vector = _get_vector(
            corrupted,
            rows[middle_position],
            column,
        )

        affected_rows = rows[middle_position:]

        for row_index in affected_rows:
            _set_vector(
                corrupted,
                row_index,
                column,
                initial_vector.copy(),
            )

        details = {
            "column": column,
            "first_affected_frame": int(
                corrupted.at[affected_rows[0], "frame_index"]
            ),
            "affected_row_count": len(affected_rows),
            "frozen_value": initial_vector.tolist(),
        }

    elif fault_type == "action_spike":
        column = "action"

        original = _get_vector(
            corrupted,
            target_row,
            column,
        )

        corrupted_vector = original.copy() + 100.0

        _set_vector(
            corrupted,
            target_row,
            column,
            corrupted_vector,
        )

        details = {
            "column": column,
            "target_frame": int(
                corrupted.at[target_row, "frame_index"]
            ),
            "original_value": original.tolist(),
            "injected_value": corrupted_vector.tolist(),
            "spike_magnitude": 100.0,
        }

    elif fault_type == "nan_corruption":
        column = "observation.state"

        corrupted_vector = _get_vector(
            corrupted,
            target_row,
            column,
        )

        original_value = float(corrupted_vector[0])
        corrupted_vector[0] = np.nan

        _set_vector(
            corrupted,
            target_row,
            column,
            corrupted_vector,
        )

        details = {
            "column": column,
            "target_frame": int(
                corrupted.at[target_row, "frame_index"]
            ),
            "corrupted_component": 0,
            "original_value": original_value,
            "injected_value": "NaN",
        }

    elif fault_type == "duplicate_frame":
        if "frame_index" not in corrupted.columns:
            raise ValueError("frame_index column is missing")

        previous_row = rows[middle_position - 1]

        original_frame = int(
            corrupted.at[target_row, "frame_index"]
        )

        duplicate_frame = int(
            corrupted.at[previous_row, "frame_index"]
        )

        corrupted.at[target_row, "frame_index"] = duplicate_frame

        details = {
            "target_row": int(target_row),
            "original_frame_index": original_frame,
            "injected_frame_index": duplicate_frame,
        }

    ground_truth = {
        "episode_index": int(episode_index),
        "fault_type": fault_type,
        "details": details,
    }

    return corrupted, ground_truth


def inject_fault_plan(dataframe, fault_plan=None):
    """
    Apply a list of controlled faults to a dataset DataFrame.

    Each fault is applied to its specified episode.
    """
    if fault_plan is None:
        fault_plan = FAULT_PLAN

    corrupted = dataframe.copy(deep=True)
    ground_truth = []

    for fault in fault_plan:
        corrupted, record = inject_fault(
            corrupted,
            episode_index=int(fault["episode_index"]),
            fault_type=fault["fault_type"],
        )

        record["description"] = fault.get(
            "description",
            "",
        )

        ground_truth.append(record)

    return corrupted, ground_truth
