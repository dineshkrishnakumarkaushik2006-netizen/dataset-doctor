
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dataset_doctor.validators.timestamps import validate_timestamps
from dataset_doctor.validators.frames import validate_frame_indices
from dataset_doctor.validators.values import validate_numeric_values
from dataset_doctor.validators.sensors import validate_sensor_signal
from dataset_doctor.validators.discontinuities import validate_discontinuities


def _call_validator(function, values, **kwargs):
    """Call a validator using only keyword arguments it supports."""
    signature = inspect.signature(function)

    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )

    if not accepts_kwargs:
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in signature.parameters
        }

    return function(values, **kwargs)


def _has_findings(result: Any) -> bool:
    """Interpret common validator result formats."""
    if result is None:
        return False

    if isinstance(result, bool):
        return not result

    if isinstance(result, (list, tuple, set)):
        return len(result) > 0

    if isinstance(result, dict):
        finding_keys = {
            "issues",
            "errors",
            "warnings",
            "anomalies",
            "findings",
            "detections",
        }

        for key in finding_keys:
            if key in result and result[key]:
                return True

        for key in ("valid", "is_valid", "passed", "success"):
            if key in result and result[key] is False:
                return True

        return False

    return False


def _to_numeric_matrix(values) -> np.ndarray:
    """Convert robot vector data into a numeric 2D matrix."""
    rows = []

    for value in values:
        array = np.asarray(value, dtype=float).reshape(-1)
        rows.append(array)

    if not rows:
        return np.empty((0, 0), dtype=float)

    return np.vstack(rows)


def _run_episode_validators(episode: pd.DataFrame) -> dict:
    """Run existing deterministic validators on one episode."""
    episode = episode.sort_values("frame_index").reset_index(drop=True)

    frame_indices = episode["frame_index"].to_numpy()
    timestamps = episode["timestamp"].to_numpy()

    state = _to_numeric_matrix(episode["observation.state"])
    action = _to_numeric_matrix(episode["action"])

    validator_results = {}
    validator_errors = {}

    checks = [
        (
            "timestamps",
            validate_timestamps,
            timestamps,
            {"expected_fps": 10},
        ),
        (
            "frame_indices",
            validate_frame_indices,
            frame_indices,
            {},
        ),
        (
            "state_numeric_values",
            validate_numeric_values,
            state,
            {"feature_name": "observation.state"},
        ),
        (
            "action_numeric_values",
            validate_numeric_values,
            action,
            {"feature_name": "action"},
        ),
        (
            "state_frozen_sensor",
            validate_sensor_signal,
            state,
            {
                "feature_name": "observation.state",
                "frame_indices": frame_indices,
            },
        ),
        (
            "action_frozen_sensor",
            validate_sensor_signal,
            action,
            {
                "feature_name": "action",
                "frame_indices": frame_indices,
            },
        ),
        (
            "state_discontinuities",
            validate_discontinuities,
            state,
            {
                "feature_name": "observation.state",
                "frame_indices": frame_indices,
            },
        ),
        (
            "action_discontinuities",
            validate_discontinuities,
            action,
            {
                "feature_name": "action",
                "frame_indices": frame_indices,
            },
        ),
    ]

    for name, function, values, kwargs in checks:
        try:
            result = _call_validator(function, values, **kwargs)
            validator_results[name] = result
        except Exception as error:
            validator_errors[name] = str(error)

    detected_checks = [
        name
        for name, result in validator_results.items()
        if _has_findings(result)
    ]

    return {
        "detected": len(detected_checks) > 0,
        "detected_checks": detected_checks,
        "validator_results": validator_results,
        "validator_errors": validator_errors,
    }


def calculate_metrics(
    actual_positive: set[int],
    predicted_positive: set[int],
) -> dict:
    """Calculate binary classification metrics."""
    true_positives = actual_positive & predicted_positive
    false_positives = predicted_positive - actual_positive
    false_negatives = actual_positive - predicted_positive
    true_negatives = set()  # Filled by the caller's population size.

    precision = (
        len(true_positives) / len(predicted_positive)
        if predicted_positive
        else 0.0
    )

    recall = (
        len(true_positives) / len(actual_positive)
        if actual_positive
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "true_positives": sorted(true_positives),
        "false_positives": sorted(false_positives),
        "false_negatives": sorted(false_negatives),
        "true_positive_count": len(true_positives),
        "false_positive_count": len(false_positives),
        "false_negative_count": len(false_negatives),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }


def run_fault_detection_benchmark(
    dataset_path: str | Path,
    ground_truth_path: str | Path,
    output_path: str | Path,
) -> dict:
    """Benchmark episode-level anomaly detection against injected faults."""
    dataset_path = Path(dataset_path)
    ground_truth_path = Path(ground_truth_path)
    output_path = Path(output_path)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    if not ground_truth_path.exists():
        raise FileNotFoundError(
            f"Ground-truth file not found: {ground_truth_path}"
        )

    with ground_truth_path.open("r", encoding="utf-8") as file:
        ground_truth_data = json.load(file)

    ground_truth = ground_truth_data["ground_truth"]

    actual_faults = {
        int(item["episode_index"]): item["fault_type"]
        for item in ground_truth
    }

    parquet_files = sorted(dataset_path.glob("data/**/*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found under {dataset_path / 'data'}"
        )

    frames = [pd.read_parquet(path) for path in parquet_files]
    dataframe = pd.concat(frames, ignore_index=True)

    required_columns = {
        "episode_index",
        "frame_index",
        "timestamp",
        "observation.state",
        "action",
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    episode_results = {}
    predicted_faults = set()

    for episode_index, episode in dataframe.groupby("episode_index"):
        episode_index = int(episode_index)

        result = _run_episode_validators(episode)

        if result["detected"]:
            predicted_faults.add(episode_index)

        episode_results[str(episode_index)] = {
            "ground_truth_fault": actual_faults.get(episode_index),
            "detected": result["detected"],
            "detected_checks": result["detected_checks"],
            "validator_errors": result["validator_errors"],
        }

    actual_positive = set(actual_faults)
    all_episodes = set(episode_results)
    all_episode_indices = {int(value) for value in all_episodes}

    metrics = calculate_metrics(actual_positive, predicted_faults)

    metrics["true_negative_count"] = len(
        all_episode_indices - actual_positive - predicted_faults
    )
    metrics["total_episodes"] = len(all_episode_indices)
    metrics["injected_fault_episodes"] = len(actual_positive)
    metrics["predicted_anomalous_episodes"] = len(predicted_faults)

    per_fault = {}

    for fault_type in sorted(set(actual_faults.values())):
        fault_episodes = {
            episode_index
            for episode_index, kind in actual_faults.items()
            if kind == fault_type
        }

        detected = fault_episodes & predicted_faults

        per_fault[fault_type] = {
            "injected_count": len(fault_episodes),
            "detected_count": len(detected),
            "missed_count": len(fault_episodes - detected),
            "detection_rate": (
                len(detected) / len(fault_episodes)
                if fault_episodes
                else 0.0
            ),
            "detected_episodes": sorted(detected),
        }

    report = {
        "benchmark": "Dataset Doctor Fault Detection Benchmark",
        "dataset": str(dataset_path),
        "ground_truth": str(ground_truth_path),
        "metrics": metrics,
        "per_fault_results": per_fault,
        "episode_results": episode_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=str)

    return report
