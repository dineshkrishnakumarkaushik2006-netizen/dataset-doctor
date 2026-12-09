
from __future__ import annotations

from typing import Any


def calculate_metrics(
    actual_positive: set[int],
    predicted_positive: set[int],
) -> dict[str, Any]:
    """Calculate episode-level binary classification metrics."""

    true_positives = actual_positive & predicted_positive
    false_positives = predicted_positive - actual_positive
    false_negatives = actual_positive - predicted_positive
    true_negatives = set()  # Count is calculated using the total separately.

    tp = len(true_positives)
    fp = len(false_positives)
    fn = len(false_negatives)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_episode_ids": sorted(false_positives),
        "false_negative_episode_ids": sorted(false_negatives),
    }


def select_best_candidate(
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Select the candidate with the highest F1.
    Break ties using higher precision, then higher recall.
    """
    if not candidates:
        raise ValueError("No calibration candidates were supplied.")

    return max(
        candidates,
        key=lambda item: (
            item["metrics"]["f1_score"],
            item["metrics"]["precision"],
            item["metrics"]["recall"],
        ),
    )


def build_threshold_grid(
    z_thresholds: list[float] | None = None,
    min_run_lengths: list[int] | None = None,
) -> list[dict[str, float | int]]:
    """Create all combinations of the requested parameters."""

    if z_thresholds is None:
        z_thresholds = [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]

    if min_run_lengths is None:
        min_run_lengths = [5, 8, 10, 12, 15, 20]

    if not z_thresholds or not min_run_lengths:
        raise ValueError("Threshold candidate lists cannot be empty.")

    if any(value <= 0 for value in z_thresholds):
        raise ValueError("Every z_threshold must be positive.")

    if any(value < 2 for value in min_run_lengths):
        raise ValueError("Every min_run_length must be at least 2.")

    return [
        {
            "z_threshold": float(z_threshold),
            "min_run_length": int(min_run_length),
        }
        for z_threshold in z_thresholds
        for min_run_length in min_run_lengths
    ]
