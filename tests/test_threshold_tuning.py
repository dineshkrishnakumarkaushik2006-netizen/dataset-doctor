
import pytest

from dataset_doctor.fault_injection.threshold_tuning import (
    build_threshold_grid,
    calculate_metrics,
    select_best_candidate,
)


def test_metrics_perfect_detection():
    result = calculate_metrics(
        actual_positive={1, 2, 3},
        predicted_positive={1, 2, 3},
    )

    assert result["true_positives"] == 3
    assert result["false_positives"] == 0
    assert result["false_negatives"] == 0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0


def test_metrics_with_false_positives():
    result = calculate_metrics(
        actual_positive={1, 2},
        predicted_positive={1, 2, 3, 4},
    )

    assert result["true_positives"] == 2
    assert result["false_positives"] == 2
    assert result["false_negatives"] == 0
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0


def test_metrics_with_missed_faults():
    result = calculate_metrics(
        actual_positive={1, 2, 3},
        predicted_positive={1},
    )

    assert result["true_positives"] == 1
    assert result["false_negatives"] == 2
    assert result["recall"] == pytest.approx(1 / 3)


def test_grid_contains_36_combinations():
    grid = build_threshold_grid()

    assert len(grid) == 36
    assert {
        "z_threshold": 8.0,
        "min_run_length": 10,
    } in grid


def test_grid_rejects_invalid_values():
    with pytest.raises(ValueError):
        build_threshold_grid(z_thresholds=[0])


def test_best_candidate_selection():
    candidates = [
        {
            "parameters": {"z_threshold": 4.0, "min_run_length": 5},
            "metrics": {
                "f1_score": 0.5,
                "precision": 0.4,
                "recall": 1.0,
            },
        },
        {
            "parameters": {"z_threshold": 8.0, "min_run_length": 10},
            "metrics": {
                "f1_score": 0.8,
                "precision": 0.8,
                "recall": 0.8,
            },
        },
    ]

    best = select_best_candidate(candidates)

    assert best["parameters"]["z_threshold"] == 8.0
