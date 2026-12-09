
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dataset_doctor.fault_injection.benchmark import (
    _has_findings,
    _run_episode_validators,
)
from dataset_doctor.fault_injection.calibration import (
    contains_validator_error,
)
from dataset_doctor.fault_injection.threshold_tuning import (
    build_threshold_grid,
    calculate_metrics,
    select_best_candidate,
)
from dataset_doctor.validators.discontinuities import (
    validate_discontinuities,
)
from dataset_doctor.validators.sensors import (
    validate_sensor_signal,
)


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "experiments" / "fault_detection" / "injected_dataset"
)

GROUND_TRUTH_PATH = (
    ROOT / "experiments" / "fault_detection" / "ground_truth.json"
)

OUTPUT_PATH = ROOT / "reports" / "day17_threshold_calibration.json"

DYNAMIC_VALIDATORS = {
    "state_discontinuities",
    "action_discontinuities",
    "state_frozen_sensor",
    "action_frozen_sensor",
}


def load_ground_truth(path: Path) -> dict[int, str]:
    """Read injected episode IDs from the ground-truth JSON."""

    raw = json.loads(path.read_text())
    result: dict[int, str] = {}

    def visit(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
            return

        if not isinstance(value, dict):
            return

        episode_id = value.get(
            "episode_index",
            value.get("episode_id"),
        )

        fault = (
            value.get("fault")
            or value.get("fault_type")
            or value.get("injected_fault")
            or value.get("ground_truth_fault")
        )

        if episode_id is not None and fault:
            result[int(episode_id)] = str(fault)

        for key, item in value.items():
            if str(key).isdigit():
                if isinstance(item, str):
                    result[int(key)] = item
                elif isinstance(item, dict):
                    nested_fault = (
                        item.get("fault")
                        or item.get("fault_type")
                        or item.get("injected_fault")
                    )
                    if nested_fault:
                        result[int(key)] = str(nested_fault)

            if isinstance(item, (dict, list)):
                visit(item)

    visit(raw)

    if not result:
        raise ValueError(
            "Could not identify injected episodes in ground_truth.json."
        )

    return result


def load_dataset() -> pd.DataFrame:
    parquet_files = sorted(
        (DATASET_PATH / "data").rglob("*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found under {DATASET_PATH / 'data'}"
        )

    frames = [pd.read_parquet(path) for path in parquet_files]
    return pd.concat(frames, ignore_index=True)


def numeric_matrix(series: pd.Series) -> np.ndarray:
    """Convert fixed-size vector columns into a numeric matrix."""

    rows = [
        np.asarray(value, dtype=float).reshape(-1)
        for value in series
    ]

    if not rows:
        return np.empty((0, 0), dtype=float)

    try:
        matrix = np.asarray(rows, dtype=float)
    except ValueError as exc:
        raise ValueError(
            "Found inconsistent vector dimensions in a sensor column."
        ) from exc

    if matrix.ndim != 2:
        raise ValueError("Expected a two-dimensional sensor matrix.")

    return matrix


def has_valid_finding(result: Any) -> bool:
    """Ignore validator execution errors when counting findings."""

    if contains_validator_error(result):
        return False

    return _has_findings(result)


def run_fixed_validators(episode_df: pd.DataFrame) -> bool:
    """
    Run Day 15 validators with their original settings.

    Exclude the four validators whose thresholds are being tuned.
    """
    results = _run_episode_validators(episode_df)

    for name, result in results.items():
        if name in DYNAMIC_VALIDATORS:
            continue

        if has_valid_finding(result):
            return True

    return False



def run_tuned_validators(
    episode_df: pd.DataFrame,
    z_threshold: float,
    min_run_length: int,
) -> bool:
    """Run state/action validators without crashing on invalid indices."""

    frame_indices = episode_df["frame_index"].to_numpy()

    state_values = numeric_matrix(episode_df["observation.state"])
    action_values = numeric_matrix(episode_df["action"])

    results = []

    # Discontinuity detection requires strictly increasing frame indices.
    # Skip this particular check when indices are invalid.
    valid_indices = (
        len(frame_indices) < 2
        or (
            np.all(np.isfinite(frame_indices))
            and np.all(np.diff(frame_indices) > 0)
        )
    )

    if valid_indices:
        results.extend([
            validate_discontinuities(
                state_values,
                feature_name="observation.state",
                frame_indices=frame_indices,
                z_threshold=z_threshold,
            ),
            validate_discontinuities(
                action_values,
                feature_name="action",
                frame_indices=frame_indices,
                z_threshold=z_threshold,
            ),
        ])

    # Frozen-sensor detection does not require strictly increasing indices.
    results.extend([
        validate_sensor_signal(
            state_values,
            feature_name="observation.state",
            frame_indices=None,
            min_run_length=min_run_length,
        ),
        validate_sensor_signal(
            action_values,
            feature_name="action",
            frame_indices=None,
            min_run_length=min_run_length,
        ),
    ])

    return any(has_valid_finding(result) for result in results)

def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Injected dataset not found: {DATASET_PATH}"
        )

    ground_truth = load_ground_truth(GROUND_TRUTH_PATH)
    dataset = load_dataset()

    required_columns = {
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    }

    missing = required_columns - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    grouped = {
        int(episode_id): episode_df.sort_values(
            "frame_index"
        ).reset_index(drop=True)
        for episode_id, episode_df in dataset.groupby(
            "episode_index",
            sort=True,
        )
    }

    actual_positive = set(ground_truth)

    missing_injected = actual_positive - set(grouped)

    if missing_injected:
        raise ValueError(
            "Injected episodes are missing from the dataset: "
            f"{sorted(missing_injected)}"
        )

    # Compute the fixed-validator result only once per episode.
    fixed_flags = {
        episode_id: run_fixed_validators(episode_df)
        for episode_id, episode_df in grouped.items()
    }

    candidates = []

    for parameters in build_threshold_grid():
        predicted_positive = set()

        for episode_id, episode_df in grouped.items():
            fixed_flag = fixed_flags[episode_id]

            tuned_flag = run_tuned_validators(
                episode_df,
                z_threshold=parameters["z_threshold"],
                min_run_length=parameters["min_run_length"],
            )

            if fixed_flag or tuned_flag:
                predicted_positive.add(episode_id)

        metrics = calculate_metrics(
            actual_positive=actual_positive,
            predicted_positive=predicted_positive,
        )

        candidates.append({
            "parameters": parameters,
            "metrics": metrics,
        })

    best = select_best_candidate(candidates)

    # Baseline Day 15 thresholds: z_threshold=8, min_run_length=10.
    baseline = next(
        candidate
        for candidate in candidates
        if candidate["parameters"]["z_threshold"] == 8.0
        and candidate["parameters"]["min_run_length"] == 10
    )

    report = {
        "day": 17,
        "project": "Dataset Doctor",
        "purpose": "Evidence-based threshold calibration",
        "dataset": {
            "total_episodes": len(grouped),
            "injected_episodes": len(actual_positive),
            "clean_episodes": len(grouped) - len(actual_positive),
        },
        "method": {
            "fixed_validators": (
                "Day 15 validators excluding state/action "
                "discontinuity and frozen-sensor validators"
            ),
            "tuned_parameters": {
                "z_threshold": [4, 6, 8, 10, 12, 16],
                "min_run_length": [5, 8, 10, 12, 15, 20],
            },
            "candidate_count": len(candidates),
            "selection_rule": (
                "Highest F1, then highest precision, then highest recall"
            ),
            "warning": (
                "Calibration uses six injected fault cases. "
                "The selected values are experimental candidates, "
                "not universal production thresholds."
            ),
        },
        "baseline": baseline,
        "best_candidate": best,
        "all_candidates": candidates,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, default=str)
    )

    print("\nDAY 17 — THRESHOLD CALIBRATION")
    print("=" * 58)

    print(f"Total episodes: {len(grouped)}")
    print(f"Injected episodes: {len(actual_positive)}")
    print(f"Clean episodes: {len(grouped) - len(actual_positive)}")
    print(f"Parameter combinations: {len(candidates)}")

    print("\nDAY 15 BASELINE")
    print("-" * 58)
    print(json.dumps(baseline, indent=2))

    print("\nBEST CALIBRATION CANDIDATE")
    print("-" * 58)
    print(json.dumps(best, indent=2))

    print("\nTOP 5 CANDIDATES")
    print("-" * 58)

    ranked = sorted(
        candidates,
        key=lambda item: (
            item["metrics"]["f1_score"],
            item["metrics"]["precision"],
            item["metrics"]["recall"],
        ),
        reverse=True,
    )

    for index, candidate in enumerate(ranked[:5], start=1):
        print(
            f"{index}. "
            f"z={candidate['parameters']['z_threshold']}, "
            f"min_run={candidate['parameters']['min_run_length']}, "
            f"precision={candidate['metrics']['precision']:.4f}, "
            f"recall={candidate['metrics']['recall']:.4f}, "
            f"F1={candidate['metrics']['f1_score']:.4f}"
        )

    print(f"\nReport saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
