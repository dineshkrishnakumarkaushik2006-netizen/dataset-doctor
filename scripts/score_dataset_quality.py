
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from dataset_doctor.fault_injection.benchmark import (
    _has_findings,
    _run_episode_validators,
)
from dataset_doctor.fault_injection.calibration import (
    contains_validator_error,
)
from dataset_doctor.scoring.quality import (
    calculate_episode_quality,
    score_dataset,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET = ROOT / "datasets" / "raw" / "pusht"
DEFAULT_OUTPUT = ROOT / "reports" / "day18_quality_report.json"


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load all Parquet data files from a LeRobot dataset."""

    data_directory = dataset_path / "data"

    parquet_files = sorted(data_directory.rglob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found under {data_directory}"
        )

    frames = [
        pd.read_parquet(path)
        for path in parquet_files
    ]

    dataset = pd.concat(frames, ignore_index=True)

    if "episode_index" not in dataset.columns:
        raise ValueError("Dataset is missing episode_index.")

    return dataset


def analyze_episode(episode_id: int, episode_df: pd.DataFrame) -> dict[str, Any]:
    """Validate and score one robot demonstration episode."""

    episode_df = (
        episode_df
        .sort_values("frame_index")
        .reset_index(drop=True)
    )

    validator_results = _run_episode_validators(episode_df)

    findings = {}
    errors = []

    for validator_name, result in validator_results.items():

        if contains_validator_error(result):
            errors.append(validator_name)
            findings[validator_name] = False
            continue

        findings[validator_name] = bool(
            _has_findings(result)
        )

    quality = calculate_episode_quality(
        validator_findings=findings,
        validator_errors=errors,
    )

    return {
        "episode_index": episode_id,
        **quality,
        "validator_findings": findings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score robotics dataset episode quality."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="LeRobot dataset directory.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON report path.",
    )

    args = parser.parse_args()

    dataset_path = args.dataset.resolve()
    output_path = args.output.resolve()

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {dataset_path}"
        )

    dataset = load_dataset(dataset_path)

    episode_records = []

    grouped = dataset.groupby(
        "episode_index",
        sort=True,
    )

    print("DAY 18 — EPISODE QUALITY SCORING")
    print("=" * 60)
    print(f"Dataset: {dataset_path}")
    print(f"Total rows: {len(dataset)}")
    print(f"Processing {len(grouped)} episodes...\n")

    for episode_id, episode_df in grouped:
        episode_id = int(episode_id)

        record = analyze_episode(
            episode_id,
            episode_df,
        )

        episode_records.append(record)

        print(
            f"Episode {episode_id:06d} | "
            f"Score: {record['quality_score']:6.2f} | "
            f"Category: {record['quality_category']:10s} | "
            f"Problems: {record['detected_problem_count']}"
        )

    summary = score_dataset(episode_records)

    report = {
        "day": 18,
        "project": "Dataset Doctor",
        "purpose": "Episode-level robotics dataset quality scoring",
        "dataset_path": str(dataset_path),
        "scoring_method": {
            "starting_score": 100,
            "minimum_score": 0,
            "maximum_score": 100,
            "validator_weights": {
                "schema": 30,
                "timestamp": 25,
                "frame": 25,
                "numeric": 20,
                "discontinuity": 15,
                "frozen": 12,
                "video": 20,
                "unknown": 10,
            },
            "categories": {
                "excellent": "90-100",
                "acceptable": "75-89.99",
                "poor": "50-74.99",
                "rejected": "0-49.99",
            },
            "note": (
                "These are initial heuristic weights, not "
                "empirically validated probabilities of data quality."
            ),
        },
        "summary": summary,
        "episodes": episode_records,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(report, indent=2, default=str)
    )

    print("\nDATASET QUALITY SUMMARY")
    print("-" * 60)

    print(f"Total episodes: {summary['total_episodes']}")
    print(
        "Average score: "
        f"{summary['average_quality_score']:.2f}/100"
    )
    print(
        "Minimum score: "
        f"{summary['minimum_quality_score']:.2f}"
    )
    print(
        "Maximum score: "
        f"{summary['maximum_quality_score']:.2f}"
    )

    print("\nQUALITY CATEGORIES")

    for category, count in summary["category_counts"].items():
        percentage = count / summary["total_episodes"] * 100

        print(
            f"{category:12s}: {count:4d} "
            f"({percentage:.2f}%)"
        )

    print(
        "\nEpisodes requiring manual review: "
        f"{summary['manual_review_count']}"
    )

    print(f"\nReport saved: {output_path}")


if __name__ == "__main__":
    main()
