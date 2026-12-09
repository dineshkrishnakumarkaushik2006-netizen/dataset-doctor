
import argparse
import json
from pathlib import Path

from dataset_doctor.anomaly.isolation_forest import (
    analyze_dataset,
)


def main():
    parser = argparse.ArgumentParser(
        description="Detect robot dataset anomalies using Isolation Forest"
    )

    parser.add_argument(
        "--dataset",
        default="datasets/raw/pusht",
        help="Path to the LeRobot dataset",
    )

    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="Expected proportion of anomalies",
    )

    parser.add_argument(
        "--estimators",
        type=int,
        default=300,
        help="Number of trees in the Isolation Forest",
    )

    parser.add_argument(
        "--output",
        default="reports/day11_isolation_forest.json",
        help="Output JSON report",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("DATASET DOCTOR - ISOLATION FOREST")
    print("=" * 65)

    print("\n[1/4] Loading robot dataset and extracting features...")

    report = analyze_dataset(
        dataset_path=args.dataset,
        contamination=args.contamination,
        n_estimators=args.estimators,
    )

    print("\n[2/4] Training Isolation Forest...")
    print("Model training and prediction completed.")

    print("\n[3/4] Saving machine-learning report...")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n[4/4] Detection summary")
    print("-" * 65)

    print(f"Episodes analyzed: {report['episodes_analyzed']}")
    print(f"Normal episodes: {report['normal_episode_count']}")
    print(
        "Suspicious episodes: "
        f"{report['anomalous_episode_count']}"
    )
    print(
        "Extraction errors: "
        f"{len(report['extraction_errors'])}"
    )

    print("\nTop 10 most unusual episodes:")

    for episode in report["episodes"][:10]:
        print(
            f"Episode {episode['episode_index']:>4} | "
            f"{episode['status']:<10} | "
            f"Anomaly score: {episode['anomaly_score']:.6f} | "
            f"Decision score: {episode['decision_score']:.6f}"
        )

    print("-" * 65)
    print(f"Report saved: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
