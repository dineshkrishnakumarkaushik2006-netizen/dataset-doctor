
import argparse
import json
from pathlib import Path

from dataset_doctor.anomaly.statistical import (
    DEFAULT_THRESHOLD,
    detect_statistical_anomalies,
    load_episode_features,
)


def main():
    parser = argparse.ArgumentParser(
        description="Detect statistical anomalies in robot episodes"
    )

    parser.add_argument(
        "--dataset",
        default="datasets/raw/pusht",
        help="Path to the LeRobot dataset",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Absolute robust Z-score threshold",
    )

    parser.add_argument(
        "--output",
        default="reports/day10_statistical_anomalies.json",
        help="Output JSON report path",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("DATASET DOCTOR - STATISTICAL ANOMALY DETECTION")
    print("=" * 65)

    print("\n[1/4] Extracting episode features...")
    episode_features = load_episode_features(args.dataset)

    print(f"Episodes processed: {len(episode_features)}")

    print("\n[2/4] Running robust statistical analysis...")
    report = detect_statistical_anomalies(
        episode_features,
        threshold=args.threshold,
    )

    print("\n[3/4] Saving anomaly report...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("\n[4/4] Detection summary")
    print("-" * 65)

    print(f"Episodes analyzed: {report['episodes_analyzed']}")
    print(f"Normal episodes: {report['normal_episode_count']}")
    print(f"Suspicious episodes: {report['anomalous_episode_count']}")
    print(f"Extraction errors: {len(report['extraction_errors'])}")

    suspicious = [
        episode for episode in report["episodes"]
        if episode["status"] == "suspicious"
    ]

    for episode in suspicious[:10]:
        print(
            f"\nEpisode {episode['episode_index']}: "
            f"score={episode['anomaly_score']}"
        )

        for finding in episode["findings"]:
            print(
                f"  {finding['feature']}: "
                f"{finding['direction']} "
                f"(Z={finding['robust_z_score']})"
            )

    print("\n" + "-" * 65)
    print(f"Report saved: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
