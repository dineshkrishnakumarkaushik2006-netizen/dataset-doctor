
import argparse
import json
from pathlib import Path

from dataset_doctor.anomaly.multimodal import (
    analyze_multimodal_dataset,
)


def main():
    parser = argparse.ArgumentParser(
        description="Detect anomalies using robot and video data"
    )

    parser.add_argument(
        "--dataset",
        default="datasets/raw/pusht",
    )

    parser.add_argument(
        "--video-key",
        default="observation.image",
    )

    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--estimators",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--output",
        default="reports/day12_multimodal_anomalies.json",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("DATASET DOCTOR - MULTIMODAL ANOMALY DETECTION")
    print("=" * 70)

    print("\n[1/4] Extracting robot and video features...")

    report = analyze_multimodal_dataset(
        dataset_path=args.dataset,
        video_key=args.video_key,
        contamination=args.contamination,
        n_estimators=args.estimators,
    )

    print("\n[2/4] Running multimodal Isolation Forest...")
    print("Model training and prediction completed.")

    print("\n[3/4] Saving report...")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("\n[4/4] Detection summary")
    print("-" * 70)

    print(f"Features per episode: {report['feature_count']}")
    print(f"Episodes analyzed: {report['episodes_analyzed']}")
    print(f"Normal episodes: {report['normal_episode_count']}")
    print(f"Suspicious episodes: {report['anomalous_episode_count']}")
    print(f"Extraction errors: {len(report['extraction_errors'])}")

    print("\nTop 10 unusual episodes:")

    for episode in report["episodes"][:10]:
        print(
            f"Episode {episode['episode_index']:>4} | "
            f"{episode['status']:<10} | "
            f"Anomaly score: {episode['anomaly_score']:.6f}"
        )

    if report["extraction_errors"]:
        print("\nEpisodes with extraction errors:")

        for item in report["extraction_errors"][:10]:
            print(
                f"Episode {item['episode_index']}: {item['error']}"
            )

    print("-" * 70)
    print(f"Report saved: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
