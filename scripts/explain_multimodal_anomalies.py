
import argparse
import json
from pathlib import Path

from dataset_doctor.anomaly.multimodal import (
    extract_multimodal_features,
    detect_multimodal_anomalies,
)
from dataset_doctor.anomaly.explainability import (
    explain_multimodal_anomalies,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate explainable multimodal robot "
            "dataset anomaly reports"
        )
    )

    parser.add_argument(
        "--dataset",
        default="datasets/raw/pusht",
        help="Path to the LeRobot dataset",
    )

    parser.add_argument(
        "--video-key",
        default="observation.image",
        help="Video observation key",
    )

    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="Expected anomaly proportion",
    )

    parser.add_argument(
        "--estimators",
        type=int,
        default=300,
        help="Number of Isolation Forest trees",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of strongest feature indicators per episode",
    )

    parser.add_argument(
        "--output",
        default="reports/day13_explainability.json",
        help="Output JSON report",
    )

    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    output_path = Path(args.output)

    print("=" * 65)
    print("DATASET DOCTOR - DAY 13")
    print("EXPLAINABLE MULTIMODAL ANOMALY DETECTION")
    print("=" * 65)

    print("\n[1/4] Extracting robot and video features...")

    episode_features = extract_multimodal_features(
        dataset_path,
        video_key=args.video_key,
    )

    print(
        f"Extracted results for {len(episode_features)} episodes"
    )

    print("\n[2/4] Running multimodal Isolation Forest...")

    model_report = detect_multimodal_anomalies(
        episode_features,
        contamination=args.contamination,
        n_estimators=args.estimators,
    )

    print(
        "Episodes analyzed:",
        model_report["episodes_analyzed"],
    )

    print(
        "Suspicious episodes:",
        model_report["anomalous_episode_count"],
    )

    print("\n[3/4] Generating feature-level explanations...")

    explainability_report = explain_multimodal_anomalies(
        episode_features,
        model_report,
        top_k=args.top_k,
    )

    print(
        "Episodes explained:",
        explainability_report["episode_count"],
    )

    print(
        "Suspicious episodes explained:",
        explainability_report["suspicious_episode_count"],
    )

    print("\n[4/4] Saving reports...")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_report = {
        "project": "Dataset Doctor",
        "day": 13,
        "dataset": str(dataset_path),
        "model_report": model_report,
        "explainability_report": explainability_report,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            final_report,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("DAY 13 COMPLETED")
    print("=" * 65)

    print("Episodes analyzed:", model_report["episodes_analyzed"])
    print(
        "Suspicious:",
        model_report["anomalous_episode_count"],
    )
    print(
        "Normal:",
        model_report["normal_episode_count"],
    )
    print(
        "Extraction errors:",
        len(model_report["extraction_errors"]),
    )
    print("Output:", output_path)


if __name__ == "__main__":
    main()
