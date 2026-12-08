
import json
from datetime import datetime, timezone
from pathlib import Path

from dataset_doctor.validators.video import validate_video_directory


DATASET_PATH = Path("datasets/raw/pusht")
REPORT_PATH = Path("reports/video_integrity_report.json")


def main():
    print("=" * 65)
    print("DATASET DOCTOR - VIDEO INTEGRITY VALIDATION")
    print("=" * 65)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_PATH}"
        )

    report = validate_video_directory(DATASET_PATH)

    report["generated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(f"Dataset: {DATASET_PATH}")
    print(f"Videos discovered: {report['video_count']}")
    print(f"Videos successful: {report['summary']['success']}")
    print(f"Videos failed: {report['summary']['failed']}")
    print(
        "Videos with issues: "
        f"{report['summary']['videos_with_issues']}"
    )

    if report["video_count"] == 0:
        print("\nNo video files were found in this dataset sample.")
        print("The video validation engine is ready, but real-video")
        print("validation requires a dataset containing video files.")

    for video in report["videos"]:
        print(f"\nVIDEO: {video['video_path']}")
        print(f"STATUS: {video['status']}")

        analysis = video.get("analysis", {})

        if analysis:
            print(f"Frames: {analysis['frame_count']}")
            print(
                "Duplicate frames: "
                f"{analysis['duplicate_frame_count']}"
            )
            print(
                "Frozen segments: "
                f"{analysis['frozen_segment_count']}"
            )
            print(
                "Timestamp issues: "
                f"{analysis['timestamp_issue_count']}"
            )

        for issue in video["issues"]:
            print(f"  - {issue['type']}")

    print(f"\nFull report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
