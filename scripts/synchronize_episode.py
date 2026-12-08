

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from dataset_doctor.validators.episode_sync import synchronize_episode


def find_parquet(
    dataset_path: Path,
    supplied_path: str | None,
    episode_index: int,
):
    if supplied_path:
        path = Path(supplied_path)
        if not path.is_absolute():
            path = Path.cwd() / path

        if not path.is_file():
            raise FileNotFoundError(f"Parquet file not found: {path}")

        return path

    import pyarrow.parquet as pq

    candidates = sorted(
        (dataset_path / "data").rglob("*.parquet")
    )

    for path in candidates:
        try:
            table = pq.read_table(
                path,
                columns=["episode_index"],
            )
            indices = table.column("episode_index").to_numpy()

            if (indices == episode_index).any():
                return path

        except Exception as exc:
            print(f"Skipping unreadable shard {path}: {exc}")

    raise FileNotFoundError(
        f"No Parquet shard contains episode {episode_index}"
    )


def find_video(
    dataset_path: Path,
    episode_index: int,
    supplied_path: str | None,
):
    if supplied_path:
        path = Path(supplied_path)

        if not path.is_absolute():
            path = Path.cwd() / path

        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        return path

    extensions = {".mp4", ".mkv", ".avi", ".mov"}

    pattern = re.compile(
        rf"episode[_-]?0*{episode_index}(?:\D|$)",
        re.IGNORECASE,
    )

    candidates = [
        path
        for path in dataset_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
        and pattern.search(path.stem)
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No video matching episode {episode_index} was found. "
            "Supply --video with the correct file."
        )

    if len(candidates) > 1:
        raise RuntimeError(
            "Multiple videos match this episode. "
            "Supply --video to select the correct camera stream."
        )

    return candidates[0]


def main():
    parser = argparse.ArgumentParser(
        description="Synchronize one robot episode with its camera video."
    )

    parser.add_argument(
        "--dataset",
        default="datasets/raw/pusht",
        help="LeRobot dataset directory",
    )
    parser.add_argument(
        "--episode",
        type=int,
        required=True,
        help="Episode index to synchronize",
    )
    parser.add_argument(
        "--parquet",
        default=None,
        help="Optional explicit Parquet shard path",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Optional explicit episode video path",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Maximum matching error in seconds",
    )
    parser.add_argument(
        "--video-offset",
        type=float,
        default=0.0,
        help="Seconds added to video timestamps before matching",
    )

    args = parser.parse_args()

    dataset_path = Path(args.dataset)

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}"
        )

    if args.episode < 0:
        parser.error("--episode must be non-negative")

    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")

    parquet_path = find_parquet(
        dataset_path,
        args.parquet,
        args.episode,
    )

    video_path = find_video(
        dataset_path,
        args.episode,
        args.video,
    )

    print("=" * 65)
    print("DATASET DOCTOR - EPISODE SYNCHRONIZATION")
    print("=" * 65)

    print(f"Parquet: {parquet_path}")
    print(f"Video:   {video_path}")

    report = synchronize_episode(
        parquet_path=parquet_path,
        video_path=video_path,
        episode_index=args.episode,
        tolerance_seconds=args.tolerance,
        stream_offset_seconds=args.video_offset,
    )

    report["generated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    report["configuration"] = {
        "tolerance_seconds": args.tolerance,
        "video_offset_seconds": args.video_offset,
    }

    output_directory = Path("reports/episode_sync")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_directory
        / f"episode_{args.episode:06d}_sync.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    sync = report["synchronization"]

    print("\nSYNCHRONIZATION RESULTS")
    print("-" * 65)
    print(f"Episode: {args.episode}")
    print(f"Robot samples: {sync['reference_sample_count']}")
    print(f"Video frames: {sync['stream_sample_count']}")
    print(f"Matched samples: {sync['matched_sample_count']}")
    print(
        "Unmatched robot samples: "
        f"{sync['unmatched_reference_count']}"
    )
    print(
        "Unmatched video frames: "
        f"{sync['unmatched_stream_count']}"
    )
    print(f"Match rate: {sync['match_rate']:.2%}")
    print(
        "Median offset: "
        f"{sync['median_offset_seconds']}"
    )
    print(
        "Maximum absolute error: "
        f"{sync['max_absolute_error_seconds']}"
    )
    print(f"Estimated drift: {sync['drift_ppm']} ppm")
    print(f"\nReport saved: {output_path}")


if __name__ == "__main__":
    main()
