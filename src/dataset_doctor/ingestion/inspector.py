
import json
from pathlib import Path

import pyarrow.parquet as pq


def inspect_dataset(dataset_path: str) -> dict:
    """Inspect the structure of a local LeRobot dataset."""

    root = Path(dataset_path).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}"
        )

    files = sorted(
        path for path in root.rglob("*")
        if path.is_file()
    )

    total_size = sum(
        path.stat().st_size for path in files
    )

    info_path = root / "meta" / "info.json"

    if not info_path.exists():
        raise FileNotFoundError(
            "meta/info.json not found. "
            "This may not be a supported LeRobot dataset."
        )

    with info_path.open("r", encoding="utf-8") as file:
        info = json.load(file)

    data_files = sorted(
        (root / "data").rglob("*.parquet")
    ) if (root / "data").exists() else []

    episode_files = sorted(
        (root / "meta" / "episodes").rglob("*.parquet")
    ) if (root / "meta" / "episodes").exists() else []

    videos = sorted(root.rglob("*.mp4"))

    
    if episode_files or (
        (root / "meta" / "episodes").exists()
        and (root / "data").exists()
    ):
        dataset_format = "LeRobot v3-style"

    elif (root / "meta" / "episodes.jsonl").exists():
        dataset_format = "LeRobot v2-style"

    else:
        dataset_format = "Unknown / incomplete"


    features = info.get("features", {})

    parquet_summary = None

    if data_files:
        parquet_file = pq.ParquetFile(data_files[0])

        schema = [
            {
                "name": field.name,
                "type": str(field.type),
            }
            for field in parquet_file.schema_arrow
        ]

        # Read only a small initial batch.
        # Avoid loading the entire dataset into RAM.
        preview_columns = [
            field.name
            for field in parquet_file.schema_arrow
            if not (
                field.type == __import__("pyarrow").binary()
                or field.type == __import__("pyarrow").large_binary()
            )
        ][:6]

        sample = []

        if preview_columns:
            batches = parquet_file.iter_batches(
                batch_size=5,
                columns=preview_columns,
            )

            first_batch = next(batches, None)

            if first_batch is not None:
                sample = first_batch.to_pylist()

        parquet_summary = {
            "file": str(data_files[0].relative_to(root)),
            "rows": parquet_file.metadata.num_rows,
            "row_groups": parquet_file.metadata.num_row_groups,
            "columns": schema,
            "sample": sample,
        }

    return {
        "path": str(root),
        "format": dataset_format,
        "file_count": len(files),
        "size_bytes": total_size,
        "fps": info.get("fps"),
        "total_episodes": info.get("total_episodes"),
        "total_frames": info.get("total_frames"),
        "robot_type": info.get("robot_type"),
        "features": list(features.keys()),
        "data_shards": len(data_files),
        "episode_metadata_shards": len(episode_files),
        "video_count": len(videos),
        "parquet": parquet_summary,
    }
