
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from dataset_doctor.scoring.filtering import (
    FilteringPolicy,
    classify_dataset,
)


def load_quality_records(
    report_path: Path,
) -> list[dict[str, Any]]:

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if isinstance(report, list):
        records = report

    elif isinstance(report, dict):
        records = None

        for key in (
            "episodes",
            "episode_results",
            "episode_scores",
            "records",
        ):
            if isinstance(report.get(key), list):
                records = report[key]
                break

        if records is None:
            raise ValueError(
                "Could not find episode records in quality report. "
                "Expected a list under episodes, episode_results, "
                "episode_scores, or records."
            )
    else:
        raise ValueError("Invalid quality report format")

    if not records:
        raise ValueError("Quality report contains no episodes")

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid episode record")

        if "episode_index" not in record:
            raise ValueError(
                "Quality record is missing episode_index"
            )

    return records


def load_dataset_episodes(
    dataset_path: Path,
) -> dict[int, pd.DataFrame]:

    parquet_files = sorted(
        (dataset_path / "data").rglob("*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found in {dataset_path / 'data'}"
        )

    episodes: dict[int, list[pd.DataFrame]] = {}

    for parquet_path in parquet_files:
        frame = pd.read_parquet(parquet_path)

        if "episode_index" not in frame.columns:
            raise ValueError(
                f"Missing episode_index in {parquet_path}"
            )

        for episode_index, group in frame.groupby(
            "episode_index",
            sort=True,
        ):
            episode_index = int(episode_index)

            episodes.setdefault(
                episode_index, []
            ).append(group.copy())

    return {
        episode_index: pd.concat(
            frames,
            ignore_index=True,
        )
        for episode_index, frames in episodes.items()
    }


def write_episode(
    frame: pd.DataFrame,
    destination: Path,
    episode_index: int,
) -> dict[str, Any]:

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        destination
        / f"episode_{episode_index:06d}.parquet"
    )

    frame.to_parquet(
        output_path,
        index=False,
    )

    return {
        "path": str(output_path),
        "rows": len(frame),
    }


def run_filtering_pipeline(
    dataset_path: Path,
    quality_report_path: Path,
    output_root: Path,
    minimum_quality_score: float = 75.0,
) -> dict[str, Any]:

    dataset_path = dataset_path.resolve()
    output_root = output_root.resolve()
    quality_report_path = quality_report_path.resolve()

    if not dataset_path.is_dir():
        raise FileNotFoundError(dataset_path)

    if output_root == dataset_path:
        raise ValueError(
            "Output directory cannot be the raw dataset directory"
        )

    if output_root == quality_report_path:
        raise ValueError(
            "Output directory cannot be the quality report file"
        )

    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_root}. "
            "Use a new output directory or move the old results."
        )

    policy = FilteringPolicy(
        minimum_quality_score=minimum_quality_score,
        quarantine_manual_review=True,
    )

    quality_records = load_quality_records(
        quality_report_path
    )

    decisions = classify_dataset(
        quality_records,
        policy,
    )

    episode_data = load_dataset_episodes(
        dataset_path
    )

    quality_ids = {
        int(record["episode_index"])
        for record in quality_records
    }

    dataset_ids = set(episode_data)

    missing_scores = sorted(dataset_ids - quality_ids)
    unknown_scores = sorted(quality_ids - dataset_ids)

    if missing_scores or unknown_scores:
        raise ValueError(
            "Quality report and dataset episode IDs do not match. "
            f"Missing quality scores: {missing_scores[:20]}. "
            f"Unknown quality records: {unknown_scores[:20]}."
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_root = output_root / "processed"
    quarantine_root = output_root / "quarantine"

    processed_manifest = []
    quarantine_manifest = []

    original_row_count = sum(
        len(frame) for frame in episode_data.values()
    )

    for decision in decisions:
        episode_index = decision["episode_index"]
        frame = episode_data[episode_index]

        if decision["accepted"]:
            result = write_episode(
                frame,
                processed_root,
                episode_index,
            )

            processed_manifest.append({
                **decision,
                **result,
            })

        else:
            result = write_episode(
                frame,
                quarantine_root,
                episode_index,
            )

            quarantine_manifest.append({
                **decision,
                **result,
            })

    processed_rows = sum(
        item["rows"] for item in processed_manifest
    )

    quarantined_rows = sum(
        item["rows"] for item in quarantine_manifest
    )

    if processed_rows + quarantined_rows != original_row_count:
        raise RuntimeError(
            "Data conservation check failed: row count mismatch"
        )

    if (
        len(processed_manifest)
        + len(quarantine_manifest)
        != len(episode_data)
    ):
        raise RuntimeError(
            "Episode conservation check failed"
        )

    report = {
        "dataset": str(dataset_path),
        "quality_report": str(quality_report_path),
        "policy": {
            "minimum_quality_score": minimum_quality_score,
            "quarantine_manual_review": True,
        },
        "summary": {
            "total_episodes": len(episode_data),
            "processed_episodes": len(processed_manifest),
            "quarantined_episodes": len(quarantine_manifest),
            "original_rows": original_row_count,
            "processed_rows": processed_rows,
            "quarantined_rows": quarantined_rows,
            "row_conservation_passed": True,
            "episode_conservation_passed": True,
        },
        "processed": processed_manifest,
        "quarantine": quarantine_manifest,
    }

    report_path = output_root / "filtering_report.json"

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    # Preserve the dataset's descriptive metadata.
    source_info = dataset_path / "meta" / "info.json"

    if source_info.exists():
        metadata_destination = output_root / "meta"
        metadata_destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            source_info,
            metadata_destination / "info.json",
        )

    return report
