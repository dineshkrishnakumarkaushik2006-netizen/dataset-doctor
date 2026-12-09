
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


CRITICAL_VALIDATORS = {
    "timestamps",
    "frame_indices",
    "state_numeric_values",
    "action_numeric_values",
}


def load_quality_records(report_path: Path) -> dict[int, dict]:
    """Load and validate episode quality records."""

    if not report_path.exists():
        raise FileNotFoundError(
            f"Quality report not found: {report_path}"
        )

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    records = report.get("episodes")

    if not isinstance(records, list) or not records:
        raise ValueError(
            "Quality report must contain a non-empty episodes list."
        )

    result = {}

    for record in records:
        episode_id = int(record["episode_index"])

        if episode_id in result:
            raise ValueError(
                f"Duplicate quality record for episode {episode_id}."
            )

        score = float(record["quality_score"])

        if not 0 <= score <= 100:
            raise ValueError(
                f"Invalid quality score for episode {episode_id}: {score}"
            )

        result[episode_id] = record

    return result


def resolve_dataset_paths(dataset_path: Path) -> tuple[Path, Path]:
    """Return the Parquet data directory and dataset root."""

    dataset_path = dataset_path.resolve()

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset does not exist: {dataset_path}"
        )

    if (dataset_path / "data").is_dir():
        return dataset_path / "data", dataset_path

    if dataset_path.is_dir() and list(
        dataset_path.rglob("*.parquet")
    ):
        return dataset_path, dataset_path.parent

    raise FileNotFoundError(
        f"No Parquet dataset data found under {dataset_path}"
    )


def load_dataset(dataset_path: Path) -> tuple[pd.DataFrame, Path]:
    """Load all episode data from Parquet files."""

    data_directory, dataset_root = resolve_dataset_paths(
        dataset_path
    )

    parquet_files = sorted(
        data_directory.rglob("*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found in {data_directory}"
        )

    frames = [
        pd.read_parquet(path)
        for path in parquet_files
    ]

    dataset = pd.concat(
        frames,
        ignore_index=True,
    )

    required = {
        "episode_index",
        "frame_index",
    }

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Dataset missing required columns: {sorted(missing)}"
        )

    return dataset, dataset_root


def decide_episode(
    record: dict[str, Any],
    minimum_score: float = 75.0,
    quarantine_manual_review: bool = True,
) -> dict[str, Any]:
    """Apply release policy to one episode."""

    episode_id = int(record["episode_index"])
    score = float(record["quality_score"])

    findings = record.get("validator_findings", {})

    if not isinstance(findings, dict):
        raise ValueError(
            f"Invalid validator_findings for episode {episode_id}"
        )

    manual_review = bool(
        record.get(
            "requires_manual_review",
            record.get("manual_review_required", False),
        )
    )

    critical_findings = sorted(
        name
        for name in CRITICAL_VALIDATORS
        if findings.get(name, False)
    )

    reasons = []

    if score < minimum_score:
        reasons.append("below_minimum_quality_score")

    if quarantine_manual_review and manual_review:
        reasons.append("manual_review_required")

    for validator_name in critical_findings:
        reasons.append(
            f"critical_validator:{validator_name}"
        )

    accepted = len(reasons) == 0

    return {
        "episode_index": episode_id,
        "quality_score": score,
        "accepted": accepted,
        "destination": (
            "processed" if accepted else "quarantine"
        ),
        "manual_review_required": manual_review,
        "critical_findings": critical_findings,
        "reasons": reasons,
    }


def build_release_candidate(
    dataset_path: str | Path,
    quality_report_path: str | Path,
    output_path: str | Path,
    minimum_score: float = 75.0,
    quarantine_manual_review: bool = True,
) -> dict[str, Any]:
    """Build and verify a policy-controlled dataset release candidate."""

    dataset_path = Path(dataset_path).resolve()
    quality_report_path = Path(quality_report_path).resolve()
    output_path = Path(output_path).resolve()

    if not 0 <= minimum_score <= 100:
        raise ValueError("minimum_score must be between 0 and 100.")

    dataset, dataset_root = load_dataset(dataset_path)

    # Prevent output from modifying or recursively reading the source.
    if (
        output_path == dataset_root
        or dataset_root in output_path.parents
        or output_path in dataset_root.parents
    ):
        raise ValueError(
            "Output directory must be separate from the source dataset."
        )

    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_path}"
        )

    quality_records = load_quality_records(
        quality_report_path
    )

    actual_episode_ids = {
        int(value)
        for value in dataset["episode_index"].unique()
    }

    quality_episode_ids = set(quality_records)

    if actual_episode_ids != quality_episode_ids:
        missing_quality = sorted(
            actual_episode_ids - quality_episode_ids
        )
        unknown_quality = sorted(
            quality_episode_ids - actual_episode_ids
        )

        raise ValueError(
            "Dataset and quality report episode IDs do not match. "
            f"Missing quality records: {missing_quality[:20]}; "
            f"Unknown quality records: {unknown_quality[:20]}"
        )

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_dir = output_path / "processed"
    quarantine_dir = output_path / "quarantine"

    processed_dir.mkdir()
    quarantine_dir.mkdir()

    episode_reports = []
    input_rows = len(dataset)

    processed_rows = 0
    quarantined_rows = 0

    processed_ids = set()
    quarantined_ids = set()

    for episode_id, episode_df in dataset.groupby(
        "episode_index",
        sort=True,
    ):
        episode_id = int(episode_id)

        record = quality_records[episode_id]

        decision = decide_episode(
            record,
            minimum_score=minimum_score,
            quarantine_manual_review=quarantine_manual_review,
        )

        episode_df = (
            episode_df
            .sort_values("frame_index")
            .reset_index(drop=True)
        )

        destination = decision["destination"]

        target_directory = (
            processed_dir
            if decision["accepted"]
            else quarantine_dir
        )

        target_path = (
            target_directory
            / f"episode_{episode_id:06d}.parquet"
        )

        episode_df.to_parquet(
            target_path,
            index=False,
        )

        rows = len(episode_df)

        if decision["accepted"]:
            processed_ids.add(episode_id)
            processed_rows += rows
        else:
            quarantined_ids.add(episode_id)
            quarantined_rows += rows

        episode_reports.append({
            **decision,
            "rows": rows,
            "path": str(target_path),
        })

    # Preserve basic dataset information when available.
    source_info = dataset_root / "meta" / "info.json"

    if source_info.exists():
        destination_meta = output_path / "meta"
        destination_meta.mkdir(exist_ok=True)

        shutil.copy2(
            source_info,
            destination_meta / "info.json",
        )

    # Verify episode conservation.
    all_output_ids = processed_ids | quarantined_ids

    overlap = processed_ids & quarantined_ids

    missing_ids = actual_episode_ids - all_output_ids
    unexpected_ids = all_output_ids - actual_episode_ids

    rows_conserved = (
        processed_rows + quarantined_rows == input_rows
    )

    episode_conserved = (
        all_output_ids == actual_episode_ids
        and not overlap
        and not missing_ids
        and not unexpected_ids
    )

    critical_leaks = []

    for record in episode_reports:
        if record["accepted"] and (
            record["critical_findings"]
            or (
                quarantine_manual_review
                and record["manual_review_required"]
            )
        ):
            critical_leaks.append(record["episode_index"])

    integrity_passed = (
        rows_conserved
        and episode_conserved
        and not critical_leaks
    )

    accepted_count = len(processed_ids)
    quarantined_count = len(quarantined_ids)
    total_episodes = len(actual_episode_ids)

    report = {
        "day": 28,
        "project": "Dataset Doctor",
        "purpose": "Production dataset release gate",
        "source_dataset": str(dataset_path),
        "output_dataset": str(output_path),
        "policy": {
            "minimum_quality_score": minimum_score,
            "quarantine_manual_review": quarantine_manual_review,
            "critical_validators": sorted(CRITICAL_VALIDATORS),
        },
        "summary": {
            "total_episodes": total_episodes,
            "accepted_episodes": accepted_count,
            "quarantined_episodes": quarantined_count,
            "retention_rate": round(
                accepted_count / total_episodes, 4
            ),
            "input_rows": input_rows,
            "processed_rows": processed_rows,
            "quarantined_rows": quarantined_rows,
            "rows_conserved": rows_conserved,
            "episodes_conserved": episode_conserved,
        },
        "verification": {
            "integrity_passed": integrity_passed,
            "critical_leaks": critical_leaks,
            "missing_episode_ids": sorted(missing_ids),
            "unexpected_episode_ids": sorted(unexpected_ids),
            "overlapping_episode_ids": sorted(overlap),
        },
        "release_status": (
            "PASS" if integrity_passed else "BLOCKED"
        ),
        "episodes": episode_reports,
        "limitations": [
            "This release contains per-episode Parquet data and "
            "copies meta/info.json when available.",
            "It does not rebuild LeRobot episode metadata or "
            "copy and remap video files.",
            "PASS verifies policy enforcement and row conservation; "
            "it does not prove that every undetected defect is absent.",
        ],
    }

    report_path = output_path / "release_gate_report.json"

    report_path.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    return report
