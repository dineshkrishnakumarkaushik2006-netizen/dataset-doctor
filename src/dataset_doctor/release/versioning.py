
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


MANIFEST_SCHEMA_VERSION = 1
HASH_ALGORITHM = "sha256"


def sha256_file(file_path: Path) -> str:
    """Calculate a file's SHA-256 hash without loading it all into memory."""

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _canonical_json(data: Any) -> bytes:
    """Serialize data deterministically for hashing."""

    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _calculate_version_id(files: list[dict[str, Any]]) -> str:
    """Create a deterministic identity from dataset file records."""

    identity = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "hash_algorithm": HASH_ALGORITHM,
        "files": files,
    }

    return hashlib.sha256(
        _canonical_json(identity)
    ).hexdigest()


def _inspect_file(
    dataset_root: Path,
    file_path: Path,
) -> dict[str, Any]:
    """Collect content and episode information for one file."""

    relative_path = file_path.relative_to(
        dataset_root
    ).as_posix()

    record: dict[str, Any] = {
        "path": relative_path,
        "sha256": sha256_file(file_path),
        "size_bytes": file_path.stat().st_size,
        "type": file_path.suffix.lower().lstrip("."),
        "row_count": None,
        "episode_indices": None,
    }

    if file_path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(file_path)

        if "episode_index" not in frame.columns:
            raise ValueError(
                f"Missing episode_index in {relative_path}"
            )

        episode_indices = sorted(
            int(value)
            for value in frame["episode_index"].dropna().unique()
        )

        if frame["episode_index"].isna().any():
            raise ValueError(
                f"Null episode_index found in {relative_path}"
            )

        record["row_count"] = len(frame)
        record["episode_indices"] = episode_indices

    return record


def _collect_dataset_files(
    dataset_root: Path,
) -> list[dict[str, Any]]:
    """Collect processed Parquet files and dataset metadata."""

    processed_dir = dataset_root / "processed"

    if not processed_dir.is_dir():
        raise FileNotFoundError(
            f"Processed directory not found: {processed_dir}"
        )

    parquet_files = sorted(
        processed_dir.rglob("*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No processed Parquet files found in {processed_dir}"
        )

    files_to_include = list(parquet_files)

    info_path = dataset_root / "meta" / "info.json"

    if info_path.is_file():
        files_to_include.append(info_path)

    records = [
        _inspect_file(dataset_root, path)
        for path in sorted(files_to_include)
    ]

    all_episode_ids = []

    for record in records:
        if record["episode_indices"] is not None:
            all_episode_ids.extend(
                record["episode_indices"]
            )

    if len(all_episode_ids) != len(set(all_episode_ids)):
        raise ValueError(
            "An episode appears in more than one Parquet file"
        )

    return records


def create_dataset_version(
    dataset_root: Path,
    release_root: Path,
    provenance_report: Path | None = None,
) -> dict[str, Any]:
    """Create a deterministic version manifest for a filtered dataset."""

    dataset_root = dataset_root.resolve()
    release_root = release_root.resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    if release_root == dataset_root or dataset_root in release_root.parents:
        raise ValueError(
            "Release directory cannot be inside the dataset directory"
        )

    if provenance_report is not None:
        provenance_report = provenance_report.resolve()

        if not provenance_report.is_file():
            raise FileNotFoundError(provenance_report)

        if provenance_report.is_relative_to(dataset_root):
            raise ValueError(
                "Provenance report must be outside the dataset directory"
            )

    files = _collect_dataset_files(dataset_root)

    version_id = _calculate_version_id(files)

    episode_ids = sorted({
        episode_id
        for record in files
        if record["episode_indices"] is not None
        for episode_id in record["episode_indices"]
    })

    total_rows = sum(
        record["row_count"] or 0
        for record in files
    )

    provenance = {
        "filtering_report_sha256": (
            sha256_file(provenance_report)
            if provenance_report is not None
            else None
        ),
        "filtering_report_name": (
            provenance_report.name
            if provenance_report is not None
            else None
        ),
    }

    manifest = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "version_id": version_id,
        "hash_algorithm": HASH_ALGORITHM,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": dataset_root.name,
            "total_episodes": len(episode_ids),
            "total_rows": total_rows,
            "total_files": len(files),
            "episode_indices": episode_ids,
        },
        "provenance": provenance,
        "files": files,
    }

    version_dir = release_root / version_id
    manifest_path = version_dir / "manifest.json"

    version_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if manifest_path.exists():
        existing = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if existing.get("version_id") != version_id:
            raise ValueError(
                "Existing manifest does not match its directory"
            )
    else:
        temporary_path = version_dir / "manifest.json.tmp"

        temporary_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        temporary_path.replace(manifest_path)

    return {
        "version_id": version_id,
        "manifest_path": str(manifest_path),
        "summary": manifest["dataset"],
        "provenance": provenance,
    }



def verify_dataset_version(
    dataset_root: Path,
    manifest_path: Path | str,
) -> dict[str, Any]:
    """Verify dataset files against a saved manifest."""

    dataset_root = Path(dataset_root).resolve()
    manifest_path = Path(manifest_path).resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if manifest.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema version")

    files = manifest.get("files")

    if not isinstance(files, list) or not files:
        raise ValueError("Manifest contains no file records")

    expected_version_id = _calculate_version_id(files)

    if expected_version_id != manifest.get("version_id"):
        raise ValueError(
            "Manifest version ID is invalid or has been modified"
        )

    checked_files = []
    failures = []

    for expected in files:
        relative_path = Path(expected["path"])

        if relative_path.is_absolute() or ".." in relative_path.parts:
            failures.append({
                "path": expected["path"],
                "reason": "unsafe_manifest_path",
            })
            continue

        actual_path = (dataset_root / relative_path).resolve()

        if dataset_root not in actual_path.parents:
            failures.append({
                "path": expected["path"],
                "reason": "path_outside_dataset_root",
            })
            continue

        if not actual_path.is_file():
            failures.append({
                "path": expected["path"],
                "reason": "missing_file",
            })
            continue

        actual = _inspect_file(
            dataset_root,
            actual_path,
        )

        if actual != expected:
            failures.append({
                "path": expected["path"],
                "reason": "file_content_or_metadata_changed",
                "expected_sha256": expected["sha256"],
                "actual_sha256": actual["sha256"],
            })
        else:
            checked_files.append(expected["path"])

    return {
        "version_id": manifest["version_id"],
        "verified": len(failures) == 0,
        "checked_file_count": len(checked_files),
        "failed_file_count": len(failures),
        "checked_files": checked_files,
        "failures": failures,
    }
