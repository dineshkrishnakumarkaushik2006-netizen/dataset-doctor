import json
from pathlib import Path
from typing import Any


def _load_json(path: Path | str) -> dict[str, Any]:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")

    return data


def _validate_manifest(manifest: dict[str, Any], label: str) -> None:
    required = {
        "manifest_schema_version",
        "version_id",
        "hash_algorithm",
        "dataset",
        "provenance",
        "files",
    }

    missing = required - manifest.keys()

    if missing:
        raise ValueError(
            f"{label} manifest is missing fields: {sorted(missing)}"
        )

    if not isinstance(manifest["dataset"], dict):
        raise ValueError(f"{label} manifest has invalid dataset metadata")

    if not isinstance(manifest["files"], list):
        raise ValueError(f"{label} manifest files must be a list")

    dataset = manifest["dataset"]

    for field in ("name", "total_episodes", "total_rows", "total_files"):
        if field not in dataset:
            raise ValueError(
                f"{label} manifest dataset is missing '{field}'"
            )

    seen_paths = set()

    for record in manifest["files"]:
        if not isinstance(record, dict):
            raise ValueError(f"{label} manifest contains an invalid file record")

        for field in ("path", "sha256", "size_bytes", "type"):
            if field not in record:
                raise ValueError(
                    f"{label} file record is missing '{field}'"
                )

        file_path = record["path"]

        if not isinstance(file_path, str) or not file_path:
            raise ValueError(f"{label} manifest contains an invalid file path")

        if file_path in seen_paths:
            raise ValueError(
                f"{label} manifest contains duplicate file path: {file_path}"
            )

        seen_paths.add(file_path)


def _file_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        record["path"]: record
        for record in manifest["files"]
    }


def _episode_map(
    manifest: dict[str, Any],
) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {}

    for record in manifest["files"]:
        episode_indices = record.get("episode_indices", [])

        if not isinstance(episode_indices, list):
            continue

        for episode_id in episode_indices:
            episode_id = int(episode_id)
            result.setdefault(episode_id, []).append(record)

    return result


def _episode_ids(manifest: dict[str, Any]) -> set[int]:
    dataset_ids = manifest["dataset"].get("episode_indices", [])

    if dataset_ids:
        return {int(value) for value in dataset_ids}

    return set(_episode_map(manifest))


def _episode_signature(
    records: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    return sorted(
        (
            record["path"],
            record["sha256"],
        )
        for record in records
    )


def _compare_files(
    old_manifest: dict[str, Any],
    new_manifest: dict[str, Any],
) -> dict[str, Any]:
    old_files = _file_map(old_manifest)
    new_files = _file_map(new_manifest)

    old_paths = set(old_files)
    new_paths = set(new_files)

    added = sorted(new_paths - old_paths)
    removed = sorted(old_paths - new_paths)

    modified = sorted(
        path
        for path in old_paths & new_paths
        if old_files[path]["sha256"] != new_files[path]["sha256"]
    )

    unchanged = sorted(
        path
        for path in old_paths & new_paths
        if old_files[path]["sha256"] == new_files[path]["sha256"]
    )

    return {
        "added": added,
        "removed": removed,
        "modified": modified,
        "unchanged": unchanged,
        "counts": {
            "added": len(added),
            "removed": len(removed),
            "modified": len(modified),
            "unchanged": len(unchanged),
        },
    }


def _compare_episodes(
    old_manifest: dict[str, Any],
    new_manifest: dict[str, Any],
) -> dict[str, Any]:
    old_ids = _episode_ids(old_manifest)
    new_ids = _episode_ids(new_manifest)

    old_map = _episode_map(old_manifest)
    new_map = _episode_map(new_manifest)

    added = sorted(new_ids - old_ids)
    removed = sorted(old_ids - new_ids)

    modified = []

    for episode_id in sorted(old_ids & new_ids):
        old_records = old_map.get(episode_id, [])
        new_records = new_map.get(episode_id, [])

        # If both versions have file-level records, compare their hashes.
        # When multiple episodes share one Parquet file, a changed file
        # marks every episode in that file as potentially modified.
        if old_records and new_records:
            if _episode_signature(old_records) != _episode_signature(new_records):
                modified.append(episode_id)

    unchanged = sorted(
        (old_ids & new_ids) - set(modified)
    )

    return {
        "added": added,
        "removed": removed,
        "modified": modified,
        "unchanged": unchanged,
        "counts": {
            "added": len(added),
            "removed": len(removed),
            "modified": len(modified),
            "unchanged": len(unchanged),
        },
    }


def _find_episode_records(data: Any) -> dict[int, dict[str, Any]]:
    """
    Extract episode-level scores and filtering decisions from JSON reports.

    Supports common report layouts containing lists or nested dictionaries.
    """
    records: dict[int, dict[str, Any]] = {}

    id_keys = ("episode_index", "episode_id", "id")
    score_keys = ("quality_score", "score")
    decision_keys = (
        "decision",
        "filter_decision",
        "classification",
        "destination",
        "bucket",
        "status",
    )

    def visit(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
            return

        if not isinstance(value, dict):
            return

        episode_id = None

        for key in id_keys:
            if key in value:
                try:
                    episode_id = int(value[key])
                    break
                except (TypeError, ValueError):
                    pass

        if episode_id is not None:
            extracted: dict[str, Any] = {}

            for key in score_keys:
                if key in value:
                    try:
                        extracted["quality_score"] = float(value[key])
                        break
                    except (TypeError, ValueError):
                        pass

            for key in decision_keys:
                if key in value and isinstance(value[key], (str, int, float, bool)):
                    extracted["decision"] = str(value[key])
                    break

            if extracted:
                records.setdefault(episode_id, {}).update(extracted)

        for nested_value in value.values():
            if isinstance(nested_value, (dict, list)):
                visit(nested_value)

    visit(data)
    return records


def _load_optional_episode_report(
    path: Path | str | None,
) -> dict[int, dict[str, Any]]:
    if path is None:
        return {}

    return _find_episode_records(_load_json(path))


def _compare_episode_reports(
    old_report: dict[int, dict[str, Any]],
    new_report: dict[int, dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    changes = []

    for episode_id in sorted(set(old_report) | set(new_report)):
        old_value = old_report.get(episode_id, {}).get(field)
        new_value = new_report.get(episode_id, {}).get(field)

        if old_value != new_value:
            changes.append({
                "episode_index": episode_id,
                "old": old_value,
                "new": new_value,
            })

    return {
        "changes": changes,
        "changed_count": len(changes),
        "compared_episode_count": len(
            set(old_report) & set(new_report)
        ),
    }


def compare_dataset_versions(
    old_manifest_path: Path | str,
    new_manifest_path: Path | str,
    old_quality_report: Path | str | None = None,
    new_quality_report: Path | str | None = None,
    old_filtering_report: Path | str | None = None,
    new_filtering_report: Path | str | None = None,
) -> dict[str, Any]:
    """
    Compare two Dataset Doctor release manifests.

    File identity is based on relative path and SHA-256.
    Episode modification detection uses the file records containing each
    episode. If multiple episodes share a file, all may be marked modified
    when that shared file changes.
    """
    old_manifest = _load_json(old_manifest_path)
    new_manifest = _load_json(new_manifest_path)

    _validate_manifest(old_manifest, "Old")
    _validate_manifest(new_manifest, "New")

    old_dataset = old_manifest["dataset"]
    new_dataset = new_manifest["dataset"]

    if old_dataset["name"] != new_dataset["name"]:
        raise ValueError(
            "Cannot compare different datasets: "
            f"{old_dataset['name']} vs {new_dataset['name']}"
        )

    old_quality = _load_optional_episode_report(old_quality_report)
    new_quality = _load_optional_episode_report(new_quality_report)

    old_filtering = _load_optional_episode_report(old_filtering_report)
    new_filtering = _load_optional_episode_report(new_filtering_report)

    old_provenance = old_manifest.get("provenance") or {}
    new_provenance = new_manifest.get("provenance") or {}

    old_provenance_hash = old_provenance.get("filtering_report_sha256")
    new_provenance_hash = new_provenance.get("filtering_report_sha256")

    old_episode_count = int(old_dataset["total_episodes"])
    new_episode_count = int(new_dataset["total_episodes"])

    old_row_count = int(old_dataset["total_rows"])
    new_row_count = int(new_dataset["total_rows"])

    old_file_count = int(old_dataset["total_files"])
    new_file_count = int(new_dataset["total_files"])

    return {
        "comparison_schema_version": 1,
        "dataset_name": old_dataset["name"],
        "old_version_id": old_manifest["version_id"],
        "new_version_id": new_manifest["version_id"],
        "identical_version": (
            old_manifest["version_id"] == new_manifest["version_id"]
        ),
        "dataset_changes": {
            "episodes": {
                "old": old_episode_count,
                "new": new_episode_count,
                "delta": new_episode_count - old_episode_count,
            },
            "rows": {
                "old": old_row_count,
                "new": new_row_count,
                "delta": new_row_count - old_row_count,
            },
            "files": {
                "old": old_file_count,
                "new": new_file_count,
                "delta": new_file_count - old_file_count,
            },
        },
        "file_changes": _compare_files(old_manifest, new_manifest),
        "episode_changes": _compare_episodes(old_manifest, new_manifest),
        "quality_score_changes": _compare_episode_reports(
            old_quality, new_quality, "quality_score"
        ),
        "filtering_decision_changes": _compare_episode_reports(
            old_filtering, new_filtering, "decision"
        ),
        "provenance": {
            "old_filtering_report_sha256": old_provenance_hash,
            "new_filtering_report_sha256": new_provenance_hash,
            "changed": old_provenance_hash != new_provenance_hash,
        },
    }
