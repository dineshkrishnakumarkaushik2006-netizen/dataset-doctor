
import json

import pandas as pd
import pytest

from dataset_doctor.release.versioning import (
    create_dataset_version,
    verify_dataset_version,
)


def create_sample_dataset(root):
    processed = root / "processed"
    metadata = root / "meta"

    processed.mkdir(parents=True)
    metadata.mkdir(parents=True)

    pd.DataFrame({
        "episode_index": [0, 0, 1, 1],
        "frame_index": [0, 1, 0, 1],
        "timestamp": [0.0, 0.1, 0.0, 0.1],
        "action": [1.0, 2.0, 3.0, 4.0],
    }).to_parquet(
        processed / "episodes.parquet",
        index=False,
    )

    (metadata / "info.json").write_text(
        json.dumps({"fps": 10}),
        encoding="utf-8",
    )

    return root


def create_version(root, release_root, provenance=None):
    return create_dataset_version(
        dataset_root=root,
        release_root=release_root,
        provenance_report=provenance,
    )


def test_version_creation(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    result = create_version(
        dataset,
        tmp_path / "releases",
    )

    assert len(result["version_id"]) == 64
    assert result["summary"]["total_episodes"] == 2
    assert result["summary"]["total_rows"] == 4
    assert result["summary"]["total_files"] == 2


def test_manifest_is_created(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    result = create_version(
        dataset,
        tmp_path / "releases",
    )

    manifest_path = result["manifest_path"]

    assert (tmp_path / "releases").exists()

    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["version_id"] == result["version_id"]
    assert manifest["hash_algorithm"] == "sha256"
    assert len(manifest["files"]) == 2


def test_identical_dataset_has_identical_version(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    first = create_version(
        dataset,
        tmp_path / "release_a",
    )

    second = create_version(
        dataset,
        tmp_path / "release_b",
    )

    assert first["version_id"] == second["version_id"]


def test_modified_dataset_has_different_version(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    first = create_version(
        dataset,
        tmp_path / "releases",
    )

    changed = pd.DataFrame({
        "episode_index": [0, 0, 1, 1],
        "frame_index": [0, 1, 0, 1],
        "timestamp": [0.0, 0.1, 0.0, 0.1],
        "action": [1.0, 2.0, 3.0, 99.0],
    })

    changed.to_parquet(
        dataset / "processed" / "episodes.parquet",
        index=False,
    )

    second = create_version(
        dataset,
        tmp_path / "releases",
    )

    assert first["version_id"] != second["version_id"]


def test_successful_integrity_verification(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    result = create_version(
        dataset,
        tmp_path / "releases",
    )

    verification = verify_dataset_version(
        dataset,
        result["manifest_path"],
    )

    assert verification["verified"] is True
    assert verification["checked_file_count"] == 2
    assert verification["failed_file_count"] == 0


def test_modified_file_fails_verification(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    result = create_version(
        dataset,
        tmp_path / "releases",
    )

    changed = pd.DataFrame({
        "episode_index": [0, 0, 1, 1],
        "frame_index": [0, 1, 0, 1],
        "timestamp": [0.0, 0.1, 0.0, 0.1],
        "action": [5.0, 6.0, 7.0, 8.0],
    })

    changed.to_parquet(
        dataset / "processed" / "episodes.parquet",
        index=False,
    )

    verification = verify_dataset_version(
        dataset,
        result["manifest_path"],
    )

    assert verification["verified"] is False
    assert verification["failed_file_count"] >= 1


def test_missing_file_fails_verification(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    result = create_version(
        dataset,
        tmp_path / "releases",
    )

    (dataset / "meta" / "info.json").unlink()

    verification = verify_dataset_version(
        dataset,
        result["manifest_path"],
    )

    assert verification["verified"] is False
    assert any(
        failure["reason"] == "missing_file"
        for failure in verification["failures"]
    )


def test_tampered_manifest_is_rejected(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    result = create_version(
        dataset,
        tmp_path / "releases",
    )

    manifest_path = result["manifest_path"]

    manifest = json.loads(
        open(manifest_path, encoding="utf-8").read()
    )

    manifest["files"][0]["size_bytes"] += 100

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file)

    with pytest.raises(ValueError):
        verify_dataset_version(
            dataset,
            manifest_path,
        )


def test_missing_processed_directory_is_rejected(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    with pytest.raises(FileNotFoundError):
        create_version(
            dataset,
            tmp_path / "releases",
        )


def test_duplicate_episode_ids_across_files_are_rejected(tmp_path):
    dataset = tmp_path / "dataset"
    processed = dataset / "processed"
    processed.mkdir(parents=True)

    frame = pd.DataFrame({
        "episode_index": [0],
        "frame_index": [0],
        "timestamp": [0.0],
    })

    frame.to_parquet(
        processed / "first.parquet",
        index=False,
    )

    frame.to_parquet(
        processed / "second.parquet",
        index=False,
    )

    with pytest.raises(ValueError):
        create_version(
            dataset,
            tmp_path / "releases",
        )


def test_provenance_report_is_hashed(tmp_path):
    dataset = create_sample_dataset(tmp_path / "dataset")

    report = tmp_path / "filtering_report.json"
    report.write_text(
        '{"accepted": 2}',
        encoding="utf-8",
    )

    result = create_version(
        dataset,
        tmp_path / "releases",
        provenance=report,
    )

    manifest = json.loads(
        open(
            result["manifest_path"],
            encoding="utf-8",
        ).read()
    )

    assert (
        manifest["provenance"]["filtering_report_sha256"]
        is not None
    )
    assert (
        len(manifest["provenance"]["filtering_report_sha256"])
        == 64
    )
