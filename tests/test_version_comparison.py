import json

import pytest

from dataset_doctor.release.comparison import compare_dataset_versions


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def make_manifest(
    version_id,
    files,
    episode_indices,
    total_rows,
):
    return {
        "manifest_schema_version": 1,
        "version_id": version_id,
        "hash_algorithm": "sha256",
        "created_at": "2026-12-09T00:00:00Z",
        "dataset": {
            "name": "pusht",
            "total_episodes": len(episode_indices),
            "total_rows": total_rows,
            "total_files": len(files),
            "episode_indices": episode_indices,
        },
        "provenance": {
            "filtering_report_sha256": "old-hash",
            "filtering_report_name": "filtering_report.json",
        },
        "files": files,
    }


def file_record(path, digest, episode_indices, row_count=10):
    return {
        "path": path,
        "sha256": digest,
        "size_bytes": 100,
        "type": "parquet",
        "row_count": row_count,
        "episode_indices": episode_indices,
    }


@pytest.fixture
def sample_manifests(tmp_path):
    old_manifest = make_manifest(
        "old-version",
        [
            file_record("processed/episode_0.parquet", "hash-a", [0]),
            file_record("processed/episode_1.parquet", "hash-b", [1]),
            file_record("processed/episode_2.parquet", "hash-c", [2]),
        ],
        [0, 1, 2],
        30,
    )

    new_manifest = make_manifest(
        "new-version",
        [
            file_record("processed/episode_0.parquet", "hash-a", [0]),
            file_record("processed/episode_1.parquet", "hash-b-updated", [1]),
            file_record("processed/episode_3.parquet", "hash-d", [3]),
        ],
        [0, 1, 3],
        30,
    )

    old_path = write_json(tmp_path / "old.json", old_manifest)
    new_path = write_json(tmp_path / "new.json", new_manifest)

    return old_path, new_path


def test_file_changes(sample_manifests):
    old_path, new_path = sample_manifests

    result = compare_dataset_versions(old_path, new_path)

    assert result["file_changes"]["added"] == [
        "processed/episode_3.parquet"
    ]
    assert result["file_changes"]["removed"] == [
        "processed/episode_2.parquet"
    ]
    assert result["file_changes"]["modified"] == [
        "processed/episode_1.parquet"
    ]
    assert result["file_changes"]["unchanged"] == [
        "processed/episode_0.parquet"
    ]


def test_episode_changes(sample_manifests):
    old_path, new_path = sample_manifests

    result = compare_dataset_versions(old_path, new_path)

    assert result["episode_changes"]["added"] == [3]
    assert result["episode_changes"]["removed"] == [2]
    assert result["episode_changes"]["modified"] == [1]
    assert result["episode_changes"]["unchanged"] == [0]


def test_dataset_size_differences(sample_manifests):
    old_path, new_path = sample_manifests

    result = compare_dataset_versions(old_path, new_path)

    assert result["dataset_changes"]["episodes"]["delta"] == 0
    assert result["dataset_changes"]["rows"]["delta"] == 0
    assert result["dataset_changes"]["files"]["delta"] == 0


def test_identical_versions(sample_manifests):
    old_path, _ = sample_manifests

    result = compare_dataset_versions(old_path, old_path)

    assert result["identical_version"] is True
    assert result["file_changes"]["counts"]["modified"] == 0
    assert result["episode_changes"]["counts"]["modified"] == 0


def test_quality_score_changes(tmp_path, sample_manifests):
    old_path, new_path = sample_manifests

    old_quality = write_json(
        tmp_path / "old_quality.json",
        {
            "episodes": [
                {"episode_index": 0, "quality_score": 95},
                {"episode_index": 1, "quality_score": 80},
            ]
        },
    )

    new_quality = write_json(
        tmp_path / "new_quality.json",
        {
            "episodes": [
                {"episode_index": 0, "quality_score": 95},
                {"episode_index": 1, "quality_score": 90},
            ]
        },
    )

    result = compare_dataset_versions(
        old_path,
        new_path,
        old_quality_report=old_quality,
        new_quality_report=new_quality,
    )

    assert result["quality_score_changes"]["changed_count"] == 1
    assert result["quality_score_changes"]["changes"][0] == {
        "episode_index": 1,
        "old": 80.0,
        "new": 90.0,
    }


def test_filtering_decision_changes(tmp_path, sample_manifests):
    old_path, new_path = sample_manifests

    old_filtering = write_json(
        tmp_path / "old_filtering.json",
        {
            "episodes": [
                {"episode_index": 0, "decision": "accepted"},
                {"episode_index": 1, "decision": "quarantined"},
            ]
        },
    )

    new_filtering = write_json(
        tmp_path / "new_filtering.json",
        {
            "episodes": [
                {"episode_index": 0, "decision": "accepted"},
                {"episode_index": 1, "decision": "accepted"},
            ]
        },
    )

    result = compare_dataset_versions(
        old_path,
        new_path,
        old_filtering_report=old_filtering,
        new_filtering_report=new_filtering,
    )

    assert result["filtering_decision_changes"]["changed_count"] == 1


def test_provenance_change(sample_manifests, tmp_path):
    old_path, new_path = sample_manifests

    new_data = json.loads(new_path.read_text(encoding="utf-8"))
    new_data["provenance"]["filtering_report_sha256"] = "new-hash"
    write_json(new_path, new_data)

    result = compare_dataset_versions(old_path, new_path)

    assert result["provenance"]["changed"] is True


def test_rejects_different_dataset_names(sample_manifests, tmp_path):
    old_path, new_path = sample_manifests

    new_data = json.loads(new_path.read_text(encoding="utf-8"))
    new_data["dataset"]["name"] = "another-dataset"
    write_json(new_path, new_data)

    with pytest.raises(ValueError, match="different datasets"):
        compare_dataset_versions(old_path, new_path)


def test_rejects_missing_manifest_fields(tmp_path):
    old_path = write_json(
        tmp_path / "invalid.json",
        {"version_id": "bad"},
    )

    with pytest.raises(ValueError, match="missing fields"):
        compare_dataset_versions(old_path, old_path)


def test_rejects_duplicate_file_paths(tmp_path):
    manifest = make_manifest(
        "duplicate-version",
        [
            file_record("processed/episode_0.parquet", "hash-a", [0]),
            file_record("processed/episode_0.parquet", "hash-b", [0]),
        ],
        [0],
        20,
    )

    path = write_json(tmp_path / "duplicate.json", manifest)

    with pytest.raises(ValueError, match="duplicate file path"):
        compare_dataset_versions(path, path)
