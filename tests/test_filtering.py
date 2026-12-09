
import json

import pandas as pd
import pytest

from dataset_doctor.scoring.filtering import (
    FilteringPolicy,
    classify_episode,
    classify_dataset,
)

from dataset_doctor.scoring.filter_pipeline import (
    run_filtering_pipeline,
)


def test_high_quality_episode_is_accepted():
    result = classify_episode({
        "episode_index": 0,
        "quality_score": 95,
        "manual_review_required": False,
    })

    assert result["accepted"] is True
    assert result["destination"] == "processed"


def test_low_quality_episode_is_quarantined():
    result = classify_episode({
        "episode_index": 1,
        "quality_score": 60,
    })

    assert result["accepted"] is False
    assert "quality_score_below_threshold" in result["reasons"]


def test_manual_review_episode_is_quarantined():
    result = classify_episode({
        "episode_index": 2,
        "quality_score": 95,
        "manual_review_required": True,
    })

    assert result["accepted"] is False
    assert "manual_review_required" in result["reasons"]


def test_custom_threshold():
    policy = FilteringPolicy(
        minimum_quality_score=90
    )

    result = classify_episode({
        "episode_index": 3,
        "quality_score": 85,
    }, policy)

    assert result["accepted"] is False


def test_duplicate_episode_ids_are_rejected():
    records = [
        {"episode_index": 0, "quality_score": 90},
        {"episode_index": 0, "quality_score": 80},
    ]

    with pytest.raises(ValueError):
        classify_dataset(records)


def test_invalid_quality_score_is_rejected():
    with pytest.raises(ValueError):
        classify_episode({
            "episode_index": 0,
            "quality_score": 120,
        })


def test_missing_quality_score_is_rejected():
    with pytest.raises(ValueError):
        classify_episode({
            "episode_index": 0,
        })


def test_pipeline_separates_episodes_and_preserves_rows(tmp_path):
    dataset = tmp_path / "raw"
    data_dir = dataset / "data" / "chunk-000"
    data_dir.mkdir(parents=True)

    metadata_dir = dataset / "meta"
    metadata_dir.mkdir()

    pd.DataFrame({
        "episode_index": [0, 0, 1, 1, 2, 2],
        "frame_index": [0, 1, 0, 1, 0, 1],
        "timestamp": [0.0, 0.1, 0.0, 0.1, 0.0, 0.1],
    }).to_parquet(
        data_dir / "file-000.parquet",
        index=False,
    )

    (metadata_dir / "info.json").write_text(
        '{"fps": 10}',
        encoding="utf-8",
    )

    quality_report = tmp_path / "quality.json"

    quality_report.write_text(
        json.dumps({
            "episodes": [
                {
                    "episode_index": 0,
                    "quality_score": 95,
                    "manual_review_required": False,
                },
                {
                    "episode_index": 1,
                    "quality_score": 60,
                    "manual_review_required": False,
                },
                {
                    "episode_index": 2,
                    "quality_score": 85,
                    "manual_review_required": True,
                },
            ]
        }),
        encoding="utf-8",
    )

    output = tmp_path / "filtered"

    report = run_filtering_pipeline(
        dataset_path=dataset,
        quality_report_path=quality_report,
        output_root=output,
    )

    assert report["summary"]["total_episodes"] == 3
    assert report["summary"]["processed_episodes"] == 1
    assert report["summary"]["quarantined_episodes"] == 2

    assert report["summary"]["original_rows"] == 6
    assert report["summary"]["processed_rows"] == 2
    assert report["summary"]["quarantined_rows"] == 4

    assert report["summary"]["row_conservation_passed"] is True
    assert report["summary"]["episode_conservation_passed"] is True

    processed = pd.read_parquet(
        output / "processed" / "episode_000000.parquet"
    )

    quarantined = pd.read_parquet(
        output / "quarantine" / "episode_000001.parquet"
    )

    assert set(processed["episode_index"]) == {0}
    assert set(quarantined["episode_index"]) == {1}

    assert (output / "meta" / "info.json").exists()


def test_pipeline_rejects_unmatched_episode_ids(tmp_path):
    dataset = tmp_path / "raw"
    data_dir = dataset / "data"
    data_dir.mkdir(parents=True)

    pd.DataFrame({
        "episode_index": [0],
        "frame_index": [0],
        "timestamp": [0.0],
    }).to_parquet(data_dir / "data.parquet")

    quality_report = tmp_path / "quality.json"
    quality_report.write_text(
        json.dumps({
            "episodes": [
                {"episode_index": 1, "quality_score": 90}
            ]
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        run_filtering_pipeline(
            dataset,
            quality_report,
            tmp_path / "output",
        )
