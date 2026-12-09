
import json

import pandas as pd
import pytest

from dataset_doctor.release.gate import (
    build_release_candidate,
    decide_episode,
)


def test_valid_episode_is_accepted():
    record = {
        "episode_index": 10,
        "quality_score": 90,
        "validator_findings": {},
        "requires_manual_review": False,
    }

    result = decide_episode(record)

    assert result["accepted"] is True
    assert result["destination"] == "processed"


def test_score_below_threshold_is_quarantined():
    record = {
        "episode_index": 10,
        "quality_score": 74,
        "validator_findings": {},
    }

    result = decide_episode(record)

    assert result["accepted"] is False
    assert "below_minimum_quality_score" in result["reasons"]


def test_critical_timestamp_failure_overrides_score():
    record = {
        "episode_index": 10,
        "quality_score": 99,
        "validator_findings": {
            "timestamps": True,
        },
    }

    result = decide_episode(record)

    assert result["accepted"] is False
    assert "critical_validator:timestamps" in result["reasons"]


def test_manual_review_is_quarantined():
    record = {
        "episode_index": 10,
        "quality_score": 95,
        "validator_findings": {},
        "requires_manual_review": True,
    }

    result = decide_episode(record)

    assert result["accepted"] is False
    assert "manual_review_required" in result["reasons"]


def test_score_boundary_is_inclusive():
    record = {
        "episode_index": 10,
        "quality_score": 75,
        "validator_findings": {},
    }

    result = decide_episode(record)

    assert result["accepted"] is True


def test_release_candidate_conserves_rows_and_episodes(tmp_path):
    source = tmp_path / "source"
    data_dir = source / "data"
    data_dir.mkdir(parents=True)

    output = tmp_path / "release"

    dataframe = pd.DataFrame({
        "episode_index": [0, 0, 1, 1, 2, 2],
        "frame_index": [0, 1, 0, 1, 0, 1],
        "timestamp": [0.0, 0.1, 0.0, 0.1, 0.0, 0.1],
        "observation.state": [
            [1.0, 2.0],
            [2.0, 3.0],
            [1.0, 2.0],
            [2.0, 3.0],
            [1.0, 2.0],
            [2.0, 3.0],
        ],
        "action": [
            [1.0, 1.0],
            [2.0, 2.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ],
    })

    dataframe.to_parquet(
        data_dir / "file-000.parquet",
        index=False,
    )

    quality_report = tmp_path / "quality.json"

    report_data = {
        "episodes": [
            {
                "episode_index": 0,
                "quality_score": 95,
                "validator_findings": {},
                "requires_manual_review": False,
            },
            {
                "episode_index": 1,
                "quality_score": 99,
                "validator_findings": {
                    "timestamps": True,
                },
                "requires_manual_review": False,
            },
            {
                "episode_index": 2,
                "quality_score": 60,
                "validator_findings": {},
                "requires_manual_review": False,
            },
        ]
    }

    quality_report.write_text(
        json.dumps(report_data),
        encoding="utf-8",
    )

    result = build_release_candidate(
        dataset_path=source,
        quality_report_path=quality_report,
        output_path=output,
        minimum_score=75,
    )

    assert result["release_status"] == "PASS"

    assert result["summary"]["total_episodes"] == 3
    assert result["summary"]["accepted_episodes"] == 1
    assert result["summary"]["quarantined_episodes"] == 2

    assert result["summary"]["input_rows"] == 6
    assert result["summary"]["processed_rows"] == 2
    assert result["summary"]["quarantined_rows"] == 4

    assert (
        output / "processed" / "episode_000000.parquet"
    ).exists()

    assert (
        output / "quarantine" / "episode_000001.parquet"
    ).exists()

    assert (
        output / "quarantine" / "episode_000002.parquet"
    ).exists()


def test_dataset_quality_id_mismatch_is_rejected(tmp_path):
    source = tmp_path / "source"
    data_dir = source / "data"
    data_dir.mkdir(parents=True)

    pd.DataFrame({
        "episode_index": [0],
        "frame_index": [0],
    }).to_parquet(
        data_dir / "data.parquet",
        index=False,
    )

    quality_report = tmp_path / "quality.json"

    quality_report.write_text(
        json.dumps({
            "episodes": [
                {
                    "episode_index": 1,
                    "quality_score": 90,
                    "validator_findings": {},
                }
            ]
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="episode IDs do not match"):
        build_release_candidate(
            dataset_path=source,
            quality_report_path=quality_report,
            output_path=tmp_path / "release",
        )
