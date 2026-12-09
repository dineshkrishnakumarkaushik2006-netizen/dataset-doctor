
import pandas as pd
import pytest

from dataset_doctor.analytics.duckdb_engine import (
    analyze_with_duckdb,
    analyze_with_pandas,
    discover_parquet_files,
)


@pytest.fixture
def sample_parquet(tmp_path):
    data = pd.DataFrame({
        "episode_index": [0, 0, 0, 0, 1, 1, 1],
        "frame_index": [0, 1, 3, 4, 0, 1, 2],
        "timestamp": [
            0.0,
            0.1,
            0.1,
            0.05,
            0.0,
            0.1,
            0.2,
        ],
    })

    path = tmp_path / "sample.parquet"
    data.to_parquet(path, index=False)

    return path


def test_duckdb_episode_count(sample_parquet):
    result = analyze_with_duckdb([sample_parquet])

    assert result["total_episodes"] == 2
    assert result["total_rows"] == 7


def test_duckdb_detects_missing_frames(sample_parquet):
    result = analyze_with_duckdb([sample_parquet])

    episode_zero = result["episodes"][0]

    assert episode_zero["missing_frame_estimate"] == 1


def test_duckdb_detects_timestamp_anomalies(sample_parquet):
    result = analyze_with_duckdb([sample_parquet])

    episode_zero = result["episodes"][0]

    assert episode_zero["duplicate_timestamp_count"] == 1
    assert episode_zero["backward_timestamp_count"] == 1


def test_pandas_and_duckdb_match(sample_parquet):
    duckdb_result = analyze_with_duckdb([sample_parquet])
    pandas_result = analyze_with_pandas([sample_parquet])

    assert duckdb_result["total_rows"] == pandas_result["total_rows"]
    assert duckdb_result["total_episodes"] == pandas_result["total_episodes"]
    assert duckdb_result["summary"] == pandas_result["summary"]


def test_discover_parquet_files(sample_parquet):
    files = discover_parquet_files(sample_parquet.parent)

    assert len(files) == 1
    assert files[0].name == "sample.parquet"


def test_empty_file_list_rejected():
    with pytest.raises(ValueError, match="At least one"):
        analyze_with_duckdb([])


def test_missing_dataset_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_parquet_files(tmp_path / "missing")


def test_missing_required_columns_rejected(tmp_path):
    path = tmp_path / "invalid.parquet"

    pd.DataFrame({
        "episode_index": [0],
        "timestamp": [0.0],
    }).to_parquet(path, index=False)

    with pytest.raises(ValueError, match="frame_index"):
        analyze_with_duckdb([path])

    with pytest.raises(ValueError, match="frame_index"):
        analyze_with_pandas([path])
