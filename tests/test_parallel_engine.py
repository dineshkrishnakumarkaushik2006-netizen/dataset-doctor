
import pandas as pd
import pytest

from dataset_doctor.analytics.parallel_engine import (
    analyze_with_parallel_duckdb,
)


def create_dataset(tmp_path):
    dataset = tmp_path / "dataset"
    processed = dataset / "processed"
    processed.mkdir(parents=True)

    for episode in range(3):
        frame = pd.DataFrame({
            "episode_index": [episode] * 5,
            "frame_index": [0, 1, 2, 3, 4],
            "timestamp": [
                0.0, 0.1, 0.2, 0.3, 0.4
            ],
            "observation.state": [
                [float(i), float(i)] for i in range(5)
            ],
            "action": [
                [float(i), float(i)] for i in range(5)
            ],
        })

        frame.to_parquet(
            processed / f"episode_{episode}.parquet",
            index=False,
        )

    return dataset


def test_parallel_processing_counts(tmp_path):
    dataset = create_dataset(tmp_path)

    result = analyze_with_parallel_duckdb(
        dataset,
        workers=2,
        batch_size=1,
    )

    assert result["file_count"] == 3
    assert result["total_rows"] == 15
    assert result["total_episodes"] == 3
    assert result["actual_workers"] == 2


def test_parallel_processing_with_one_worker(tmp_path):
    dataset = create_dataset(tmp_path)

    result = analyze_with_parallel_duckdb(
        dataset,
        workers=1,
        batch_size=2,
    )

    assert result["total_rows"] == 15
    assert result["total_episodes"] == 3
    assert result["batch_count"] == 2


def test_parallel_processing_rejects_zero_workers(tmp_path):
    dataset = create_dataset(tmp_path)

    with pytest.raises(ValueError):
        analyze_with_parallel_duckdb(
            dataset,
            workers=0,
        )


def test_parallel_processing_rejects_zero_batch_size(tmp_path):
    dataset = create_dataset(tmp_path)

    with pytest.raises(ValueError):
        analyze_with_parallel_duckdb(
            dataset,
            workers=2,
            batch_size=0,
        )


def test_parallel_processing_rejects_empty_dataset(tmp_path):
    dataset = tmp_path / "empty"
    dataset.mkdir()

    with pytest.raises(FileNotFoundError):
        analyze_with_parallel_duckdb(dataset)