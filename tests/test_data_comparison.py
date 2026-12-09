
import json

import numpy as np
import pandas as pd

from dataset_doctor.training.data_comparison import (
    train_raw_filtered_comparison,
)


def create_dataset(root, episode_ids):
    root.mkdir(parents=True, exist_ok=True)

    for episode in episode_ids:
        rows = []

        for frame in range(15):
            state = [
                float(episode + frame * 0.1),
                float(episode * 0.5 + frame * 0.2),
            ]

            action = [
                state[0] * 0.5 + 1.0,
                state[1] * 0.3 - 0.5,
            ]

            rows.append({
                "episode_index": episode,
                "frame_index": frame,
                "timestamp": frame * 0.1,
                "observation.state": state,
                "action": action,
            })

        pd.DataFrame(rows).to_parquet(
            root / f"episode_{episode}.parquet",
            index=False,
        )


def test_raw_filtered_comparison_uses_same_test_episodes(tmp_path):
    raw_path = tmp_path / "raw"
    filtered_path = tmp_path / "filtered"

    # Episodes 6 and 7 represent quarantined raw episodes.
    create_dataset(raw_path, range(8))
    create_dataset(filtered_path, range(6))

    output_path = tmp_path / "comparison"

    report = train_raw_filtered_comparison(
        raw_dataset_path=raw_path,
        filtered_dataset_path=filtered_path,
        output_dir=output_path,
        epochs=3,
        patience=2,
        seed=42,
    )

    splits = report["splits"]

    assert set(splits["validation_episode_ids"]).isdisjoint(
        splits["test_episode_ids"]
    )

    assert set(splits["train_common_episode_ids"]).isdisjoint(
        splits["test_episode_ids"]
    )

    assert set(splits["raw_training_episode_ids"]) == (
        set(splits["train_common_episode_ids"]) | {6, 7}
    )

    assert set(splits["filtered_training_episode_ids"]) == (
        set(splits["train_common_episode_ids"])
    )

    assert report["episode_accounting"][
        "raw_only_quarantined_episode_count"
    ] == 2

    assert (
        report["raw_policy"]["test_metrics"]["mse"] >= 0
    )

    assert (
        report["filtered_policy"]["test_metrics"]["mse"] >= 0
    )


def test_comparison_saves_both_policies_and_report(tmp_path):
    raw_path = tmp_path / "raw"
    filtered_path = tmp_path / "filtered"
    output_path = tmp_path / "output"

    create_dataset(raw_path, range(6))
    create_dataset(filtered_path, range(6))

    train_raw_filtered_comparison(
        raw_dataset_path=raw_path,
        filtered_dataset_path=filtered_path,
        output_dir=output_path,
        epochs=2,
        patience=1,
        seed=42,
    )

    assert (output_path / "raw_policy.joblib").exists()
    assert (output_path / "filtered_policy.joblib").exists()
    assert (output_path / "comparison_report.json").exists()

    with (output_path / "comparison_report.json").open() as file:
        report = json.load(file)

    assert report["comparison"]["lower_test_mse"] in (
        "raw",
        "filtered",
        "equal",
    )


def test_identical_datasets_have_no_quarantined_episodes(tmp_path):
    raw_path = tmp_path / "raw"
    filtered_path = tmp_path / "filtered"
    output_path = tmp_path / "output"

    create_dataset(raw_path, range(6))
    create_dataset(filtered_path, range(6))

    report = train_raw_filtered_comparison(
        raw_dataset_path=raw_path,
        filtered_dataset_path=filtered_path,
        output_dir=output_path,
        epochs=2,
        patience=1,
        seed=42,
    )

    accounting = report["episode_accounting"]

    assert accounting["raw_only_quarantined_episode_count"] == 0
    assert accounting["accepted_episodes_identical_count"] == 6
    assert accounting["accepted_episodes_changed_count"] == 0


def test_filtered_episode_missing_from_raw_is_rejected(tmp_path):
    import pytest

    raw_path = tmp_path / "raw"
    filtered_path = tmp_path / "filtered"

    create_dataset(raw_path, range(5))
    create_dataset(filtered_path, range(1, 6))

    with pytest.raises(ValueError):
        train_raw_filtered_comparison(
            raw_dataset_path=raw_path,
            filtered_dataset_path=filtered_path,
            output_dir=tmp_path / "output",
            epochs=2,
            patience=1,
        )
