
import json

import numpy as np
import pandas as pd

from dataset_doctor.training.behavior_cloning import (
    load_episode_arrays,
    prepare_episode_splits,
    split_episode_ids,
    train_behavior_cloning,
)


def create_test_dataset(tmp_path):
    dataset = tmp_path / "pusht"
    processed = dataset / "processed"
    processed.mkdir(parents=True)

    for episode in range(6):
        rows = []

        for frame in range(12):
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
            processed / f"episode_{episode}.parquet",
            index=False,
        )

    return dataset


def test_episode_split_has_no_leakage():
    splits = split_episode_ids(
        list(range(20)),
        seed=42,
    )

    train = set(splits["train"])
    validation = set(splits["validation"])
    test = set(splits["test"])

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)

    assert train | validation | test == set(range(20))


def test_episode_split_is_deterministic():
    first = split_episode_ids(
        list(range(20)),
        seed=42,
    )

    second = split_episode_ids(
        list(range(20)),
        seed=42,
    )

    assert first == second


def test_episode_split_rejects_too_few_episodes():
    import pytest

    with pytest.raises(ValueError):
        split_episode_ids([1, 2])


def test_load_episode_arrays(tmp_path):
    dataset = create_test_dataset(tmp_path)

    episodes = load_episode_arrays(dataset)

    assert len(episodes) == 6
    assert episodes[0][0].shape == (12, 2)
    assert episodes[0][1].shape == (12, 2)


def test_prepare_splits_preserves_episode_boundaries(tmp_path):
    dataset = create_test_dataset(tmp_path)

    episodes = load_episode_arrays(dataset)
    splits = prepare_episode_splits(episodes, seed=42)

    train_ids = set(splits["train"]["episode_ids"])
    validation_ids = set(splits["validation"]["episode_ids"])
    test_ids = set(splits["test"]["episode_ids"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)


def test_behavior_cloning_training_creates_artifacts(tmp_path):
    dataset = create_test_dataset(tmp_path)
    output_dir = tmp_path / "training_output"

    report = train_behavior_cloning(
        dataset_path=dataset,
        output_dir=output_dir,
        epochs=3,
        patience=2,
        seed=42,
    )

    assert (output_dir / "pusht_bc_policy.joblib").exists()
    assert (output_dir / "metrics.json").exists()

    assert report["state_dimension"] == 2
    assert report["action_dimension"] == 2

    assert report["test_metrics"]["behavior_cloning"]["mse"] >= 0
    assert report["test_metrics"]["mean_action_baseline"]["mse"] >= 0

    with (output_dir / "metrics.json").open() as file:
        saved_report = json.load(file)

    assert saved_report["experiment"] == (
        "PushT low-dimensional behavior cloning"
    )
