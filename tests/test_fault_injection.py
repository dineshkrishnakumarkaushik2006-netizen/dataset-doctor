
import numpy as np
import pandas as pd
import pytest

from dataset_doctor.fault_injection.injectors import (
    FAULT_PLAN,
    inject_fault,
    inject_fault_plan,
)


def make_dataset():
    rows = []

    for episode_index in range(6):
        for frame_index in range(30):
            rows.append({
                "episode_index": episode_index,
                "frame_index": frame_index,
                "timestamp": frame_index / 10.0,
                "observation.state": np.array([
                    float(frame_index),
                    float(frame_index + 1),
                ]),
                "action": np.array([
                    float(frame_index) * 0.1,
                    float(frame_index) * 0.2,
                ]),
            })

    return pd.DataFrame(rows)


def get_episode(dataframe, episode_index):
    return dataframe[
        dataframe["episode_index"] == episode_index
    ].sort_values("frame_index")


def test_timestamp_jump_is_injected():
    original = make_dataset()

    corrupted, truth = inject_fault(
        original,
        0,
        "timestamp_jump",
    )

    episode = get_episode(corrupted, 0)

    assert (
    episode["timestamp"].diff().dropna() < 0
).any()
    assert truth["fault_type"] == "timestamp_jump"


def test_dropped_frame_is_injected():
    original = make_dataset()

    corrupted, truth = inject_fault(
        original,
        1,
        "dropped_frame",
    )

    original_episode = get_episode(original, 1)
    corrupted_episode = get_episode(corrupted, 1)

    assert len(corrupted_episode) == len(original_episode) - 1

    assert truth["fault_type"] == "dropped_frame"


def test_frozen_sensor_is_injected():
    original = make_dataset()

    corrupted, truth = inject_fault(
        original,
        2,
        "frozen_sensor",
    )

    episode = get_episode(corrupted, 2)

    frozen_values = [
        np.asarray(value)
        for value in episode.iloc[15:]["observation.state"]
    ]

    for value in frozen_values[1:]:
        np.testing.assert_array_equal(
            value,
            frozen_values[0],
        )

    assert truth["fault_type"] == "frozen_sensor"


def test_action_spike_is_injected():
    original = make_dataset()

    corrupted, truth = inject_fault(
        original,
        3,
        "action_spike",
    )

    episode = get_episode(corrupted, 3)

    action_magnitudes = [
        np.linalg.norm(np.asarray(value))
        for value in episode["action"]
    ]

    assert max(action_magnitudes) > 100

    assert truth["fault_type"] == "action_spike"


def test_nan_corruption_is_injected():
    original = make_dataset()

    corrupted, truth = inject_fault(
        original,
        4,
        "nan_corruption",
    )

    episode = get_episode(corrupted, 4)

    assert any(
        np.isnan(np.asarray(value)).any()
        for value in episode["observation.state"]
    )

    assert truth["fault_type"] == "nan_corruption"


def test_duplicate_frame_is_injected():
    original = make_dataset()

    corrupted, truth = inject_fault(
        original,
        5,
        "duplicate_frame",
    )

    episode = get_episode(corrupted, 5)

    assert episode["frame_index"].duplicated().any()

    assert truth["fault_type"] == "duplicate_frame"


def test_original_dataframe_is_not_modified():
    original = make_dataset()

    original_copy = original.copy(deep=True)

    inject_fault(
        original,
        0,
        "timestamp_jump",
    )

    pd.testing.assert_frame_equal(
        original,
        original_copy,
    )


def test_fault_plan_injects_six_faults():
    original = make_dataset()

    corrupted, ground_truth = inject_fault_plan(original)

    assert len(ground_truth) == 6
    assert len(FAULT_PLAN) == 6

    assert {
        item["fault_type"]
        for item in ground_truth
    } == {
        item["fault_type"]
        for item in FAULT_PLAN
    }

    assert len(corrupted) == len(original) - 1


def test_unsupported_fault_is_rejected():
    original = make_dataset()

    with pytest.raises(ValueError):
        inject_fault(
            original,
            0,
            "unknown_fault",
        )
