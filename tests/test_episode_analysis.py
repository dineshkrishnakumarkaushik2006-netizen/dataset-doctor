
import numpy as np
import pandas as pd

from scripts.analyze_episodes import analyze_episodes


def make_sample_data():
    return pd.DataFrame({
        "episode_index": [0, 0, 0, 1, 1],
        "frame_index": [0, 1, 2, 0, 1],
        "timestamp": [0.0, 0.1, 0.2, 0.0, 0.1],
        "observation.state": [
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
            [4.0, 5.0],
            [5.0, 6.0],
        ],
        "action": [
            [0.0, 1.0],
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
            [4.0, 5.0],
        ],
    })


def test_episode_count_and_lengths():
    result = analyze_episodes(make_sample_data(), expected_fps=10)

    assert result["episodes"] == 2
    assert result["shortest_episode"] == 2
    assert result["longest_episode"] == 3
    assert result["rows"] == 5


def test_timestamp_frequency():
    result = analyze_episodes(make_sample_data(), expected_fps=10)

    assert np.isclose(result["estimated_fps"], 10.0)
    assert result["irregular_timestamp_intervals"] == 0


def test_clean_frame_indices():
    result = analyze_episodes(make_sample_data(), expected_fps=10)

    assert result["duplicate_frame_rows"] == 0
    assert result["nonconsecutive_frame_transitions"] == 0
    assert result["nonmonotonic_timestamp_transitions"] == 0


def test_missing_values():
    dataframe = make_sample_data()
    dataframe.at[0, "observation.state"] = [np.nan, 2.0]

    result = analyze_episodes(dataframe, expected_fps=10)

    assert result["state_nan_values"] == 1
