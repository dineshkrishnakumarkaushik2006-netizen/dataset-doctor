
import numpy as np
import pytest

from dataset_doctor.anomaly.isolation_forest import FEATURE_NAMES
from dataset_doctor.anomaly.multimodal import (
    VIDEO_FEATURE_NAMES,
    MULTIMODAL_FEATURE_NAMES,
)
from dataset_doctor.anomaly.explainability import (
    calculate_robust_deviations,
    explain_multimodal_anomalies,
)


def make_episode(episode_index, offset=0.0):
    episode = {
        "episode_index": episode_index,
    }

    for name in FEATURE_NAMES:
        episode[name] = 10.0 + offset

    for name in VIDEO_FEATURE_NAMES:
        episode[name] = 5.0 + offset

    return episode


def make_model_report(episodes):
    return {
        "episodes": [
            {
                "episode_index": int(item["episode_index"]),
                "status": (
                    "suspicious"
                    if item["episode_index"] == 4
                    else "normal"
                ),
                "anomaly_score": (
                    0.9
                    if item["episode_index"] == 4
                    else 0.1
                ),
            }
            for item in episodes
        ],
        "extraction_errors": [],
    }


def test_robust_deviations_detect_outlier():
    matrix = np.array([
        [10.0, 20.0],
        [10.1, 20.1],
        [9.9, 19.9],
        [10.0, 20.0],
        [100.0, 20.0],
    ])

    result = calculate_robust_deviations(matrix)

    assert result["absolute_scores"].shape == matrix.shape

    assert (
        result["absolute_scores"][4, 0]
        >
        result["absolute_scores"][0, 0]
    )


def test_robust_deviations_reject_non_matrix():
    with pytest.raises(ValueError):
        calculate_robust_deviations(
            np.array([1.0, 2.0, 3.0])
        )


def test_robust_deviations_reject_nonfinite_values():
    matrix = np.array([
        [1.0, 2.0],
        [3.0, np.nan],
    ])

    with pytest.raises(ValueError):
        calculate_robust_deviations(matrix)


def test_explain_multimodal_anomalies():
    episodes = [
        make_episode(0, 0.0),
        make_episode(1, 0.1),
        make_episode(2, -0.1),
        make_episode(3, 0.05),
        make_episode(4, 100.0),
    ]

    model_report = make_model_report(episodes)

    report = explain_multimodal_anomalies(
        episodes,
        model_report,
        top_k=5,
    )

    assert report["episode_count"] == 5
    assert report["suspicious_episode_count"] == 1

    assert len(report["episodes"]) == 5

    suspicious = [
        item
        for item in report["episodes"]
        if item["model_status"] == "suspicious"
    ]

    assert len(suspicious) == 1

    assert len(
        suspicious[0]["top_unusual_features"]
    ) == 5

    assert suspicious[0]["strongest_deviation_group"] in {
        "robot",
        "video",
        "both",
    }


def test_explanation_has_all_feature_groups():
    episodes = [
        make_episode(0, 0.0),
        make_episode(1, 0.1),
        make_episode(2, -0.1),
        make_episode(3, 0.05),
    ]

    report = explain_multimodal_anomalies(
        episodes,
        make_model_report(episodes),
    )

    assert report["feature_count"] == len(
        MULTIMODAL_FEATURE_NAMES
    )

    episode = report["episodes"][0]

    assert "robot_deviation_score" in episode
    assert "video_deviation_score" in episode
    assert "strongest_deviation_group" in episode


def test_explainability_requires_three_valid_episodes():
    episodes = [
        make_episode(0),
        make_episode(1),
    ]

    with pytest.raises(ValueError):
        explain_multimodal_anomalies(
            episodes,
            make_model_report(episodes),
        )


def test_invalid_top_k_is_rejected():
    episodes = [
        make_episode(0),
        make_episode(1),
        make_episode(2),
    ]

    with pytest.raises(ValueError):
        explain_multimodal_anomalies(
            episodes,
            make_model_report(episodes),
            top_k=0,
        )
