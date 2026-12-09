
import pytest

from dataset_doctor.anomaly.isolation_forest import (
    FEATURE_NAMES,
    build_feature_matrix,
    detect_isolation_forest_anomalies,
)


def make_episode(index, unusual=False):
    features = {
        "frame_count": 100,
        "duration_seconds": 10.0,
        "state_step_p95": 0.1,
        "state_step_max": 0.2,
        "action_magnitude_p95": 0.5,
        "action_magnitude_max": 0.6,
        "action_change_p95": 0.1,
        "state_range_mean": 1.0,
        "state_range_max": 2.0,
    }

    if unusual:
        features["action_magnitude_max"] = 100.0
        features["state_step_max"] = 50.0

    return {
        "episode_index": index,
        **features,
    }


def test_build_feature_matrix():
    episodes = [
        make_episode(0),
        make_episode(1),
        make_episode(2),
    ]

    matrix, valid = build_feature_matrix(episodes)

    assert matrix.shape == (3, len(FEATURE_NAMES))
    assert len(valid) == 3



def test_excludes_extraction_errors():
    episodes = [
        make_episode(0),
        make_episode(1),
        make_episode(2),
        {
            "episode_index": 3,
            "extraction_error": "Invalid timestamps",
        },
    ]

    matrix, valid = build_feature_matrix(episodes)

    assert matrix.shape[0] == 3
    assert len(valid) == 3

    assert [
        episode["episode_index"] for episode in valid
    ] == [0, 1, 2]

def test_detects_unusual_episode():
    episodes = [
        make_episode(index)
        for index in range(19)
    ]

    episodes.append(make_episode(19, unusual=True))

    report = detect_isolation_forest_anomalies(
        episodes,
        contamination=0.05,
        n_estimators=200,
        random_state=42,
    )

    assert report["episodes_analyzed"] == 20
    assert report["anomalous_episode_count"] >= 1

    unusual = [
        item for item in report["episodes"]
        if item["episode_index"] == 19
    ][0]

    assert unusual["status"] == "suspicious"


def test_rejects_invalid_contamination():
    episodes = [
        make_episode(index)
        for index in range(5)
    ]

    with pytest.raises(ValueError):
        detect_isolation_forest_anomalies(
            episodes,
            contamination=0,
        )


def test_rejects_too_few_episodes():
    episodes = [
        make_episode(0),
        make_episode(1),
    ]

    with pytest.raises(ValueError):
        detect_isolation_forest_anomalies(episodes)


def test_model_results_are_reproducible():
    episodes = [
        make_episode(index)
        for index in range(20)
    ]

    first = detect_isolation_forest_anomalies(
        episodes,
        random_state=42,
    )

    second = detect_isolation_forest_anomalies(
        episodes,
        random_state=42,
    )

    first_scores = [
        item["anomaly_score"] for item in first["episodes"]
    ]

    second_scores = [
        item["anomaly_score"] for item in second["episodes"]
    ]

    assert first_scores == second_scores
