
import pytest

from dataset_doctor.anomaly.statistical import (
    detect_statistical_anomalies,
    robust_z_scores,
)


def test_robust_z_scores_detects_outlier():
    scores = robust_z_scores([10, 11, 10, 12, 11, 100])

    assert len(scores) == 6
    assert scores[-1] > 3.5


def test_robust_z_scores_handles_constant_values():
    scores = robust_z_scores([5, 5, 5, 5, 5])

    assert all(score == 0 for score in scores)


def test_robust_z_scores_handles_zero_mad():
    scores = robust_z_scores([1, 1, 1, 1, 10])

    assert scores[-1] > 3.5


def test_detects_unusual_episode():
    base = {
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

    episodes = []

    for index in range(9):
        episodes.append({
            **base,
            "episode_index": index,
        })

    episodes.append({
        **base,
        "episode_index": 9,
        "action_magnitude_max": 100.0,
    })

    report = detect_statistical_anomalies(episodes)

    assert report["episodes_analyzed"] == 10
    assert report["anomalous_episode_count"] == 1

    unusual = [
        item for item in report["episodes"]
        if item["episode_index"] == 9
    ][0]

    assert unusual["status"] == "suspicious"
    assert any(
        finding["feature"] == "action_magnitude_max"
        for finding in unusual["findings"]
    )


def test_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        detect_statistical_anomalies([], threshold=0)
