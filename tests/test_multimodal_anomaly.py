
import pytest

from dataset_doctor.anomaly.isolation_forest import FEATURE_NAMES
from dataset_doctor.anomaly.multimodal import (
    VIDEO_FEATURE_NAMES,
    build_multimodal_matrix,
    detect_multimodal_anomalies,
)


def make_episode(index, unusual=False):
    robot = {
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

    video = {
        "video_frame_count": 100,
        "video_brightness_mean": 120.0,
        "video_brightness_std": 20.0,
        "video_contrast_mean": 30.0,
        "video_frame_change_mean": 5.0,
        "video_frozen_frame_ratio": 0.02,
    }

    if unusual:
        video["video_frozen_frame_ratio"] = 1.0
        robot["action_magnitude_max"] = 100.0

    return {
        "episode_index": index,
        **robot,
        **video,
    }


def test_build_multimodal_matrix():
    episodes = [
        make_episode(0),
        make_episode(1),
        make_episode(2),
    ]

    matrix, valid = build_multimodal_matrix(episodes)

    assert matrix.shape == (
        3,
        len(FEATURE_NAMES) + len(VIDEO_FEATURE_NAMES),
    )
    assert len(valid) == 3


def test_excludes_extraction_errors():
    episodes = [
        make_episode(0),
        make_episode(1),
        make_episode(2),
        {
            "episode_index": 3,
            "extraction_error": "Video could not be decoded",
        },
    ]

    matrix, valid = build_multimodal_matrix(episodes)

    assert matrix.shape[0] == 3
    assert len(valid) == 3


def test_detects_unusual_multimodal_episode():
    episodes = [
        make_episode(index)
        for index in range(19)
    ]

    episodes.append(make_episode(19, unusual=True))

    report = detect_multimodal_anomalies(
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
        detect_multimodal_anomalies(
            episodes,
            contamination=0,
        )


def test_rejects_too_few_valid_episodes():
    episodes = [
        make_episode(0),
        make_episode(1),
    ]

    with pytest.raises(ValueError):
        detect_multimodal_anomalies(episodes)


def test_video_feature_names_are_defined():
    assert len(VIDEO_FEATURE_NAMES) == 5
    assert "video_frozen_frame_ratio" in VIDEO_FEATURE_NAMES
