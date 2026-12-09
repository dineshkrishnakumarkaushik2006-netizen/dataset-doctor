
import pytest

from dataset_doctor.scoring.quality import (
    calculate_episode_quality,
    get_quality_category,
    get_validator_weight,
    score_dataset,
)


def test_perfect_episode_score():
    result = calculate_episode_quality({
        "timestamps": False,
        "frame_indices": False,
        "state_numeric_values": False,
    })

    assert result["quality_score"] == 100.0
    assert result["quality_category"] == "excellent"
    assert result["detected_problem_count"] == 0


def test_timestamp_problem_reduces_score():
    result = calculate_episode_quality({
        "timestamps": True,
    })

    assert result["quality_score"] == 75.0
    assert result["quality_category"] == "acceptable"


def test_multiple_problems_reduce_score():
    result = calculate_episode_quality({
        "timestamps": True,
        "frame_indices": True,
        "state_numeric_values": True,
    })

    assert result["quality_score"] == 30.0
    assert result["quality_category"] == "rejected"
    assert result["detected_problem_count"] == 3


def test_score_never_goes_below_zero():
    result = calculate_episode_quality({
        "schema": True,
        "timestamps": True,
        "frame_indices": True,
        "state_numeric_values": True,
        "action_numeric_values": True,
        "video_integrity": True,
    })

    assert result["quality_score"] == 0.0


def test_validator_errors_require_manual_review():
    result = calculate_episode_quality(
        validator_findings={"timestamps": False},
        validator_errors=["state_discontinuities"],
    )

    assert result["quality_score"] == 100.0
    assert result["requires_manual_review"] is True
    assert result["validator_errors"] == [
        "state_discontinuities"
    ]


def test_quality_category_boundaries():
    assert get_quality_category(100) == "excellent"
    assert get_quality_category(90) == "excellent"
    assert get_quality_category(89.99) == "acceptable"
    assert get_quality_category(75) == "acceptable"
    assert get_quality_category(74.99) == "poor"
    assert get_quality_category(50) == "poor"
    assert get_quality_category(49.99) == "rejected"
    assert get_quality_category(0) == "rejected"


def test_validator_weights():
    assert get_validator_weight("timestamps") == 25
    assert get_validator_weight("frame_indices") == 25
    assert get_validator_weight("action_discontinuities") == 15
    assert get_validator_weight("unknown_validator") == 10


def test_dataset_summary():
    episodes = [
        {
            "quality_score": 95.0,
            "quality_category": "excellent",
            "requires_manual_review": False,
        },
        {
            "quality_score": 80.0,
            "quality_category": "acceptable",
            "requires_manual_review": False,
        },
        {
            "quality_score": 40.0,
            "quality_category": "rejected",
            "requires_manual_review": True,
        },
    ]

    summary = score_dataset(episodes)

    assert summary["total_episodes"] == 3
    assert summary["average_quality_score"] == pytest.approx(71.67)
    assert summary["category_counts"]["excellent"] == 1
    assert summary["category_counts"]["acceptable"] == 1
    assert summary["category_counts"]["rejected"] == 1
    assert summary["manual_review_count"] == 1


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError):
        score_dataset([])
