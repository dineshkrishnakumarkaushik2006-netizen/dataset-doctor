
from dataset_doctor.fault_injection.calibration import (
    analyze_validator_attribution,
    build_validator_recommendations,
    contains_validator_error,
)


def test_validator_error_detection():
    assert contains_validator_error({"error": "invalid data"})
    assert contains_validator_error({"status": "error"})
    assert not contains_validator_error({"issues": ["duplicate timestamp"]})


def test_validator_attribution():
    episodes = [
        {
            "episode_index": 0,
            "ground_truth_fault": None,
            "validator_results": {},
            "validator_findings": {
                "action_discontinuities": True,
                "timestamps": False,
            },
        },
        {
            "episode_index": 1,
            "ground_truth_fault": "timestamp_jump",
            "validator_results": {},
            "validator_findings": {
                "action_discontinuities": False,
                "timestamps": True,
            },
        },
        {
            "episode_index": 2,
            "ground_truth_fault": None,
            "validator_results": {},
            "validator_findings": {
                "action_discontinuities": False,
                "timestamps": False,
            },
        },
    ]

    result = analyze_validator_attribution(episodes)

    assert result["dataset"]["clean_episodes"] == 2
    assert result["dataset"]["injected_episodes"] == 1

    assert result["validators"]["action_discontinuities"][
        "clean_episode_flags"
    ] == 1

    assert result["validators"]["timestamps"][
        "injected_episode_flags"
    ] == 1

    assert result["false_positive_episode_ids"] == [0]
    assert result["undetected_injected_episode_ids"] == []


def test_validator_errors_are_not_counted_as_findings():
    episodes = [
        {
            "episode_index": 0,
            "ground_truth_fault": None,
            "validator_results": {
                "state_discontinuities": {
                    "error": "frame indices must be increasing"
                }
            },
            "validator_findings": {
                "state_discontinuities": True,
            },
        }
    ]

    result = analyze_validator_attribution(episodes)

    stats = result["validators"]["state_discontinuities"]

    assert stats["validator_errors"] == 1
    assert stats["clean_episode_flags"] == 0


def test_recommendations_prioritize_false_positives():
    analysis = {
        "validators": {
            "action_discontinuities": {
                "clean_episode_flags": 10,
                "injected_detection_rate": 1.0,
            },
            "timestamps": {
                "clean_episode_flags": 0,
                "injected_detection_rate": 1.0,
            },
        }
    }

    recommendations = build_validator_recommendations(analysis)

    assert recommendations[0]["validator"] == "action_discontinuities"
    assert recommendations[0]["priority"] == "high"
