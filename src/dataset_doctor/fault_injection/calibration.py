
from __future__ import annotations

from collections import defaultdict
from typing import Any


def contains_validator_error(value: Any) -> bool:
    """
    Return True when a validator result represents an execution error,
    rather than a normal validation finding.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).lower()

            if normalized in {"error", "exception"} and item:
                return True

            if normalized in {"status", "state"}:
                if str(item).lower() in {"error", "failed", "exception"}:
                    return True

            if contains_validator_error(item):
                return True

    elif isinstance(value, list):
        return any(contains_validator_error(item) for item in value)

    return False


def analyze_validator_attribution(
    episode_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Analyze which validators flag clean and fault-injected episodes.

    Each episode record must contain:
      episode_index
      ground_truth_fault: fault name or None
      validator_results: {validator_name: result}
      validator_findings: {validator_name: bool}
    """

    validator_stats = defaultdict(
        lambda: {
            "clean_episode_flags": 0,
            "injected_episode_flags": 0,
            "validator_errors": 0,
            "clean_episodes": [],
            "injected_episodes": [],
        }
    )

    clean_episode_count = 0
    injected_episode_count = 0
    clean_flagged_episodes = set()
    injected_detected_episodes = set()

    for episode in episode_results:
        episode_id = int(episode["episode_index"])
        fault = episode.get("ground_truth_fault")

        is_injected = fault is not None

        if is_injected:
            injected_episode_count += 1
        else:
            clean_episode_count += 1

        findings = episode.get("validator_findings", {})

        for validator_name, flagged in findings.items():
            result = episode.get("validator_results", {}).get(
                validator_name
            )

            stats = validator_stats[validator_name]

            if contains_validator_error(result):
                stats["validator_errors"] += 1
                continue

            if not flagged:
                continue

            if is_injected:
                stats["injected_episode_flags"] += 1
                stats["injected_episodes"].append(episode_id)
                injected_detected_episodes.add(episode_id)
            else:
                stats["clean_episode_flags"] += 1
                stats["clean_episodes"].append(episode_id)
                clean_flagged_episodes.add(episode_id)

    validator_report = {}

    for name, stats in sorted(validator_stats.items()):
        clean_flags = stats["clean_episode_flags"]
        injected_flags = stats["injected_episode_flags"]

        validator_report[name] = {
            **stats,
            "clean_flag_rate": (
                clean_flags / clean_episode_count
                if clean_episode_count else 0.0
            ),
            "injected_detection_rate": (
                injected_flags / injected_episode_count
                if injected_episode_count else 0.0
            ),
        }

    return {
        "dataset": {
            "total_episodes": clean_episode_count + injected_episode_count,
            "clean_episodes": clean_episode_count,
            "injected_episodes": injected_episode_count,
        },
        "overall": {
            "clean_episodes_flagged": len(clean_flagged_episodes),
            "injected_episodes_detected": len(injected_detected_episodes),
            "clean_episode_flag_rate": (
                len(clean_flagged_episodes) / clean_episode_count
                if clean_episode_count else 0.0
            ),
            "injected_episode_detection_rate": (
                len(injected_detected_episodes) / injected_episode_count
                if injected_episode_count else 0.0
            ),
        },
        "validators": validator_report,
        "false_positive_episode_ids": sorted(clean_flagged_episodes),
        "undetected_injected_episode_ids": sorted(
            set(
                episode["episode_index"]
                for episode in episode_results
                if episode.get("ground_truth_fault") is not None
            ) - injected_detected_episodes
        ),
    }


def build_validator_recommendations(
    validator_report: dict[str, Any],
) -> list[dict[str, str]]:
    """
    Produce investigation priorities. These are recommendations,
    not automatic threshold changes.
    """
    recommendations = []

    validators = validator_report.get("validators", {})

    for name, stats in validators.items():
        false_positive_count = stats["clean_episode_flags"]
        injected_detection_rate = stats["injected_detection_rate"]

        if false_positive_count > 0 and injected_detection_rate > 0:
            priority = "high"
            action = (
                "Inspect flagged clean episodes and injected examples. "
                "Check whether the validator is too sensitive."
            )
        elif false_positive_count > 0:
            priority = "high"
            action = (
                "Investigate clean-episode flags and verify that the "
                "validator is measuring the intended signal."
            )
        elif injected_detection_rate == 0:
            priority = "medium"
            action = (
                "Check whether this validator is expected to detect "
                "the injected fault types."
            )
        else:
            priority = "low"
            action = "Keep the current behavior under observation."

        recommendations.append({
            "validator": name,
            "priority": priority,
            "recommendation": action,
        })

    recommendations.sort(
        key=lambda item: (
            {"high": 0, "medium": 1, "low": 2}[item["priority"]],
            item["validator"],
        )
    )

    return recommendations
