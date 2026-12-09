
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FilteringPolicy:
    minimum_quality_score: float = 75.0
    quarantine_manual_review: bool = True


def _get_score(record: dict[str, Any]) -> float:
    value = record.get(
        "quality_score",
        record.get("score"),
    )

    if value is None:
        raise ValueError(
            f"Episode {record.get('episode_index')} "
            "has no quality score"
        )

    score = float(value)

    if not 0.0 <= score <= 100.0:
        raise ValueError(
            f"Invalid quality score: {score}"
        )

    return score


def _requires_manual_review(
    record: dict[str, Any],
) -> bool:
    return bool(
        record.get(
            "manual_review_required",
            record.get("requires_manual_review", False),
        )
    )


def classify_episode(
    record: dict[str, Any],
    policy: FilteringPolicy | None = None,
) -> dict[str, Any]:

    policy = policy or FilteringPolicy()

    episode_index = int(record["episode_index"])
    score = _get_score(record)
    manual_review = _requires_manual_review(record)

    reasons = []

    if score < policy.minimum_quality_score:
        reasons.append(
            "quality_score_below_threshold"
        )

    if manual_review and policy.quarantine_manual_review:
        reasons.append(
            "manual_review_required"
        )

    accepted = len(reasons) == 0

    return {
        "episode_index": episode_index,
        "quality_score": score,
        "accepted": accepted,
        "destination": (
            "processed" if accepted else "quarantine"
        ),
        "reasons": reasons,
        "manual_review_required": manual_review,
    }


def classify_dataset(
    episode_records: list[dict[str, Any]],
    policy: FilteringPolicy | None = None,
) -> list[dict[str, Any]]:

    seen = set()
    decisions = []

    for record in episode_records:
        episode_index = int(record["episode_index"])

        if episode_index in seen:
            raise ValueError(
                f"Duplicate episode index: {episode_index}"
            )

        seen.add(episode_index)

        decisions.append(
            classify_episode(record, policy)
        )

    return sorted(
        decisions,
        key=lambda item: item["episode_index"],
    )
