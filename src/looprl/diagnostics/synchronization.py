"""Build an ordered score timeline from the synchronous GRPO audit log."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoredSnapshot:
    published_version: int
    scored_tokens: int
    mean: float
    p99: float
    max: float
    ratio_mean: float


@dataclass(frozen=True)
class SynchronizationReport:
    scored_versions: tuple[ScoredSnapshot, ...]
    final_published_version: int


def summarize_synchronization(
    events: Iterable[Mapping[str, object]], *, audit_stride: int = 1
) -> SynchronizationReport:
    """Check every version and require score audits at step 1 and each stride boundary."""
    if type(audit_stride) is not int or audit_stride < 1:
        raise ValueError("audit_stride must be a positive integer")
    version = -1
    scores = []
    state = "initial"
    for event in events:
        kind, step = event.get("event"), event.get("step")
        if kind == "weights_synced":
            if state not in ("initial", "updated") or step != version + 1:
                raise ValueError(f"Unexpected publication event {event}")
            version += 1
            state = "published"
        elif kind == "before_update":
            if (
                state != "published"
                or step != version + 1
                or event.get("weight_version") != version
            ):
                raise ValueError(f"Stale or unexpected snapshot score {event}")
            tokens = event.get("scored_tokens")
            numbers = tuple(event.get(key) for key in ("mean", "p99", "max", "ratio_mean"))
            if type(tokens) is not int or tokens <= 0:
                raise ValueError(f"Missing scored tokens for version {version}")
            update = version + 1
            if update == 1 or update % audit_stride == 0 or any(x is not None for x in numbers):
                if any(
                    not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                    for value in numbers
                ):
                    raise ValueError(f"Missing or invalid score statistics for version {version}")
                scores.append(ScoredSnapshot(version, tokens, *numbers))
            state = "scored"
        elif kind == "actor_updated":
            if state != "scored" or step != version + 1:
                raise ValueError(f"Actor update without a current score audit {event}")
            state = "updated"
    if state != "published" or not scores:
        raise ValueError("Expected at least one scored update and a final publication")
    return SynchronizationReport(tuple(scores), version)
