"""Explicit bridge to the historical MathVerifier for archival comparisons."""

from typing import Sequence, TypedDict


class Verdict(TypedDict):
    correct: bool
    status: str


def score_legacy(
    texts: Sequence[str], answers: Sequence[str], truncated: Sequence[bool]
) -> list[Verdict]:
    from rl_loop.rewards.math_verifier import MathVerifier

    with MathVerifier(parse_timeout=3, verify_timeout=5, workers=16) as verifier:
        results = verifier.reward_many(list(texts), list(answers), list(truncated))
    return [Verdict(correct=r.reward == 1.0, status=r.status) for r in results]
