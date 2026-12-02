"""Reference policies and traces for sequence-level recurrent execution."""

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Callable, Literal, Protocol, TypeVar

Phase = Literal["train", "inference"]
State = TypeVar("State")


@dataclass(frozen=True)
class LoopContext:
    phase: Phase
    sequence_id: str
    completed_passes: int
    state_delta: float | None


@dataclass(frozen=True)
class LoopDecision:
    repeat: bool
    log_prob: float | None = None
    forced: bool = False

    def __post_init__(self) -> None:
        if self.log_prob is not None and (not math.isfinite(self.log_prob) or self.log_prob > 0):
            raise ValueError("A decision log-probability must be finite and at most zero")
        if self.forced and self.log_prob is not None:
            raise ValueError("A mandatory boundary is excluded from the policy likelihood")


class LoopPolicy(Protocol):
    @property
    def max_passes(self) -> int: ...

    def decide(self, context: LoopContext) -> LoopDecision: ...


def _depth_bounds(minimum: int, maximum: int) -> None:
    if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum:
        raise ValueError("Require integer depths with 1 <= min_passes <= max_passes")


@dataclass(frozen=True)
class FixedDepth:
    max_passes: int

    def __post_init__(self) -> None:
        _depth_bounds(self.max_passes, self.max_passes)

    def decide(self, context: LoopContext) -> LoopDecision:
        return LoopDecision(context.completed_passes < self.max_passes, forced=True)


@dataclass(frozen=True)
class RandomDepth:
    min_passes: int
    max_passes: int
    seed: int

    def __post_init__(self) -> None:
        _depth_bounds(self.min_passes, self.max_passes)

    def decide(self, context: LoopContext) -> LoopDecision:
        done = context.completed_passes
        if done < self.min_passes:
            return LoopDecision(True, forced=True)
        if done >= self.max_passes:
            return LoopDecision(False, forced=True)
        payload = json.dumps((self.seed, context.phase, context.sequence_id), ensure_ascii=False)
        seed = int.from_bytes(hashlib.sha256(payload.encode()).digest(), "big")
        depth = random.Random(seed).randint(self.min_passes, self.max_passes)
        repeat = done < depth
        stop_prob = 1 / (self.max_passes - done + 1)
        return LoopDecision(repeat, math.log1p(-stop_prob) if repeat else math.log(stop_prob))


@dataclass(frozen=True)
class ConvergenceDepth:
    min_passes: int
    max_passes: int
    tolerance: float

    def __post_init__(self) -> None:
        _depth_bounds(self.min_passes, self.max_passes)
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Convergence tolerance must be finite and nonnegative")

    def decide(self, context: LoopContext) -> LoopDecision:
        if context.completed_passes < self.min_passes:
            return LoopDecision(True, forced=True)
        if context.completed_passes >= self.max_passes:
            return LoopDecision(False, forced=True)
        if context.state_delta is None:
            raise ValueError("Convergence policy requires a measured state delta")
        return LoopDecision(context.state_delta > self.tolerance, forced=True)


@dataclass(frozen=True)
class LoopTrace:
    phase: Phase
    sequence_id: str
    decisions: tuple[LoopDecision, ...]

    def __post_init__(self) -> None:
        if not self.sequence_id or self.phase not in ("train", "inference"):
            raise ValueError("A loop trace needs a valid sequence ID and phase")
        if (
            not self.decisions
            or self.decisions[-1].repeat
            or any(not action.repeat for action in self.decisions[:-1])
        ):
            raise ValueError("A complete trace ends with its only exit decision")

    @property
    def passes(self) -> int:
        return len(self.decisions)


@dataclass(frozen=True)
class ReplayDepth:
    trace: LoopTrace

    @property
    def max_passes(self) -> int:
        return self.trace.passes

    def decide(self, context: LoopContext) -> LoopDecision:
        if (context.phase, context.sequence_id) != (self.trace.phase, self.trace.sequence_id):
            raise ValueError("Replay context does not match the recorded sequence and phase")
        return self.trace.decisions[context.completed_passes - 1]


def execute_reference(
    initial: State,
    block: Callable[[State], State],
    policy: LoopPolicy,
    *,
    phase: Phase,
    sequence_id: str,
    measure_delta: Callable[[State, State], float] | None = None,
) -> tuple[State, LoopTrace]:
    """Execute an unbatched, stateless shared block and return its decision trace."""
    _depth_bounds(1, policy.max_passes)
    state = initial
    history = []
    for completed in range(1, policy.max_passes + 1):
        next_state = block(state)
        delta = measure_delta(state, next_state) if measure_delta is not None else None
        if delta is not None and (not math.isfinite(delta) or delta < 0):
            raise ValueError("State delta must be finite and nonnegative")
        decision = policy.decide(LoopContext(phase, sequence_id, completed, delta))
        history.append(decision)
        state = next_state
        if not decision.repeat:
            return state, LoopTrace(phase, sequence_id, tuple(history))
    raise ValueError("Policy requested a recurrence past its maximum depth")
