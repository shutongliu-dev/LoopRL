"""A FLOP budget ledger that advances only on completed training steps."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from .model import integer


@dataclass(frozen=True)
class TrainingBudget:
    max_training_flops: int
    cumulative_flops: int = 0
    last_step: int = 0

    def __post_init__(self) -> None:
        integer(self.max_training_flops, "max_training_flops")
        integer(self.cumulative_flops, "cumulative_flops", minimum=0)
        integer(self.last_step, "last_step", minimum=0)
        if bool(self.last_step) != bool(self.cumulative_flops):
            raise ValueError("A nonempty training ledger must have both positive FLOPs and a step")

    @classmethod
    def from_config(cls, value: int | float | str) -> TrainingBudget:
        """Parse a whole-FLOP limit including YAML scientific notation."""
        try:
            limit = Decimal(str(value))
        except InvalidOperation as error:
            raise ValueError("max_training_flops must be a positive finite integer") from error
        if not limit.is_finite() or limit < 1 or limit != limit.to_integral_value():
            raise ValueError("max_training_flops must be a positive finite integer")
        return cls(int(limit))

    def advance(self, *, step: int, step_flops: int) -> TrainingBudget:
        integer(step, "step")
        integer(step_flops, "step_flops")
        if step != self.last_step + 1 or self.exhausted:
            raise ValueError("Advance an active training ledger by exactly one completed step")
        return TrainingBudget(self.max_training_flops, self.cumulative_flops + step_flops, step)

    @property
    def exhausted(self) -> bool:
        return self.cumulative_flops >= self.max_training_flops

    @property
    def overshoot_flops(self) -> int:
        return max(0, self.cumulative_flops - self.max_training_flops)
