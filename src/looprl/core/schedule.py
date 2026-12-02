"""Architecture definition shared by training and rollout backends."""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal, Mapping

LoopMode = Literal["naive", "damped"]


@dataclass(frozen=True)
class LoopConfig:
    """Execute the half-open physical layer range once per recurrent pass."""

    start_layer: int
    end_layer: int
    num_loops: int = 1
    mode: LoopMode = "naive"
    damping_alpha: float | None = None

    def __post_init__(self) -> None:
        for name in ("start_layer", "end_layer", "num_loops"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if not 0 <= self.start_layer < self.end_layer:
            raise ValueError("Require 0 <= start_layer < end_layer")
        if self.num_loops < 1:
            raise ValueError("num_loops must be positive")
        if self.mode not in ("naive", "damped"):
            raise ValueError("mode must be 'naive' or 'damped'")
        if self.damping_alpha is not None and (
            self.mode != "damped"
            or type(self.damping_alpha) not in (float, int)
            or self.damping_alpha != self.alpha
        ):
            raise ValueError("damping_alpha is only accepted in damped mode and must equal 1/K")
        if self.mode == "damped":
            object.__setattr__(self, "damping_alpha", self.alpha)

    @property
    def alpha(self) -> float:
        return 1.0 / self.num_loops

    @property
    def should_damp(self) -> bool:
        return self.mode == "damped" and self.num_loops > 1

    def stages(self, num_hidden_layers: int) -> tuple[range, range, range]:
        """Return physical layer ranges for prelude, recurrent block, and coda."""
        if self.end_layer > num_hidden_layers:
            raise ValueError("end_layer exceeds num_hidden_layers")
        return (
            range(self.start_layer),
            range(self.start_layer, self.end_layer),
            range(self.end_layer, num_hidden_layers),
        )

    def logical_layers(self, num_hidden_layers: int) -> tuple[int, ...]:
        prelude, block, coda = self.stages(num_hidden_layers)
        return (*prelude, *(tuple(block) * self.num_loops), *coda)


def architecture_fingerprint(qwen3_structure: Mapping[str, object], loop: LoopConfig | None) -> str:
    """Identify a resolved structural config and loop contract independently of weights."""
    payload = {"contract_version": 1, "qwen3": dict(qwen3_structure), "loop": loop and asdict(loop)}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
