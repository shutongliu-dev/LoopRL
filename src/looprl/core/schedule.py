"""Architecture definition shared by training and rollout backends."""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal, Mapping

LoopMode = Literal["naive", "damped"]
DampingPolicy = Literal["inverse_depth", "fixed"]


@dataclass(frozen=True)
class LoopConfig:
    """Execute the half-open physical layer range once per recurrent pass."""

    start_layer: int
    end_layer: int
    num_loops: int = 1
    mode: LoopMode = "naive"
    damping_alpha: float | None = None
    damping_policy: DampingPolicy = "inverse_depth"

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
        if self.damping_policy not in ("inverse_depth", "fixed"):
            raise ValueError("damping_policy must be inverse_depth or fixed")
        if self.damping_policy == "fixed":
            if (
                self.mode != "damped"
                or type(self.damping_alpha) not in (int, float)
                or self.damping_alpha is None
                or not 0 < self.damping_alpha <= 1
            ):
                raise ValueError("Fixed damping requires damped mode and 0 < damping_alpha <= 1")
            object.__setattr__(self, "damping_alpha", float(self.damping_alpha))
        elif self.damping_alpha is not None and (
            self.mode != "damped"
            or type(self.damping_alpha) not in (float, int)
            or self.damping_alpha != self.alpha
        ):
            raise ValueError("damping_alpha is only accepted in damped mode and must equal 1/K")
        if self.mode == "damped" and self.damping_policy == "inverse_depth":
            object.__setattr__(self, "damping_alpha", self.alpha)

    @property
    def alpha(self) -> float:
        if self.damping_policy == "fixed":
            assert self.damping_alpha is not None
            return self.damping_alpha
        return 1.0 / self.num_loops

    @property
    def should_damp(self) -> bool:
        return self.mode == "damped" and self.alpha < 1

    def to_dict(self) -> dict[str, object]:
        """Keep existing inverse-depth checkpoint and fingerprint serialization stable."""
        payload = asdict(self)
        if self.damping_policy == "inverse_depth":
            del payload["damping_policy"]
        return payload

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
    payload = {
        "contract_version": 1,
        "qwen3": dict(qwen3_structure),
        "loop": loop and loop.to_dict(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
