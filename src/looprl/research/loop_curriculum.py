"""FLOP-ledger depth curricula and matched-budget reference schedules."""

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

from looprl.core import LoopConfig
from looprl.profiling import (
    LearnerWork,
    ModelProfile,
    TrainingBudget,
    Trajectory,
    estimate_training_step,
)

Strategy = Literal["fixed", "random", "curriculum"]


@dataclass(frozen=True)
class DepthAssignment:
    update: int
    schedule: LoopConfig
    previous_flops: int
    stage: int | None
    plan_id: str


@dataclass(frozen=True)
class DepthBudgetPlan:
    strategy: Strategy
    start_layer: int
    end_layer: int
    depths: tuple[int, ...]
    max_training_flops: int
    stage_end_flops: tuple[int, ...] = ()
    seed: int = 42
    fixed_alpha: float | None = None

    def __post_init__(self) -> None:
        TrainingBudget(self.max_training_flops)
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if (
            type(self.depths) is not tuple
            or not self.depths
            or len(set(self.depths)) != len(self.depths)
        ):
            raise ValueError("depths must be nonempty and unique")
        if type(self.stage_end_flops) is not tuple:
            raise ValueError("stage_end_flops must be an immutable tuple")
        for depth in self.depths:
            self._schedule(depth)
        if self.strategy == "curriculum":
            if (
                len(self.stage_end_flops) != len(self.depths)
                or self.stage_end_flops[-1] != self.max_training_flops
            ):
                raise ValueError("Provide a cumulative cutoff for each depth ending at the budget")
            if self.depths != tuple(sorted(self.depths)):
                raise ValueError("Curriculum depths must be increasing")
            previous = 0
            for cutoff in self.stage_end_flops:
                if type(cutoff) is not int or cutoff <= previous:
                    raise ValueError("Cumulative FLOP cutoffs must be increasing positive integers")
                previous = cutoff
        elif self.strategy not in ("fixed", "random") or self.stage_end_flops:
            raise ValueError("Fixed and random controls do not have stage cutoffs")
        elif self.strategy == "fixed" and len(self.depths) != 1:
            raise ValueError("A fixed control must specify exactly one depth")
        elif self.strategy == "random" and len(self.depths) < 2:
            raise ValueError("A random control must specify at least two depths")

    def _schedule(self, depth: int) -> LoopConfig:
        if self.fixed_alpha is None:
            return LoopConfig(self.start_layer, self.end_layer, depth, "damped")
        return LoopConfig(
            self.start_layer, self.end_layer, depth, "damped", self.fixed_alpha, "fixed"
        )

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def start(self) -> TrainingBudget:
        return TrainingBudget(self.max_training_flops)

    def _check_budget(self, ledger: TrainingBudget) -> None:
        if ledger.max_training_flops != self.max_training_flops:
            raise ValueError("This ledger has a different FLOP limit")

    def next(self, ledger: TrainingBudget) -> DepthAssignment | None:
        """Choose one depth for a complete update from the committed compute position."""
        self._check_budget(ledger)
        if ledger.exhausted:
            return None
        update = ledger.last_step + 1
        stage = None
        if self.strategy == "curriculum":
            stage = sum(ledger.cumulative_flops >= cutoff for cutoff in self.stage_end_flops)
            depth = self.depths[stage]
        elif self.strategy == "random":
            depth = random.Random(f"looprl-curriculum:{self.seed}:{update}").choice(self.depths)
        else:
            depth = self.depths[0]
        return DepthAssignment(
            update, self._schedule(depth), ledger.cumulative_flops, stage, self.fingerprint()
        )

    def charge(
        self, ledger: TrainingBudget, assignment: DepthAssignment, step_flops: int
    ) -> TrainingBudget:
        expected = self.next(ledger)
        if expected is None or expected != assignment:
            raise ValueError("The depth assignment does not match this plan and compute position")
        return ledger.advance(step=assignment.update, step_flops=step_flops)

    def snapshot(self, ledger: TrainingBudget) -> dict[str, Any]:
        self._check_budget(ledger)
        return {
            "schema_version": 1,
            "plan": asdict(self),
            "plan_id": self.fingerprint(),
            "ledger": asdict(ledger),
        }

    def restore(self, payload: Mapping[str, Any]) -> TrainingBudget:
        stored_plan = json.dumps(
            payload.get("plan"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        computed = hashlib.sha256(stored_plan.encode()).hexdigest()
        if (
            payload.get("schema_version") != 1
            or payload.get("plan_id") != computed
            or computed != self.fingerprint()
        ):
            raise ValueError("Checkpoint belongs to a different depth plan")
        ledger = TrainingBudget(**payload["ledger"])
        self._check_budget(ledger)
        return ledger


def comparison_plans(
    budget: int,
    *,
    block: tuple[int, int],
    seed: int,
    fixed_alpha: float | None = None,
) -> dict[str, DepthBudgetPlan]:
    """Create the curriculum and three preregistered controls with one compute cap."""
    start, end = block
    options = {"seed": seed, "fixed_alpha": fixed_alpha}
    return {
        "curriculum": DepthBudgetPlan(
            "curriculum",
            start,
            end,
            (1, 2, 3, 4),
            budget,
            tuple(budget * i // 4 for i in range(1, 5)),
            **options,
        ),
        "fixed_k2": DepthBudgetPlan("fixed", start, end, (2,), budget, **options),
        "fixed_k4": DepthBudgetPlan("fixed", start, end, (4,), budget, **options),
        "random_per_update": DepthBudgetPlan("random", start, end, (1, 2, 3, 4), budget, **options),
    }


def replay_cost_example(budget: int, *, seed: int = 42, max_updates: int = 128) -> dict[str, Any]:
    """Replay synthetic token lengths through the same analytic estimator for every arm."""
    if type(max_updates) is not int or max_updates < 1:
        raise ValueError("max_updates must be a positive integer")
    cfg = {
        "model_type": "qwen3",
        "hidden_size": 32,
        "intermediate_size": 48,
        "vocab_size": 37,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "tie_word_embeddings": True,
    }
    work = LearnerWork(reference_forwards=1, gradient_checkpointing=True)
    reports = {}
    for name, plan in comparison_plans(budget, block=(1, 3), seed=seed).items():
        ledger = plan.start()
        steps = []
        exposure: dict[int, dict[str, int]] = {}
        for _ in range(max_updates):
            assignment = plan.next(ledger)
            if assignment is None:
                break
            profile = ModelProfile.from_config(cfg, loop=assignment.schedule)
            rows = tuple(Trajectory(16 + i, 8 + (i + assignment.update) % 3) for i in range(4))
            cost = estimate_training_step(profile, rows, work=work, reference_model=profile)
            ledger = plan.charge(ledger, assignment, cost.total_flops)
            depth = assignment.schedule.num_loops
            totals = exposure.setdefault(depth, {"updates": 0, "flops": 0})
            totals["updates"] += 1
            totals["flops"] += cost.total_flops
            steps.append(
                {
                    "update": assignment.update,
                    "training_loops": depth,
                    "alpha": assignment.schedule.alpha,
                    "stage": assignment.stage,
                    "step_flops": cost.total_flops,
                    "cumulative_flops": ledger.cumulative_flops,
                }
            )
        reports[name] = {
            "steps": steps,
            "exposure_by_depth": exposure,
            "budget_reached": ledger.exhausted,
            "overshoot_flops": ledger.overshoot_flops,
            "checkpoint": plan.snapshot(ledger),
        }
    return {
        "experiment": "synthetic_token_length_budget_replay",
        "model_config": cfg,
        "seed": seed,
        "estimator_work": asdict(work),
        "arms": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", default="4e8")
    parser.add_argument("--max-updates", type=int, default=128)
    args = parser.parse_args()
    budget = TrainingBudget.from_config(args.budget).max_training_flops
    result = replay_cost_example(budget, max_updates=args.max_updates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
