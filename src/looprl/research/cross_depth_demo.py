"""Run one real tiny Qwen3 learner update for each of the three depth controls."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from looprl.core import LoopConfig
from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM
from looprl.research.cross_depth import Control, Damping, collect_rollouts, plan_depths, replay_grpo


class SerialQwen3Policy:
    """Point a serial HF reference forward at a frozen per-trajectory loop schedule."""

    def __init__(self, model: Qwen3LoopForCausalLM):
        self.model = model

    def __call__(self, input_ids: Tensor, schedule: LoopConfig, /) -> Tensor:
        if self.model.training or self.model.is_gradient_checkpointing:
            raise ValueError("Serial schedule replay requires eval mode without checkpointing")
        saved = self.model.config.loop
        self.model.config.loop = schedule.to_dict()
        try:
            return self.model(input_ids=input_ids, use_cache=False).logits
        finally:
            self.model.config.loop = saved


def run_tiny_demo(
    *, seed: int = 42, damping: Damping = "inverse_depth", alpha: float | None = None
) -> dict[str, Any]:
    config = Qwen3LoopConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        pad_token_id=0,
        eos_token_id=2,
        loop={"start_layer": 1, "end_layer": 3, "num_loops": 2, "mode": "damped"},
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        base = Qwen3LoopForCausalLM(config).eval()

    prompts = {str(i): (1, 4 + i, 12 + i) for i in range(4)}

    def score(group_id: str, response: tuple[int, ...]) -> float:
        return float(response[0] % 2 == int(group_id) % 2)

    results: dict[str, Any] = {}
    controls: tuple[Control, ...] = ("fixed", "group_random", "mixed")
    for control in controls:
        model = deepcopy(base)
        policy = SerialQwen3Policy(model)
        plan = plan_depths(
            list(prompts),
            control=control,
            depths=(1, 2, 3, 4),
            group_size=8,
            start_layer=1,
            end_layer=3,
            seed=seed,
            fixed_depth=2 if control == "fixed" else None,
            damping=damping,
            alpha=alpha,
        )
        batch = collect_rollouts(
            policy,
            plan,
            prompts,
            score,
            behavior_version="tiny-v0",
            max_new_tokens=3,
            eos_token_id=2,
        )
        replay = replay_grpo(policy, batch, expected_version="tiny-v0")
        if replay.max_abs_log_ratio > 1e-5:
            raise RuntimeError("Same-weight learner replay failed the FP32 audit")
        shared = model.model.layers[1].self_attn.q_proj.weight
        before = shared.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
        replay.loss.backward()
        if shared.grad is None or not torch.isfinite(shared.grad).all():
            raise RuntimeError("Missing finite gradients for the shared projection")
        optimizer.step()
        depth_histogram = Counter(entry.schedule.num_loops for entry in plan.assignments)
        tokens_by_depth: Counter[int] = Counter()
        for row in batch.trajectories:
            tokens_by_depth[row.assignment.schedule.num_loops] += len(row.response_ids)
        results[control] = {
            "batch": asdict(batch),
            "trajectory_count_by_depth": dict(sorted(depth_histogram.items())),
            "response_token_count_by_depth": dict(sorted(tokens_by_depth.items())),
            "response_token_count": replay.token_count,
            "mean_likelihood_ratio": replay.mean_ratio,
            "max_abs_log_ratio": replay.max_abs_log_ratio,
            "outside_clip_fraction": replay.outside_clip_fraction,
            "active_clip_fraction": replay.active_clip_fraction,
            "shared_projection_gradient_norm": float(shared.grad.norm().item()),
            "shared_projection_update_norm": float((shared.detach() - before).norm().item()),
            "policy_loss": float(replay.loss.detach().item()),
        }
    return {"seed": seed, "damping": damping, "alpha": alpha, "controls": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--damping", default="inverse_depth", choices=("none", "inverse_depth", "fixed")
    )
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = run_tiny_demo(seed=args.seed, damping=args.damping, alpha=args.alpha)
    report = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(report, end="")
    else:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(report)


if __name__ == "__main__":
    main()
