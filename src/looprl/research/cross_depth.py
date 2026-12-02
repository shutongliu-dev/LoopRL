"""Small-model reference for GRPO groups with heterogeneous rollout depths."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Protocol, Sequence

import torch
from torch import Tensor

from looprl.core import LoopConfig

Control = Literal["fixed", "group_random", "mixed"]
Damping = Literal["none", "inverse_depth", "fixed"]


class LogitPolicy(Protocol):
    def __call__(self, input_ids: Tensor, schedule: LoopConfig, /) -> Tensor:
        """Return [1, sequence length, vocabulary size] before sampling transforms."""
        ...


@dataclass(frozen=True)
class Assignment:
    group_id: str
    slot: int
    sampling_seed: int
    schedule: LoopConfig


@dataclass(frozen=True)
class DepthPlan:
    control: Control
    seed: int
    group_size: int
    assignments: tuple[Assignment, ...]


def _seed(seed: int, *parts: str | int) -> int:
    key = json.dumps((seed, *parts), ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def plan_depths(
    group_ids: Sequence[str],
    *,
    control: Control,
    depths: Sequence[int],
    group_size: int,
    start_layer: int,
    end_layer: int,
    seed: int,
    fixed_depth: int | None = None,
    damping: Damping = "inverse_depth",
    alpha: float | None = None,
) -> DepthPlan:
    """Balance the realized uniform depth law across the random and mixed controls."""
    if control not in ("fixed", "group_random", "mixed"):
        raise ValueError("Unknown depth control")
    if not group_ids or any(not isinstance(key, str) or not key for key in group_ids):
        raise ValueError("Group IDs must be nonempty strings")
    keys = sorted(group_ids)
    if len(set(keys)) != len(keys):
        raise ValueError("Group IDs must be unique")
    if not depths or any(type(value) is not int or value < 1 for value in depths):
        raise ValueError("Depths must be positive integers")
    if len(set(depths)) != len(depths):
        raise ValueError("Depths must be unique")
    if type(group_size) is not int or group_size < 2 or type(seed) is not int:
        raise ValueError("A group needs at least two trajectories and an integer seed")
    if control != "fixed" and fixed_depth is not None:
        raise ValueError("fixed_depth is only meaningful for the fixed control")
    if damping not in ("none", "inverse_depth", "fixed"):
        raise ValueError("Unknown damping setting")
    if (damping == "fixed") != (alpha is not None):
        raise ValueError("Provide alpha only for fixed damping")

    depths = sorted(depths)
    schedules = {
        depth: LoopConfig(
            start_layer,
            end_layer,
            depth,
            "naive" if damping == "none" else "damped",
            alpha,
            "fixed" if damping == "fixed" else "inverse_depth",
        )
        for depth in depths
    }
    if control == "fixed":
        if type(fixed_depth) is not int or fixed_depth not in depths:
            raise ValueError("The fixed control requires one depth from the depth law")
        group_depths = [fixed_depth] * len(keys)
    elif control == "group_random":
        if len(keys) % len(depths):
            raise ValueError("Prompt count must be divisible by the number of depths")
        group_depths = depths * (len(keys) // len(depths))
        random.Random(_seed(seed, "group_depths")).shuffle(group_depths)
    else:
        if len(depths) < 2 or group_size % len(depths):
            raise ValueError("Mixed mode needs multiple depths that divide group_size")
        group_depths = []

    assignments = []
    for index, key in enumerate(keys):
        if control == "mixed":
            run_depths = depths * (group_size // len(depths))
            random.Random(_seed(seed, "mixed_slots", key)).shuffle(run_depths)
        else:
            run_depths = [group_depths[index]] * group_size
        assignments.extend(
            Assignment(key, slot, _seed(seed, "tokens", key, slot), schedules[depth])
            for slot, depth in enumerate(run_depths)
        )
    return DepthPlan(control, seed, group_size, tuple(assignments))


@dataclass(frozen=True)
class Trajectory:
    assignment: Assignment
    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    behavior_log_probs: tuple[float, ...]
    reward: float
    ended_with_eos: bool


@dataclass(frozen=True)
class RolloutBatch:
    plan: DepthPlan
    behavior_version: str
    temperature: float
    trajectories: tuple[Trajectory, ...]


def _log_probs(
    policy: LogitPolicy,
    ids: tuple[int, ...],
    schedule: LoopConfig,
    temperature: float,
    device: torch.device,
) -> Tensor:
    logits = policy(torch.tensor([ids], dtype=torch.long, device=device), schedule)
    if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, len(ids)) or logits.shape[2] == 0:
        raise ValueError("Expected a nonempty vocabulary and one logit vector per input token")
    log_probs = (logits[0].float() / temperature).log_softmax(dim=-1)
    if not torch.isfinite(log_probs).all():
        raise ValueError("Policy log-probs must be finite")
    return log_probs


@torch.no_grad()
def collect_rollouts(
    policy: LogitPolicy,
    plan: DepthPlan,
    prompts: Mapping[str, Sequence[int]],
    reward: Callable[[str, tuple[int, ...]], float],
    *,
    behavior_version: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    eos_token_id: int | None = None,
    device: torch.device = torch.device("cpu"),
) -> RolloutBatch:
    """Sample at the recorded schedule and keep the actual behavior log-probs."""
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if not plan.assignments or set(prompts) != {entry.group_id for entry in plan.assignments}:
        raise ValueError("Prompt IDs must match the nonempty depth plan")
    if not isinstance(behavior_version, str) or not behavior_version:
        raise ValueError("A behavior weight version is required")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if eos_token_id is not None and (type(eos_token_id) is not int or eos_token_id < 0):
        raise ValueError("eos_token_id must be a nonnegative integer")

    trajectories = []
    for entry in plan.assignments:
        prompt = tuple(prompts[entry.group_id])
        if not prompt or any(type(token) is not int or token < 0 for token in prompt):
            raise ValueError("Prompts must contain nonnegative token IDs")
        generator = torch.Generator(device=device).manual_seed(entry.sampling_seed)
        tokens: list[int] = []
        sampled_logps: list[float] = []
        for _ in range(max_new_tokens):
            lp = _log_probs(policy, (*prompt, *tokens), entry.schedule, temperature, device)[-1]
            token = int(torch.multinomial(lp.exp(), 1, generator=generator).item())
            tokens.append(token)
            sampled_logps.append(float(lp[token].item()))
            if token == eos_token_id:
                break
        response = tuple(tokens)
        grade = float(reward(entry.group_id, response))
        if not math.isfinite(grade):
            raise ValueError("Nonfinite reward")
        trajectories.append(
            Trajectory(
                entry, prompt, response, tuple(sampled_logps), grade, tokens[-1] == eos_token_id
            )
        )
    return RolloutBatch(plan, behavior_version, temperature, tuple(trajectories))


def group_advantages(rewards: Tensor, *, epsilon: float = 1e-6, correction: int = 0) -> Tensor:
    """Normalize rewards within one full GRPO group per row."""
    if rewards.ndim != 2 or rewards.shape[0] == 0 or rewards.shape[1] < 2:
        raise ValueError("Expected [groups, at least two trajectories]")
    if type(correction) is not int or correction not in (0, 1):
        raise ValueError("correction must be 0 (population) or 1 (sample)")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    rewards = rewards.detach().to(torch.float64)
    if not torch.isfinite(rewards).all():
        raise ValueError("Rewards must be finite")
    return (rewards - rewards.mean(dim=1, keepdim=True)) / (
        rewards.std(dim=1, keepdim=True, correction=correction) + epsilon
    )


@dataclass(frozen=True)
class ReplayResult:
    loss: Tensor
    token_count: int
    mean_ratio: float
    max_abs_log_ratio: float
    outside_clip_fraction: float
    active_clip_fraction: float


def _validate_batch(batch: RolloutBatch, expected_version: str) -> None:
    if not batch.behavior_version or batch.behavior_version != expected_version:
        raise ValueError("Unexpected behavior weight version")
    if not math.isfinite(batch.temperature) or batch.temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if batch.plan.group_size < 2 or not batch.trajectories:
        raise ValueError("A nonempty batch requires groups of at least two trajectories")
    if len(batch.trajectories) % batch.plan.group_size:
        raise ValueError("Incomplete GRPO group")
    if tuple(row.assignment for row in batch.trajectories) != batch.plan.assignments:
        raise ValueError("Trajectory assignments do not match the rollout plan")
    seen = set()
    for i in range(0, len(batch.trajectories), batch.plan.group_size):
        rows = batch.trajectories[i : i + batch.plan.group_size]
        key = rows[0].assignment.group_id
        if key in seen:
            raise ValueError("Each prompt must have exactly one complete group")
        seen.add(key)
        for slot, row in enumerate(rows):
            if (row.assignment.group_id, row.assignment.slot, row.prompt_ids) != (
                key,
                slot,
                rows[0].prompt_ids,
            ):
                raise ValueError("Inconsistent prompt or slot within a GRPO group")
            if not row.prompt_ids or not row.response_ids:
                raise ValueError("Prompts and responses must be nonempty")
            if len(row.response_ids) != len(row.behavior_log_probs) or any(
                not math.isfinite(lp) or lp > 0 for lp in row.behavior_log_probs
            ):
                raise ValueError("Missing or invalid sampled behavior scores")


def replay_grpo(
    learner: LogitPolicy,
    batch: RolloutBatch,
    *,
    expected_version: str,
    clip_epsilon: float = 0.2,
    advantage_epsilon: float = 1e-6,
    correction: int = 0,
    device: torch.device = torch.device("cpu"),
) -> ReplayResult:
    """Teacher-force each trajectory at its sampled depth, then form a token-mean loss."""
    _validate_batch(batch, expected_version)
    if not math.isfinite(clip_epsilon) or not 0 <= clip_epsilon < 1:
        raise ValueError("clip_epsilon must be finite and in [0, 1)")
    rewards = torch.tensor(
        [row.reward for row in batch.trajectories], dtype=torch.float64, device=device
    )
    rewards = rewards.reshape(-1, batch.plan.group_size)
    advantages = group_advantages(
        rewards, epsilon=advantage_epsilon, correction=correction
    ).reshape(-1)
    differences = []
    token_advantages = []
    for row, advantage in zip(batch.trajectories, advantages, strict=True):
        ids = (*row.prompt_ids, *row.response_ids[:-1])
        lp = _log_probs(learner, ids, row.assignment.schedule, batch.temperature, device)
        targets = torch.tensor(row.response_ids, dtype=torch.long, device=device)
        selected = lp[len(row.prompt_ids) - 1 :].gather(1, targets[:, None]).squeeze(1)
        differences.append(selected - selected.new_tensor(row.behavior_log_probs))
        token_advantages.append(advantage.to(selected.dtype).expand_as(selected))
    log_ratio = torch.cat(differences)
    advantages = torch.cat(token_advantages)
    ratio = log_ratio.exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("Nonfinite importance ratio")
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
    outside = ratio != clipped
    active = ((ratio > clipped) & (advantages > 0)) | ((ratio < clipped) & (advantages < 0))
    return ReplayResult(
        loss,
        ratio.numel(),
        float(ratio.detach().mean().item()),
        float(log_ratio.detach().abs().max().item()),
        float(outside.float().mean().item()),
        float(active.float().mean().item()),
    )
