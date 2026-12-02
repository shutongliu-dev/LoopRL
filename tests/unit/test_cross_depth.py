from collections import Counter
from dataclasses import replace
from math import log

import pytest
import torch

from looprl.research.cross_depth import (
    RolloutBatch,
    Trajectory,
    collect_rollouts,
    group_advantages,
    plan_depths,
    replay_grpo,
)
from looprl.research.cross_depth_demo import run_tiny_demo


def make_plan(control, group_ids=("a", "b", "c", "d"), **options):
    default = {"depths": (1, 2, 3, 4), "group_size": 8, "seed": 42}
    fixed = 2 if control == "fixed" else None
    return plan_depths(
        group_ids,
        control=control,
        start_layer=1,
        end_layer=3,
        fixed_depth=fixed,
        **(default | options),
    )


def test_depth_law_is_matched_and_prompt_order_independent():
    mixed = make_plan("mixed")
    random = make_plan("group_random")
    fixed = make_plan("fixed")
    assert mixed == make_plan("mixed", tuple(reversed(("a", "b", "c", "d"))))
    assert random != make_plan("group_random", seed=37)
    assert {entry.schedule.num_loops for entry in fixed.assignments} == {2}
    assert [entry.sampling_seed for entry in mixed.assignments] == [
        entry.sampling_seed for entry in random.assignments
    ]
    for plan in (mixed, random):
        assert Counter(entry.schedule.num_loops for entry in plan.assignments) == {
            1: 8,
            2: 8,
            3: 8,
            4: 8,
        }
    for key in "abcd":
        assert (
            len({entry.schedule.num_loops for entry in random.assignments if entry.group_id == key})
            == 1
        )
        assert Counter(
            entry.schedule.num_loops for entry in mixed.assignments if entry.group_id == key
        ) == {
            1: 2,
            2: 2,
            3: 2,
            4: 2,
        }


def test_damping_and_divisibility_checks():
    fixed = make_plan("mixed", ("a",), damping="fixed", alpha=0.35)
    inverse = make_plan("mixed", ("a",))
    assert all(entry.schedule.alpha == 0.35 for entry in fixed.assignments)
    assert all(
        entry.schedule.alpha == 1 / entry.schedule.num_loops for entry in inverse.assignments
    )
    assert all(
        entry.schedule.mode == "naive" for entry in make_plan("fixed", damping="none").assignments
    )
    with pytest.raises(ValueError, match="Prompt count"):
        make_plan("group_random", ("a", "b", "c"))
    with pytest.raises(ValueError, match="divide"):
        make_plan("mixed", group_size=5)
    with pytest.raises(ValueError, match="Provide alpha"):
        make_plan("mixed", damping="inverse_depth", alpha=0.25)


def test_group_advantages_normalize_across_depths_with_explicit_ddof():
    rewards = torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]], requires_grad=True)
    values = group_advantages(rewards)
    sampled = group_advantages(rewards, correction=1)
    torch.testing.assert_close(
        values[0], torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=torch.float64), atol=3e-6, rtol=0
    )
    assert values[1].tolist() == [0, 0, 0, 0]
    assert not values.requires_grad
    assert (sampled[0].abs() < values[0].abs()).all()


class DepthSensitivePolicy:
    def __init__(self):
        self.weight = torch.tensor(0.2, requires_grad=True)
        self.schedules = []

    def __call__(self, ids, schedule):
        self.schedules.append(schedule)
        effects = self.weight * ids.cumsum(dim=1) * schedule.num_loops * schedule.alpha
        return torch.stack((effects, -effects), dim=-1)


def test_replay_uses_exact_recorded_schedule_and_version():
    policy = DepthSensitivePolicy()
    plan = make_plan("mixed", ("a", "b"), damping="fixed", alpha=0.35, depths=(1, 3))
    prompts = {"a": [1, 0], "b": [1, 1]}
    batch = collect_rollouts(
        policy,
        plan,
        prompts,
        lambda _, answer: answer[0],
        behavior_version="snapshot-0",
        max_new_tokens=3,
        temperature=0.8,
    )
    collected = tuple(row.behavior_log_probs for row in batch.trajectories)
    policy.schedules.clear()
    replay = replay_grpo(policy, batch, expected_version="snapshot-0")
    assert replay.max_abs_log_ratio == pytest.approx(0, abs=1e-6)
    assert replay.token_count == len(plan.assignments) * 3
    assert policy.schedules == [entry.schedule for entry in plan.assignments]
    replay.loss.backward()
    assert policy.weight.grad is not None and policy.weight.grad.abs() > 0
    with torch.no_grad():
        policy.weight.add_(0.3)
    assert replay_grpo(policy, batch, expected_version="snapshot-0").max_abs_log_ratio > 0
    assert tuple(row.behavior_log_probs for row in batch.trajectories) == collected
    with pytest.raises(ValueError, match="weight version"):
        replay_grpo(policy, batch, expected_version="snapshot-1")
    tampered = replace(batch, trajectories=tuple(reversed(batch.trajectories)))
    with pytest.raises(ValueError, match="rollout plan"):
        replay_grpo(policy, tampered, expected_version="snapshot-0")


def test_clipped_loss_counts_only_activated_clipping():
    plan = make_plan("fixed", ("a",), group_size=2)
    rows = tuple(
        Trajectory(entry, (1,), (0,), (log(0.25),), float(i == 0), False)
        for i, entry in enumerate(plan.assignments)
    )
    batch = RolloutBatch(plan, "snapshot-0", 1.0, rows)
    report = replay_grpo(
        lambda ids, _: torch.zeros(1, ids.shape[1], 2), batch, expected_version="snapshot-0"
    )
    assert report.mean_ratio == pytest.approx(2)
    assert report.outside_clip_fraction == 1
    assert report.active_clip_fraction == 0.5
    assert report.loss.item() == pytest.approx(0.4, rel=1e-5)


def test_rollout_keeps_eos_as_a_scored_action():
    plan = make_plan("fixed", ("a",), group_size=2)

    def policy(ids, _):
        return torch.zeros(1, ids.shape[1], 1)

    batch = collect_rollouts(
        policy,
        plan,
        {"a": [0]},
        lambda *_: 1.0,
        behavior_version="snapshot-0",
        max_new_tokens=3,
        eos_token_id=0,
    )
    assert all(row.ended_with_eos and row.response_ids == (0,) for row in batch.trajectories)
    assert replay_grpo(policy, batch, expected_version="snapshot-0").token_count == 2


def test_tiny_hf_updates_shared_projection_in_all_three_arms():
    report = run_tiny_demo()
    assert set(report["controls"]) == {"fixed", "group_random", "mixed"}
    for arm in report["controls"].values():
        assert arm["max_abs_log_ratio"] < 1e-5
        assert arm["shared_projection_gradient_norm"] > 0
        assert arm["shared_projection_update_norm"] > 0
