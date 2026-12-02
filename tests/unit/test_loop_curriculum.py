import json

import pytest

from looprl.research.loop_curriculum import DepthBudgetPlan, comparison_plans, replay_cost_example


def test_curriculum_transitions_on_completed_compute_and_never_splits_updates():
    plan = comparison_plans(100, block=(1, 3), seed=4)["curriculum"]
    ledger = plan.start()
    for depth, cost in [(1, 25), (2, 31), (3, 22), (4, 25)]:
        assignment = plan.next(ledger)
        assert assignment.schedule.num_loops == depth
        assert assignment.schedule.alpha == 1 / depth
        ledger = plan.charge(ledger, assignment, cost)
    assert ledger.overshoot_flops == 3
    assert plan.next(ledger) is None
    with pytest.raises(ValueError, match="assignment"):
        plan.charge(ledger, assignment, 10)


def test_random_control_resumes_identically_and_rejects_different_plan():
    plans = comparison_plans(100, block=(1, 3), seed=42, fixed_alpha=0.5)
    random = plans["random_per_update"]
    ledger = random.start()
    decision = random.next(ledger)
    assert decision.schedule.damping_policy == "fixed"
    ledger = random.charge(ledger, decision, 10)
    checkpoint = json.loads(json.dumps(random.snapshot(ledger)))
    resume = random.restore(checkpoint)
    assert resume == ledger
    assert random.next(resume) == random.next(ledger)
    with pytest.raises(ValueError, match="different depth plan"):
        plans["curriculum"].restore(checkpoint)
    with pytest.raises(ValueError, match="assignment"):
        random.charge(resume, decision, 10)


def test_replay_checks_equal_cap_and_cost_overshoot():
    budget = 400_000_000
    report = replay_cost_example(budget)
    for arm in report["arms"].values():
        rows = arm["steps"]
        assert arm["budget_reached"]
        assert rows[-2]["cumulative_flops"] < budget <= rows[-1]["cumulative_flops"]
        assert 0 <= arm["overshoot_flops"] < rows[-1]["step_flops"]
        assert (
            sum(x["flops"] for x in arm["exposure_by_depth"].values())
            == rows[-1]["cumulative_flops"]
        )
    assert {row["training_loops"] for row in report["arms"]["curriculum"]["steps"]} == {1, 2, 3, 4}


def test_reject_invalid_stage_mapping():
    with pytest.raises(ValueError, match="increasing"):
        DepthBudgetPlan("curriculum", 1, 3, (1, 2, 3), 100, (25, 25, 100))


def test_large_update_can_skip_stage_without_splitting_the_cost():
    plan = comparison_plans(100, block=(1, 3), seed=4)["curriculum"]
    ledger = plan.start()
    ledger = plan.charge(ledger, plan.next(ledger), 56)
    decision = plan.next(ledger)
    assert (decision.schedule.num_loops, decision.previous_flops) == (3, 56)
