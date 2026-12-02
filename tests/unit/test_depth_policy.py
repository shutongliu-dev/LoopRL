import math

import pytest
import torch

from looprl.core.policy import (
    ConvergenceDepth,
    FixedDepth,
    LoopDecision,
    RandomDepth,
    ReplayDepth,
    execute_reference,
)


def test_shared_block_accumulates_gradients():
    weight = torch.tensor(3.0, requires_grad=True)
    output, trace = execute_reference(
        torch.tensor(2.0), lambda x: x * weight, FixedDepth(3), phase="train", sequence_id="x"
    )
    output.backward()
    assert output.item() == 54
    assert weight.grad.item() == 54
    assert trace.passes == 3


def test_random_depth_likelihood_and_exact_replay():
    policy = RandomDepth(2, 6, seed=42)
    args = {"phase": "train", "sequence_id": "sample-123"}
    output, trace = execute_reference(0, lambda x: x + 1, policy, **args)
    for other in ("sample-abc", "sample-def"):
        execute_reference(0, lambda x: x + 1, policy, phase="train", sequence_id=other)
    assert execute_reference(0, lambda x: x + 1, policy, **args) == (output, trace)
    assert execute_reference(0, lambda x: x + 1, ReplayDepth(trace), **args) == (output, trace)
    assert sum(e.log_prob or 0 for e in trace.decisions) == pytest.approx(-math.log(5))
    with pytest.raises(ValueError, match="Replay context"):
        execute_reference(
            0, lambda x: x + 1, ReplayDepth(trace), phase="inference", sequence_id="x"
        )


def test_convergence_and_cap():
    args = {
        "phase": "inference",
        "sequence_id": "example",
        "measure_delta": lambda a, b: abs(a - b),
    }
    out, trace = execute_reference(1.0, lambda x: x / 2, ConvergenceDepth(1, 4, 0.15), **args)
    assert (out, trace.passes) == (0.125, 3)
    with pytest.raises(ValueError, match="excluded"):
        LoopDecision(False, 0.0, forced=True)
