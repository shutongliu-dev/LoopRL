from copy import deepcopy

import pytest
import torch
from transformers.masking_utils import create_causal_mask

from looprl.core import LoopConfig
from looprl.models.qwen3 import Qwen3LoopForCausalLM
from looprl.research.depth_gradients import (
    PairedCompletionBatch,
    gradient_alignment,
    measure_qwen3_depth_gradients,
    qwen3_parameter_groups,
    qwen3_schedules,
    run_tiny_probe,
    weighted_completion_nll,
)


def test_alignment_reports_agreement_conflict_and_zero_norm():
    g = torch.tensor([3.0, 4.0])
    snapshots = {
        1: {"shared": g, "head": torch.tensor([2.0])},
        2: {"shared": -2 * g, "head": None},
        3: {"shared": 3 * g, "head": torch.zeros(1)},
    }
    report = gradient_alignment(snapshots, {"block": ("shared",), "head": ("head",)})
    shared = report["block"]
    assert shared.norms == (5, 10, 15)
    assert shared.dots[0] == (25, -50, 75)
    assert shared.cosine[0] == (1, -1, 1)
    head = report["head"]
    assert head.norms == (2, 0, 0)
    assert head.dots[0] == (4, 0, 0)
    assert head.cosine[0] == (1, None, None)
    assert head.missing_gradients == (0, 1, 0)


@pytest.mark.parametrize(
    "second, message",
    [
        ({"other": torch.ones(2)}, "inventory"),
        ({"shared": torch.ones(1)}, "matching shapes"),
        ({"shared": torch.tensor([float("nan"), 0])}, "Non-finite"),
    ],
)
def test_alignment_rejects_incompatible_snapshots(second, message):
    with pytest.raises(ValueError, match=message):
        gradient_alignment({1: {"shared": torch.ones(2)}, 2: second})


def _paired_batch():
    tokens = torch.tensor([[0, 5, 6, 7], [3, 4, 9, 8]])
    attention = tokens.ne(0)
    response = torch.tensor([[False, False, True, True], [False, False, False, True]])
    return PairedCompletionBatch(tokens, attention, response, torch.tensor([0.5, -0.25]))


def test_weighted_completion_loss_uses_predecessor_and_response_only():
    batch = _paired_batch()
    logits = torch.arange(2 * 4 * 10, dtype=torch.float64).reshape(2, 4, 10) / 17
    lp = logits.log_softmax(-1)
    expected = -(0.5 * (lp[0, 1, 6] + lp[0, 2, 7]) - 0.25 * lp[1, 2, 8]) / 3
    torch.testing.assert_close(weighted_completion_nll(logits, batch), expected)
    invalid_mask = batch.response_mask.clone()
    invalid_mask[0, 1] = True
    with pytest.raises(ValueError, match="attended target and predecessor"):
        PairedCompletionBatch(batch.input_ids, batch.attention_mask, invalid_mask, batch.advantages)


def _expanded_reference_gradient(model, batch):
    decoder = model.model
    left, right = deepcopy(decoder.layers[1]), deepcopy(decoder.layers[1])
    positions = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
    state = decoder.embed_tokens(batch.input_ids)
    causal = create_causal_mask(
        config=model.config,
        inputs_embeds=state,
        attention_mask=batch.attention_mask,
        past_key_values=None,
        position_ids=positions,
    )
    rope = decoder.rotary_emb(state, positions)

    def apply(layer, hidden):
        return layer(hidden, attention_mask=causal, position_embeddings=rope)

    state = apply(decoder.layers[0], state)
    for layer in (left, right):
        state = state + 0.5 * (apply(layer, state) - state)
    state = apply(decoder.layers[3], apply(decoder.layers[2], state))
    loss = weighted_completion_nll(model.lm_head(decoder.norm(state)), batch)
    grads = torch.autograd.grad(loss, [copy.self_attn.q_proj.weight for copy in (left, right)])
    return grads[0] + grads[1]


def test_probe_sums_repeated_physical_gradients_and_restores_state(tiny_config):
    torch.manual_seed(23)
    model = Qwen3LoopForCausalLM(tiny_config(attention_dropout=0)).train()
    model.config._attn_implementation = "eager"
    model.config.loop = LoopConfig(1, 2, 3).to_dict()
    model.model.layers[0].eval()
    original_loop = model.config.loop
    original_flags = [module.training for module in model.modules()]
    original_values = {name: param.detach().clone() for name, param in model.named_parameters()}
    name = "model.layers.1.self_attn.q_proj.weight"
    weight = model.get_parameter(name)
    prior_grad = torch.ones_like(weight)
    weight.grad = prior_grad

    batch = _paired_batch()
    schedules = qwen3_schedules(1, 2, [1, 2], damping="fixed", alpha=0.5)
    probe = measure_qwen3_depth_gradients(model, schedules, batch)
    groups = qwen3_parameter_groups(tuple(probe.snapshots[1]), schedules[0])
    report = gradient_alignment(probe.snapshots, groups)
    assert set(report) == {
        "global",
        "shared",
        "shared_self_attn",
        "shared_mlp",
        "prelude",
        "coda",
        "non_decoder",
    }
    assert report["shared"].norms[1] > 0
    assert model.config.loop is original_loop
    assert original_flags == [module.training for module in model.modules()]
    assert weight.grad is prior_grad and torch.equal(weight.grad, torch.ones_like(weight))
    assert all(param.grad is None for other, param in model.named_parameters() if other != name)
    for parameter, param in model.named_parameters():
        torch.testing.assert_close(param, original_values[parameter], rtol=0, atol=0)

    model.eval()
    expected = _expanded_reference_gradient(model, batch)
    torch.testing.assert_close(probe.snapshots[2][name], expected, rtol=2e-4, atol=2e-6)


def test_probe_restores_schedule_when_forward_raises(tiny_config):
    model = Qwen3LoopForCausalLM(tiny_config()).train()
    original = model.config.loop

    def fail_at_second_depth(module, _args):
        if module.config.loop_config.num_loops == 2:
            raise RuntimeError("intentional forward error")

    hook = model.register_forward_pre_hook(fail_at_second_depth)
    try:
        with pytest.raises(RuntimeError, match="intentional forward error"):
            measure_qwen3_depth_gradients(model, qwen3_schedules(1, 3, [1, 2]), _paired_batch())
    finally:
        hook.remove()
    assert model.config.loop is original
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())


def test_tiny_report_labels_fixed_depth_design():
    report = run_tiny_probe(damping="fixed", alpha=0.5)
    assert report["depths"] == (1, 2, 3, 4)
    assert report["alphas"] == [0.5] * 4
    assert report["design"] == "paired_teacher_forced"
    assert set(report["losses"]) == {1, 2, 3, 4}
