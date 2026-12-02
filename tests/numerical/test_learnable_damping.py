import pytest
import torch

from looprl.models.qwen3 import Qwen3LoopForCausalLM
from looprl.research.learnable_damping import (
    LearnableDampedQwen3,
    LearnedDamping,
    calibrate_tiny_scalar,
)


@pytest.mark.parametrize("depth", [1, 2, 4])
@pytest.mark.parametrize("dtype,alpha", [(torch.float32, 0.5), (torch.bfloat16, 0.73)])
def test_frozen_scalar_matches_hf_fixed_alpha(tiny_config, depth, dtype, alpha):
    torch.manual_seed(17)
    backbone = Qwen3LoopForCausalLM(tiny_config()).eval().to(dtype)
    probe = LearnableDampedQwen3(backbone, start_layer=1, end_layer=3, initial_alpha=alpha)
    schedule = probe.frozen_schedule(depth)
    target = Qwen3LoopForCausalLM(tiny_config(schedule.to_dict())).eval().to(dtype)
    target.load_state_dict(backbone.state_dict(), strict=True)
    ids = torch.tensor([[0, 1, 5, 6], [3, 8, 4, 2]])
    mask = ids.ne(0)
    positions = (mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    with torch.no_grad():
        result = probe(ids, depth=depth, attention_mask=mask, position_ids=positions)
        original = target(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    torch.testing.assert_close(result, original, rtol=0, atol=0)
    assert backbone.config.loop is None
    assert (
        sum(p.numel() for p in probe.parameters())
        == sum(p.numel() for p in backbone.parameters()) + 1
    )


def test_shared_backbone_and_scalar_both_receive_gradient(tiny_config):
    torch.manual_seed(3)
    backbone = Qwen3LoopForCausalLM(tiny_config()).eval()
    probe = LearnableDampedQwen3(backbone, start_layer=1, end_layer=3, initial_alpha=0.5)
    tokens = torch.tensor([[4, 5, 6]])
    scalar = probe.damping.alpha_logit
    weight = backbone.model.layers[1].self_attn.q_proj.weight
    loss = probe(tokens, depth=3)[0, 1, 4]
    g_alpha, g_layer = torch.autograd.grad(loss, (scalar, weight))
    assert g_layer.norm() > 0
    with torch.no_grad():
        original = scalar.detach().clone()
        scalar.copy_(original + 0.002)
        plus = probe(tokens, depth=3)[0, 1, 4]
        scalar.copy_(original - 0.002)
        minus = probe(tokens, depth=3)[0, 1, 4]
        scalar.copy_(original)
    assert g_alpha.abs() > 0
    torch.testing.assert_close(g_alpha, (plus - minus) / 0.004, rtol=0.02, atol=5e-6)


def test_scalar_calibration_uses_one_trainable_parameter():
    results = calibrate_tiny_scalar(updates=30)
    early, late = results["history"][0], results["history"][-1]
    assert results["trainable_parameters"] == 1
    assert abs(late["alpha"] - results["target_alpha"]) < 0.08
    assert late["normalized_logit_mse"] < 0.1 * early["normalized_logit_mse"]
    with pytest.raises(ValueError, match="initial_alpha"):
        LearnedDamping(1.0)
