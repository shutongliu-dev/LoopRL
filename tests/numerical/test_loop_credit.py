import copy

import pytest
import torch
import torch.nn.functional as F
from transformers.masking_utils import create_causal_mask

from looprl.core import LoopConfig
from looprl.models.qwen3 import Qwen3LoopForCausalLM
from looprl.research.loop_credit import probe_loop_credit


def make_model(tiny_config, schedule, attention="eager"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        config = tiny_config(schedule.to_dict())
        config._attn_implementation = attention
        return Qwen3LoopForCausalLM(config).eval()


@pytest.mark.parametrize(
    ("schedule", "attention"),
    [
        (LoopConfig(1, 3), "eager"),
        (LoopConfig(1, 3, 4, "damped"), "eager"),
        (LoopConfig(1, 3, 4, "damped", 0.4, "fixed"), "sdpa"),
        (LoopConfig(0, 4, 2), "eager"),
    ],
)
def test_final_replay_matches_native_hf_with_shift_and_padding(tiny_config, schedule, attention):
    model = make_model(tiny_config, schedule, attention)
    ids = torch.tensor([[0, 5, 11, 8, 3], [4, 1, 7, 5, 0]])
    mask = ids.ne(0)
    positions = mask.cumsum(-1).sub(1).clamp_min(0)
    labels = torch.tensor([[-100, 5, -100, 8, 3], [-100, 1, -100, 5, 0]])

    report = probe_loop_credit(
        model,
        ids,
        labels=labels,
        attention_mask=mask,
        position_ids=positions,
        readout_chunk_size=1,
    )
    assert report.target_positions.tolist() == [[0, 3], [0, 4], [1, 1], [1, 3]]
    assert report.target_ids.tolist() == [8, 3, 1, 5]
    assert report.hidden_states is None
    assert len(report.readouts) == schedule.num_loops + 1
    assert report.readouts[0].log_prob_delta is None
    batch, target = report.target_positions.T
    with torch.inference_mode():
        logits = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    expected_logits = logits[batch, target - 1].float()
    expected_scores = F.log_softmax(expected_logits, dim=-1)[torch.arange(4), report.target_ids]
    torch.testing.assert_close(report.readouts[-1].target_log_probs, expected_scores)
    torch.testing.assert_close(report.readouts[-1].top1_token_ids, expected_logits.argmax(dim=-1))
    total_delta = sum(step.log_prob_delta for step in report.readouts[1:])
    torch.testing.assert_close(
        total_delta, report.readouts[-1].target_log_probs - report.readouts[0].target_log_probs
    )
    assert report.summary()["target_tokens_per_sequence"] == [2, 2]


def test_actual_boundaries_follow_same_alpha_across_all_passes(tiny_config):
    schedule = LoopConfig(1, 3, 4, "damped")
    model = make_model(tiny_config, schedule)
    ids = torch.tensor([[3, 4, 5, 6]])
    result = probe_loop_credit(model, ids, return_hidden_states=True)
    assert result.hidden_states is not None
    decoder = model.model
    positions = torch.arange(ids.shape[1]).unsqueeze(0)
    with torch.inference_mode():
        mask = create_causal_mask(
            config=model.config,
            inputs_embeds=decoder.embed_tokens(ids),
            attention_mask=None,
            past_key_values=None,
            position_ids=positions,
        )
        rotary = decoder.rotary_emb(result.hidden_states[0], positions)
        # Each shorter readout is taken inside this K=4 run and uses alpha=1/4.
        for current, observed_next in zip(
            result.hidden_states[:-1], result.hidden_states[1:], strict=True
        ):
            block_result = current
            for layer in decoder.layers[schedule.start_layer : schedule.end_layer]:
                block_result = layer(block_result, attention_mask=mask, position_embeddings=rotary)
            expected = current + 0.25 * (block_result - current)
            torch.testing.assert_close(observed_next, expected)


def test_does_not_change_model_config_parameters_or_gradients(tiny_config):
    model = make_model(tiny_config, LoopConfig(1, 3, 2))
    settings = copy.deepcopy(model.config.to_dict())
    weights = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    param = next(model.parameters())
    param.grad = torch.ones_like(param)
    target_grad = param.grad
    report = probe_loop_credit(model, torch.tensor([[2, 3, 4]]))
    assert report.readouts[-1].target_log_probs.device.type == "cpu"
    assert not report.readouts[-1].target_log_probs.requires_grad
    assert param.grad is target_grad
    assert model.config.to_dict() == settings
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, weights[key], rtol=0.0, atol=0.0)


def test_hooks_removed_on_forward_failure(tiny_config, monkeypatch):
    model = make_model(tiny_config, LoopConfig(1, 3, 2))
    modules = list(model.model.layers)
    saved = [dict(module._forward_pre_hooks) for module in modules]

    def fail_forward(*args, **kwargs):
        raise RuntimeError("intentional forward failure")

    monkeypatch.setattr(model.model, "forward", fail_forward)
    with pytest.raises(RuntimeError, match="intentional forward failure"):
        probe_loop_credit(model, torch.tensor([[2, 3, 4]]))
    assert [dict(module._forward_pre_hooks) for module in modules] == saved


def test_rejects_training_mode_and_empty_target_rows(tiny_config):
    model = make_model(tiny_config, LoopConfig(1, 3, 2))
    ids = torch.tensor([[2, 3, 4], [3, 4, 5]])
    labels = torch.tensor([[-100, 3, 4], [-100, -100, -100]])
    with pytest.raises(ValueError, match="Every sequence"):
        probe_loop_credit(model, ids, labels=labels)
    model.train()
    with pytest.raises(ValueError, match="eval-mode"):
        probe_loop_credit(model, ids)
