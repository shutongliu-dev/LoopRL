from copy import deepcopy

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
)
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer
from transformers.masking_utils import create_causal_mask

from looprl.core import LoopConfig
from looprl.models.qwen35 import Qwen35LoopConfig, Qwen35LoopForCausalLM


@pytest.fixture
def dense_config():
    return Qwen3_5TextConfig(
        vocab_size=37,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"] * 2,
        linear_conv_kernel_dim=3,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        use_cache=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 1, 1],
        },
    )


def _paired_models(config, loops, mode, attention="eager"):
    torch.manual_seed(41)
    config._attn_implementation = attention
    dense = Qwen3_5ForCausalLM(config)
    loop_config = Qwen35LoopConfig.from_dense(config, LoopConfig(1, 3, loops, mode))
    loop_config._attn_implementation = attention
    loop = Qwen35LoopForCausalLM(loop_config)
    loop.load_state_dict(dense.state_dict(), strict=True)
    return dense, loop


@pytest.mark.parametrize("mode", ["naive", "damped"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen35_single_pass_is_exact(dense_config, mode, dtype):
    dense, loop = _paired_models(dense_config, 1, mode)
    dense.eval().to(dtype=dtype)
    loop.eval().to(dtype=dtype)
    ids = torch.tensor([[0, 5, 6], [3, 7, 9]])
    mask = ids.ne(0)
    with torch.no_grad():
        for cache in (False, True):
            first = dense(ids, attention_mask=mask, use_cache=cache)
            second = loop(ids, attention_mask=mask, use_cache=cache)
            assert torch.equal(second.logits, first.logits)
        new_tokens = torch.tensor([[5], [6]])
        total_mask = torch.cat([mask, torch.ones(2, 1, dtype=torch.bool)], dim=-1)
        first_next = dense(
            new_tokens,
            attention_mask=total_mask,
            use_cache=True,
            past_key_values=first.past_key_values,
        )
        second_next = loop(
            new_tokens,
            attention_mask=total_mask,
            use_cache=True,
            past_key_values=second.past_key_values,
        )
        assert torch.equal(second_next.logits, first_next.logits)


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("loops,mode", [(2, "naive"), (4, "damped")])
def test_qwen35_logical_hybrid_cache_and_generation(dense_config, loops, mode, attention):
    _, model = _paired_models(dense_config, loops, mode, attention)
    model.eval()
    ids = torch.tensor([[0, 0, 3, 4, 5, 6], [0, 9, 6, 3, 4, 5]])
    mask = ids.ne(0)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        reference = model(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        prefix = model(
            ids[:, :3], attention_mask=mask[:, :3], position_ids=pos[:, :3], use_cache=True
        )
        cache = prefix.past_key_values
        isolated = model(ids[:, :3], attention_mask=mask[:, :3], use_cache=True).past_key_values
        pieces = [prefix.logits]
        for idx in range(3, ids.shape[1]):
            step = model(
                ids[:, idx : idx + 1],
                attention_mask=mask[:, : idx + 1],
                position_ids=pos[:, idx : idx + 1],
                past_key_values=cache,
                use_cache=True,
            )
            pieces.append(step.logits)

        torch.testing.assert_close(
            torch.cat(pieces, dim=1)[mask], reference[mask], rtol=1e-5, atol=1e-6
        )
        assert cache.logical_to_physical == (0, *((1, 2) * loops), 3)
        assert cache.get_seq_length() == ids.shape[1]
        assert isolated.get_seq_length() == 3
        slots = {"keys": [], "values": [], "conv_states": [], "recurrent_states": []}
        for physical, slot in zip(cache.logical_to_physical, cache.layers, strict=True):
            if dense_config.layer_types[physical] == "linear_attention":
                assert isinstance(slot, LinearAttentionLayer)
                assert slot.conv_states.shape[-1] == dense_config.linear_conv_kernel_dim
                assert slot.recurrent_states.shape == (2, 4, 4, 4)
                slots["conv_states"].append(slot.conv_states)
                slots["recurrent_states"].append(slot.recurrent_states)
            else:
                assert isinstance(slot, DynamicLayer)
                assert slot.keys.shape[-2] == ids.shape[1]
                slots["keys"].append(slot.keys)
                slots["values"].append(slot.values)
        for values in slots.values():
            assert len(values) == loops + 1
            assert len({tensor.data_ptr() for tensor in values}) == len(values)
        assert not torch.equal(cache.layers[1].keys, cache.layers[3].keys)
        assert not torch.equal(cache.layers[2].recurrent_states, cache.layers[4].recurrent_states)
        cached = model.generate(ids, attention_mask=mask, max_new_tokens=3, use_cache=True)
        uncached = model.generate(ids, attention_mask=mask, max_new_tokens=3, use_cache=False)
        assert torch.equal(cached, uncached)


def test_qwen35_single_padded_sequence_preserves_valid_tokens(dense_config):
    _, model = _paired_models(dense_config, 2, "damped")
    model.eval()
    ids = torch.tensor([[0, 0, 4, 5, 6, 7]])
    mask = ids.ne(0)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        # The inactive embedding need not be zero in a pretrained checkpoint.
        model.model.embed_tokens.weight[0].fill_(0.25)
        padded = model(ids, attention_mask=mask, position_ids=pos, use_cache=True)
        plain = model(ids[:, 2:], use_cache=False)
        torch.testing.assert_close(padded.logits[:, 2:], plain.logits, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", ["naive", "damped"])
def test_shared_parameter_gradients_match_independent_unroll(dense_config, mode):
    dense, loop = _paired_models(dense_config, 2, mode)
    loop.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.tensor([[4, 5, 6, 7]])
    states = dense.model.embed_tokens(ids)
    pos = torch.arange(ids.shape[1]).unsqueeze(0)
    causal_mask = create_causal_mask(
        config=dense.config,
        inputs_embeds=states,
        attention_mask=None,
        past_key_values=None,
        position_ids=pos,
    )
    rotary = dense.model.rotary_emb(states, pos)
    copies = [deepcopy(dense.model.layers[i]) for i in (0, 1, 2, 1, 2, 3)]

    def call(layer, state):
        mask = causal_mask if layer.layer_type == "full_attention" else None
        return layer(state, position_embeddings=rotary, attention_mask=mask)

    states = call(copies[0], states)
    for first, second in [(1, 2), (3, 4)]:
        updated = call(copies[second], call(copies[first], states))
        states = torch.lerp(states, updated, 0.5) if mode == "damped" else updated
    expected = dense.lm_head(dense.model.norm(call(copies[5], states)))
    output = loop(ids, use_cache=False).logits
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
    output.square().sum().backward()
    expected.square().sum().backward()
    assert len(loop.model.layers) == dense_config.num_hidden_layers
    assert set(loop.state_dict()) == set(dense.state_dict())
    assert sum(p.numel() for p in loop.parameters()) == sum(p.numel() for p in dense.parameters())
    for layer_idx, call_indices in enumerate([(0,), (1, 3), (2, 4), (5,)]):
        gradients = [dict(copies[i].named_parameters()) for i in call_indices]
        for name, param in loop.model.layers[layer_idx].named_parameters():
            oracle = sum(mapping[name].grad for mapping in gradients)
            torch.testing.assert_close(param.grad, oracle, rtol=2e-4, atol=2e-6)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_qwen35_checkpoint_conversion_and_auto_reload(tmp_path, dense_config, wrapped, tied):
    import looprl.hf_registration  # noqa: F401

    torch.manual_seed(13)
    if wrapped:
        config = Qwen3_5Config(
            text_config=dense_config,
            tie_word_embeddings=tied,
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "num_heads": 2,
                "intermediate_size": 24,
                "out_hidden_size": 32,
                "num_position_embeddings": 16,
            },
        )
        original = Qwen3_5ForConditionalGeneration(config)
        text_model = original.model.language_model
    else:
        dense_config.tie_word_embeddings = tied
        original = Qwen3_5ForCausalLM(dense_config)
        text_model = original.model
    original.save_pretrained(tmp_path / "base")
    schedule = LoopConfig(1, 3, 2, "damped")
    model = Qwen35LoopForCausalLM.from_dense_pretrained(tmp_path / "base", schedule).eval()
    for name, expected in text_model.state_dict().items():
        assert torch.equal(model.model.state_dict()[name], expected)
    assert torch.equal(model.lm_head.weight, original.lm_head.weight)
    assert (model.lm_head.weight is model.model.embed_tokens.weight) is tied
    model.save_pretrained(tmp_path / "loop")
    saved_config = AutoConfig.from_pretrained(tmp_path / "loop")
    assert saved_config.architecture_fingerprint == model.config.architecture_fingerprint
    assert saved_config.loop_config == schedule
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path / "loop").eval()
    assert (loaded.lm_head.weight is loaded.model.embed_tokens.weight) is tied
    ids = torch.tensor([[4, 5, 6, 7]])
    with torch.no_grad():
        assert torch.equal(loaded(ids).logits, model(ids).logits)


def test_qwen35_rejects_missing_text_weights(tmp_path, dense_config):
    Qwen3_5ForCausalLM(dense_config).save_pretrained(tmp_path)
    weights_file = tmp_path / "model.safetensors"
    weights = load_file(weights_file)
    del weights["model.layers.0.linear_attn.conv1d.weight"]
    save_file(weights, weights_file)
    with pytest.raises(ValueError, match="Invalid Qwen3.5 text weights"):
        Qwen35LoopForCausalLM.from_dense_pretrained(tmp_path, LoopConfig(1, 3, 2, "damped"))


def test_qwen35_config_and_cache_rejection(dense_config):
    _, model = _paired_models(dense_config, 2, "damped")
    ids = torch.tensor([[3, 4, 5]])
    with pytest.raises(ValueError, match="eval mode"):
        model(ids, use_cache=True)
    model.eval()
    with pytest.raises(NotImplementedError, match="text-only"):
        model(ids, pixel_values=torch.zeros(1))
    with pytest.raises(ValueError, match="2-D text position"):
        model(ids, position_ids=torch.zeros(4, 1, 3, dtype=torch.long))
    with pytest.raises(TypeError, match="logical hybrid cache"):
        model(ids, use_cache=True, past_key_values=DynamicCache())
    with pytest.raises(ValueError, match="left padding"):
        model(ids, attention_mask=torch.tensor([[1, 1, 0]]), use_cache=True)
    with pytest.raises(NotImplementedError, match="cache"):
        model.generate(ids, use_cache=True, cache_implementation="static", max_new_tokens=2)
    with torch.no_grad():
        data = model(ids, use_cache=True)
        with pytest.raises(NotImplementedError, match="requires one token"):
            model(ids, use_cache=True, past_key_values=data.past_key_values)
        model.config.loop = vars(LoopConfig(1, 3, 4, "damped"))
        with pytest.raises(ValueError, match="different model or loop configuration"):
            model(ids[:, -1:], use_cache=True, past_key_values=data.past_key_values)
    with pytest.raises(ValueError, match="Gated DeltaNet"):
        Qwen35LoopConfig(layer_types=["full_attention"], num_hidden_layers=1)
