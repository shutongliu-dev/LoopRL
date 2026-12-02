from copy import deepcopy

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.masking_utils import create_causal_mask

import looprl.hf_registration  # noqa: F401
from looprl.core import LoopConfig
from looprl.models.qwen3 import Qwen3LoopForCausalLM


def dense(tiny_config, tied=False):
    fields = tiny_config(tie_word_embeddings=tied).to_dict()
    for key in ("model_type", "loop"):
        fields.pop(key)
    config = Qwen3Config.from_dict(fields)
    config._attn_implementation = "eager"
    return Qwen3ForCausalLM(config)


@pytest.mark.parametrize("contract", [None, "naive", "damped"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dense_exact(tiny_config, contract, dtype):
    torch.manual_seed(5)
    baseline = dense(tiny_config).eval().to(dtype)
    loop = None if contract is None else vars(LoopConfig(1, 3, 1, contract))
    config = tiny_config(loop)
    config._attn_implementation = "eager"
    model = Qwen3LoopForCausalLM(config).eval().to(dtype)
    model.load_state_dict(baseline.state_dict(), strict=True)
    tokens = torch.tensor([[0, 0, 5, 6, 7], [0, 9, 6, 8, 4]])
    with torch.no_grad():
        original = baseline(tokens, attention_mask=tokens.ne(0)).logits
        modified = model(tokens, attention_mask=tokens.ne(0)).logits
    torch.testing.assert_close(modified, original, rtol=0, atol=0)


@pytest.mark.parametrize("tied", [False, True])
def test_dense_load_and_hf_roundtrip(tiny_config, tmp_path, tied):
    torch.manual_seed(13)
    base_path = tmp_path / "dense"
    path = tmp_path / "loop"
    baseline = dense(tiny_config, tied)
    baseline.save_pretrained(base_path)
    schedule = LoopConfig(1, 3, 4, "damped")
    model, diagnostic = Qwen3LoopForCausalLM.from_dense_pretrained(
        base_path, schedule, attn_implementation="eager", output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not diagnostic[key]
    assert baseline.state_dict().keys() == model.state_dict().keys()
    for name, tensor in baseline.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[name], rtol=0, atol=0)
    assert (model.lm_head.weight is model.model.embed_tokens.weight) is tied
    model.save_pretrained(path)
    restored = AutoModelForCausalLM.from_pretrained(path, attn_implementation="eager")
    assert isinstance(restored, Qwen3LoopForCausalLM)
    assert restored.config.architecture_fingerprint == model.config.architecture_fingerprint
    assert restored.config.loop_config == schedule
    ids = torch.tensor([[5, 6, 7, 9]])
    torch.testing.assert_close(model(ids).logits, restored(ids).logits, rtol=0, atol=0)


def unrolled_oracle(model, tokens, mask, positions, k, mode):
    """Each use owns an independent parameter copy for gradient attribution."""
    runtime = model.model
    ids = [0] + [1, 2] * k + [3]
    layers = [deepcopy(runtime.layers[i]) for i in ids]
    state = runtime.embed_tokens(tokens)
    causal_mask = create_causal_mask(
        config=model.config,
        inputs_embeds=state,
        attention_mask=mask,
        past_key_values=None,
        position_ids=positions,
    )
    rope = runtime.rotary_emb(state, positions)

    def apply(layer, hidden):
        return layer(hidden, attention_mask=causal_mask, position_embeddings=rope)

    state = apply(layers[0], state)
    for i in range(k):
        after = apply(layers[2 + 2 * i], apply(layers[1 + 2 * i], state))
        state = state + (after - state) * (1 / k) if mode == "damped" else after
    state = apply(layers[-1], state)
    return model.lm_head(runtime.norm(state)), list(zip(ids, layers))


@pytest.mark.parametrize("k,mode", [(2, "naive"), (2, "damped"), (4, "damped")])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_reference_gradients(tiny_config, k, mode, checkpointing):
    torch.manual_seed(9)
    config = tiny_config(vars(LoopConfig(1, 3, k, mode)))
    config._attn_implementation = "eager"
    model = Qwen3LoopForCausalLM(config).train()
    oracle = deepcopy(model)
    if checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    ids = torch.tensor([[0, 5, 6, 7], [3, 4, 9, 8]])
    mask = ids.ne(0)
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    check_params = tuple(model.parameters())
    calls = []
    hooks = []
    for index, layer in enumerate(model.model.layers):
        param = layer.self_attn.q_proj.weight
        hooks.append(
            layer.register_forward_pre_hook(
                lambda _layer, _inputs, i=index, ptr=param.data_ptr(): calls.append((i, ptr))
            )
        )
    actual = model(ids, attention_mask=mask, position_ids=positions).logits
    for hook in hooks:
        hook.remove()
    assert calls == [
        (i, model.model.layers[i].self_attn.q_proj.weight.data_ptr())
        for i in config.loop_config.logical_layers(config.num_hidden_layers)
    ]
    assert len(check_params) == len(tuple(oracle.parameters()))
    assert sum(p.numel() for p in check_params) == sum(
        p.numel() for p in dense(tiny_config).parameters()
    )

    expected, clones = unrolled_oracle(oracle, ids, mask, positions, k, mode)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    actual[mask].square().mean().backward()
    expected[mask].square().mean().backward()
    for name, param in model.named_parameters():
        if name.startswith("model.layers."):
            _, _, physical_id, subpath = name.split(".", maxsplit=3)
            grad = sum(
                layer.get_parameter(subpath).grad for i, layer in clones if i == int(physical_id)
            )
        else:
            grad = oracle.get_parameter(name).grad
        torch.testing.assert_close(param.grad, grad, rtol=2e-4, atol=2e-6, msg=name)


@pytest.mark.parametrize("mode", ["naive", "damped"])
def test_bfloat16_forward(tiny_config, mode):
    torch.manual_seed(11)
    config = tiny_config(vars(LoopConfig(1, 3, 4, mode)))
    config._attn_implementation = "eager"
    reference = Qwen3LoopForCausalLM(config).eval()
    model = deepcopy(reference).to(torch.bfloat16)
    ids = torch.tensor([[5, 6, 7], [4, 3, 11]])
    positions = torch.arange(3).unsqueeze(0)
    with torch.no_grad():
        expected, _ = unrolled_oracle(reference, ids, None, positions, 4, mode)
        actual = model(ids).logits.float()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
