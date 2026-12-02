import pytest
import torch
from transformers.cache_utils import DynamicCache

from looprl.core import LoopConfig
from looprl.models.qwen3 import Qwen3LoopForCausalLM


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
@pytest.mark.parametrize("k,mode", [(1, "damped"), (2, "naive"), (4, "damped")])
def test_batched_cached_decode(tiny_config, k, mode, impl):
    torch.manual_seed(23)
    schedule = LoopConfig(1, 3, k, mode)
    config = tiny_config(vars(schedule))
    config._attn_implementation = impl
    model = Qwen3LoopForCausalLM(config).eval()
    ids = torch.tensor([[0, 0, 3, 4, 5, 6, 7], [0, 9, 6, 3, 4, 5, 8]])
    mask = ids.ne(0)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        reference = model(ids, attention_mask=mask, position_ids=pos, use_cache=False)
        for split in (3, 5):
            first = model(
                ids[:, :split],
                attention_mask=mask[:, :split],
                position_ids=pos[:, :split],
                use_cache=True,
            )
            cache = first.past_key_values
            separate = model(
                ids[:, :split],
                attention_mask=mask[:, :split],
                position_ids=pos[:, :split],
                use_cache=True,
            ).past_key_values
            parts = [first.logits]
            for offset in range(split, ids.size(1)):
                decoded = model(
                    ids[:, offset : offset + 1],
                    attention_mask=mask[:, : offset + 1],
                    position_ids=pos[:, offset : offset + 1],
                    use_cache=True,
                    past_key_values=cache,
                )
                parts.append(decoded.logits)
            actual = torch.cat(parts, dim=1)
            torch.testing.assert_close(actual[mask], reference.logits[mask], rtol=1e-5, atol=1e-6)
            assert separate.get_seq_length() == split
            assert len(cache.layers) == len(schedule.logical_layers(config.num_hidden_layers))
            for field in ("keys", "values"):
                slots = [getattr(layer, field) for layer in cache.layers]
                assert all(t.shape[-2] == ids.size(1) for t in slots)
                assert len({t.data_ptr() for t in slots}) == len(slots)
            if k > 1:
                assert not torch.equal(cache.layers[1].keys, cache.layers[3].keys)


def test_generation_and_cache_rejection(tiny_config):
    torch.manual_seed(3)
    config = tiny_config(vars(LoopConfig(1, 3, 2, "damped")))
    model = Qwen3LoopForCausalLM(config).eval()
    ids = torch.tensor([[5, 6, 7]])
    cached = model.generate(ids, max_new_tokens=4, use_cache=True)
    uncached = model.generate(ids, max_new_tokens=4, use_cache=False)
    assert torch.equal(cached, uncached)
    with pytest.raises(TypeError, match="requires its own"):
        model(ids, use_cache=True, past_key_values=DynamicCache())
    other = Qwen3LoopForCausalLM(config).eval()
    with pytest.raises(ValueError, match="different model"):
        other(ids, use_cache=True, past_key_values=model.model.new_loop_cache())
    with pytest.raises(NotImplementedError, match="dynamic cache"):
        model.generate(ids, max_new_tokens=2, use_cache=True, cache_implementation="static")
    with pytest.raises(NotImplementedError, match="greedy search and sampling"):
        model.generate(ids, max_new_tokens=2, num_beams=2, use_cache=True)
    with pytest.raises(ValueError, match="only supported in eval"):
        model.train()(ids, use_cache=True)
