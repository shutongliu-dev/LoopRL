import hashlib
import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from looprl.core import LoopConfig, architecture_fingerprint
from looprl.models.qwen3 import Qwen3LoopForCausalLM
from looprl.research.depth import _manifest, enumerate_cases, run
from looprl.research.depth_plots import pareto_frontier


def score_test(texts, answers, truncated):
    return [
        {"correct": text == answer, "status": "test_exact"}
        for text, answer in zip(texts, answers, strict=True)
    ]


def test_fixed_alpha_is_explicit_and_preserves_default_fingerprint():
    legacy = {
        "start_layer": 1,
        "end_layer": 3,
        "num_loops": 2,
        "mode": "damped",
        "damping_alpha": 0.5,
    }
    old_data = {"contract_version": 1, "qwen3": {}, "loop": legacy}
    expected = hashlib.sha256(
        json.dumps(old_data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert architecture_fingerprint({}, LoopConfig(**legacy)) == expected
    assert LoopConfig(1, 3, 1, "damped", 0.5, "fixed").should_damp
    with pytest.raises(ValueError, match="Fixed damping"):
        LoopConfig(1, 3, 2, "damped", 0, "fixed")


def test_fixed_alpha_changes_k1_and_cached_matches(tiny_config):
    model = Qwen3LoopForCausalLM(tiny_config()).eval()
    tokens = torch.tensor([[4, 7, 8, 9]])
    schedule = LoopConfig(1, 3, 1, "damped", 0.5, "fixed")
    with torch.no_grad():
        normal = model(tokens, use_cache=False).logits
        model.config.loop = schedule.to_dict()
        damped = model(tokens, use_cache=False).logits
        prefill = model(tokens[:, :-1], use_cache=True)
        decode = model(tokens[:, -1:], use_cache=True, past_key_values=prefill.past_key_values)
    assert not torch.equal(damped, normal)
    torch.testing.assert_close(decode.logits[:, -1], damped[:, -1], rtol=1e-5, atol=1e-6)


def test_tiny_depth_sweep_records_missing_and_estimates_flops_if_requested(tiny_config, tmp_path):
    model = Qwen3LoopForCausalLM(tiny_config())
    model.generation_config.return_dict_in_generate = True
    model.save_pretrained(tmp_path / "checkpoint")
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "solve": 3, "one": 4}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="[EOS]", pad_token="[PAD]")
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    data = [
        {"id": "x", "prompt": "solve", "answer": "one"},
        {"id": "y", "prompt": "solve one", "answer": "one"},
    ]
    (tmp_path / "examples.jsonl").write_text("\n".join(map(json.dumps, data)), encoding="utf-8")
    cfg = {
        "checkpoints": [0, 50],
        "loop_counts": [1, 2],
        "datasets": ["test"],
        "damping_modes": ["fixed", "inverse_depth", "none"],
        "fixed_alpha": 0.5,
        "loop_block": [1, 3],
        "checkpoint_paths": {"0": "checkpoint"},
        "dataset_paths": {"test": "examples.jsonl"},
        "tokenizer": "tokenizer",
        "batch_size": 2,
        "max_new_tokens": 2,
        "dtype": "float32",
        "seed": 7,
        "estimate_flops": True,
        "verifier": f"{__name__}:score_test",
    }
    manifest = _manifest(enumerate_cases(cfg, tmp_path))
    assert len(manifest) == 12
    assert sum(x["status"] == "missing_checkpoint" for x in manifest) == 6
    results = run(cfg, tmp_path, tmp_path / "results", device_name="cpu")
    assert len(results) == 6 and all(x["n"] == 2 for x in results)
    assert all(x["peak_allocated_bytes"] is None for x in results)
    assert all(x["inference_flops"] > 0 and x["generated_tokens_per_second"] > 0 for x in results)
    assert len(json.loads((tmp_path / "results/error_transitions.json").read_text())) == 3


def test_pareto_ties_exclude_strictly_dominated_points():
    rows = [{"latency": t, "accuracy": a} for t, a in [(1, 0.5), (2, 0.5), (1, 0.4), (3, 0.6)]]
    assert pareto_frontier(rows, "latency") == [rows[0], rows[3]]
