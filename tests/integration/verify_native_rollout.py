"""Check native vLLM registration, Paged KV, and HF prefill/decode parity on an H100."""

import argparse
import json
import os
from pathlib import Path

import torch
from native_fixture import make_checkpoint


def inspect_model(model):
    from vllm.model_executor.layers.attention import Attention

    attention = {
        layer.layer_name: layer for layer in model.modules() if isinstance(layer, Attention)
    }
    expected = tuple(model.logical_attention_names)
    assert set(attention) == set(expected)
    slots = [attention[name].kv_cache for name in expected]
    assert all(slot.numel() for slot in slots)
    assert len({slot.data_ptr() for slot in slots}) == len(slots)
    return {
        "executor": type(model).__name__,
        "fingerprint": model.architecture_fingerprint,
        "physical_layers": len(model.model.layers),
        "logical_kv_slots": len(slots),
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }


def score(hf, token_ids):
    ids = torch.tensor([token_ids], device="cuda")
    with torch.inference_mode():
        logits = hf(ids, use_cache=False).logits[0, :-1].float()
    return logits.log_softmax(-1).cpu()


def validate(path, loops, mode):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams

    hf = make_checkpoint(path / "model", loops, mode).cuda()
    expected_count = sum(p.numel() for p in hf.parameters())
    llm = LLM(
        model=str(path / "model"),
        dtype="bfloat16",
        model_impl="vllm",
        tensor_parallel_size=1,
        attention_backend="FLASH_ATTN",
        max_logprobs=-1,
        max_model_len=64,
        max_num_batched_tokens=128,
        max_num_seqs=8,
        kv_cache_memory_bytes=32 * 1024 * 1024,
        enforce_eager=True,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        logprobs_mode="raw_logprobs",
        seed=113,
    )
    [metadata] = llm.apply_model(inspect_model)
    assert metadata["executor"] == "LoopQwen3ForCausalLM"
    assert metadata["fingerprint"] == hf.config.architecture_fingerprint
    assert metadata["physical_layers"] == 4
    assert metadata["logical_kv_slots"] == 4 + (loops - 1) * 2
    assert metadata["parameter_count"] == expected_count

    generator = torch.Generator().manual_seed(901)
    lengths = [4, 6, 10, 16, 22, 28, 36, 12] * 4
    prompts = [torch.randint(4, 64, (n,), generator=generator).tolist() for n in lengths]
    prompts.append(prompts[0][:])
    outputs = llm.generate(
        [{"prompt_token_ids": tokens} for tokens in prompts],
        SamplingParams(
            max_tokens=7,
            temperature=0,
            logprobs=-1,
            prompt_logprobs=-1,
            ignore_eos=True,
        ),
        use_tqdm=False,
    )
    prefill, decode = [], []
    for ids, out in zip(prompts, outputs, strict=True):
        sampled = out.outputs[0]
        response = list(sampled.token_ids)
        tokens = ids + response
        expected = score(hf, tokens)
        vocab = hf.config.vocab_size
        raw = torch.tensor(
            [
                [options[i].logprob for i in range(vocab)]
                for options in [*out.prompt_logprobs[1:], *sampled.logprobs]
            ]
        )
        labels = torch.tensor(tokens[1:])
        split = len(ids) - 1
        prefill.append((expected[:split], raw[:split], labels[:split]))
        decode.append((expected[split:], raw[split:], labels[split:]))
    assert outputs[0].outputs[0].token_ids == outputs[-1].outputs[0].token_ids
    for phase, records in (("prefill", prefill), ("decode", decode)):
        expected, observed, labels = (torch.cat(part) for part in zip(*records, strict=True))
        chosen = (expected - observed).gather(-1, labels[:, None]).flatten()
        delta = chosen.abs()
        metrics = {
            "mean": delta.mean().item(),
            "median": delta.median().item(),
            "p95": delta.quantile(0.95).item(),
            "p99": delta.quantile(0.99).item(),
            "max": delta.max().item(),
            "ratio_min": chosen.exp().min().item(),
            "ratio_max": chosen.exp().max().item(),
            "mean_forward_kl": (expected.exp() * (expected - observed)).sum(-1).mean().item(),
            "top1_agreement": (expected.argmax(-1) == observed.argmax(-1)).float().mean().item(),
            "total_tokens": delta.numel(),
        }
        metadata[phase] = metrics
        print(f"{phase}: {json.dumps(metrics)}", flush=True)
        assert metrics["mean"] <= 0.02 and metrics["p99"] <= 0.10 and metrics["max"] <= 0.25, (
            metrics
        )
        assert metrics["mean_forward_kl"] <= 0.005 and metrics["top1_agreement"] >= 0.98, metrics
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loops", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--mode", choices=("naive", "damped"), required=True)
    args = parser.parse_args()
    result = validate(args.output, args.loops, args.mode)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
