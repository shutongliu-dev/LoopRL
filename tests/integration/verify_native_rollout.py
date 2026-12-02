"""Check native vLLM registration, Paged KV, and HF prefill/decode parity on an H100."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from native_fixture import make_checkpoint

from looprl.diagnostics.metrics import (
    compare_log_probs,
    cross_runtime_failures,
    flatten_distribution_metrics,
    normalize_logits,
)
from looprl.diagnostics.trace import Qwen3Tracer, compare_boundaries, select_boundary_rows
from looprl.diagnostics.trajectory import TokenTrajectory, score_hf_trajectory


def inspect_model(model):
    from vllm.model_executor.layers.attention import Attention

    attention = {
        layer.layer_name: layer for layer in model.modules() if isinstance(layer, Attention)
    }
    expected = getattr(model, "logical_attention_names", tuple(attention))
    assert set(attention) == set(expected)
    slots = [attention[name].kv_cache for name in expected]
    assert all(slot.numel() for slot in slots)
    assert len({slot.data_ptr() for slot in slots}) == len(slots)
    return {
        "executor": type(model).__name__,
        "fingerprint": getattr(model, "architecture_fingerprint", None),
        "physical_layers": len(model.model.layers),
        "logical_kv_slots": len(slots),
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }


def score(hf, token_ids):
    ids = torch.tensor([token_ids], device="cuda")
    with torch.inference_mode():
        logits = hf(ids, use_cache=False).logits[0, :-1].float()
    return logits.log_softmax(-1).cpu()


def _raw_log_probs(out, vocab):
    return torch.tensor(
        [
            [options[i].logprob for i in range(vocab)]
            for options in [*out.prompt_logprobs[1:], *out.outputs[0].logprobs]
        ]
    )


def _attach_tracer(model):
    if hasattr(model, "_looprl_diagnostic_tracer"):
        raise RuntimeError("Native diagnostics tracer is already installed")
    model._looprl_diagnostic_tracer = Qwen3Tracer(model, backend="vllm").__enter__()


def _detach_tracer(model):
    tracer = model._looprl_diagnostic_tracer
    tracer.close()
    del model._looprl_diagnostic_tracer
    return tracer.frames


def trace_single_trajectory(hf, llm, prompt, sampling):
    """Capture exact logical hook boundaries on one unpadded native trajectory."""
    llm.apply_model(_attach_tracer)
    try:
        [out] = llm.generate([{"prompt_token_ids": prompt}], sampling, use_tqdm=False)
    finally:
        [native] = llm.apply_model(_detach_tracer)
    tokens = prompt + list(out.outputs[0].token_ids)
    ids = torch.tensor([tokens], device="cuda")
    trajectory = TokenTrajectory(ids, torch.ones_like(ids, dtype=torch.bool), len(prompt))
    hf_frames = score_hf_trajectory(hf, trajectory, cached=False)
    hf_cached = score_hf_trajectory(hf, trajectory, cached=True)
    raw = _raw_log_probs(out, hf.config.vocab_size)
    split = len(prompt)
    frames = [hf_frames.prefill, *hf_frames.decode]
    if len(native) != len(frames):
        raise RuntimeError("Native forward count differs from the fixed trajectory")

    layer_errors = {"prefill": [], "decode": []}
    for index, (native_frame, frame, cached) in enumerate(
        zip(native, frames, [hf_cached.prefill, *hf_cached.decode], strict=True)
    ):
        phase = "prefill" if index == 0 else "decode"
        n_rows = split if index == 0 else 1
        aligned = select_boundary_rows(native_frame, torch.ones(n_rows, dtype=torch.bool))
        assert frame.hidden is not None and cached.hidden is not None
        layer_errors[phase].append(
            {
                "hf_uncached_vs_native_cached": [
                    asdict(row) for row in compare_boundaries(frame.hidden, aligned)
                ],
                "hf_cached_vs_native_cached": [
                    asdict(row) for row in compare_boundaries(cached.hidden, aligned)
                ],
            }
        )

    uncached_logits = torch.cat([frame.logits for frame in frames], dim=1)[0]
    cached_logits = torch.cat(
        [frame.logits for frame in [hf_cached.prefill, *hf_cached.decode]], 1
    )[0]
    result = {"token_ids": tokens, "logical_kv_slots_hf": hf_cached.logical_cache_slots}
    for phase, region in (("prefill", slice(0, split)), ("decode", slice(split, None))):
        labels = hf_frames.labels[0, region]
        result[phase] = {
            "hf_uncached_vs_native_cached": flatten_distribution_metrics(
                compare_log_probs(normalize_logits(uncached_logits[region]), raw[region], labels)
            ),
            "hf_cached_vs_native_cached": flatten_distribution_metrics(
                compare_log_probs(normalize_logits(cached_logits[region]), raw[region], labels)
            ),
            "hidden_by_forward": layer_errors[phase],
        }
    return result


def validate(
    path: Path,
    loops: int,
    mode: str,
    *,
    dtype: str = "bfloat16",
    attention_backend: str | None = None,
    trace: bool = False,
    fixed_token: int | None = None,
) -> dict[str, object]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams

    torch_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    attention_backend = attention_backend or (
        "FLASH_ATTN" if dtype == "bfloat16" else "TRITON_ATTN"
    )
    hf = make_checkpoint(path / "model", loops, mode, dtype=torch_dtype).cuda()
    expected_count = sum(p.numel() for p in hf.parameters())
    llm = LLM(
        model=str(path / "model"),
        dtype=dtype,
        model_impl="vllm",
        tensor_parallel_size=1,
        attention_backend=attention_backend,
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
    assert metadata["executor"] == (
        "Qwen3ForCausalLM" if mode == "dense" else "LoopQwen3ForCausalLM"
    )
    assert metadata["fingerprint"] == getattr(hf.config, "architecture_fingerprint", None)
    assert metadata["physical_layers"] == 4
    assert metadata["logical_kv_slots"] == 4 + (loops - 1) * 2
    assert metadata["parameter_count"] == expected_count
    metadata.update(
        dtype=dtype,
        attention_backend=attention_backend,
        loops=loops,
        mode=mode,
        fixed_continuation_token=fixed_token,
    )

    generator = torch.Generator().manual_seed(901)
    lengths = [4, 6, 10, 16, 22, 28, 36, 12] * 4
    prompts = [torch.randint(4, 64, (n,), generator=generator).tolist() for n in lengths]
    prompts.append(prompts[0][:])
    sampling = SamplingParams(
        max_tokens=7,
        temperature=0,
        logprobs=-1,
        prompt_logprobs=-1,
        ignore_eos=True,
        allowed_token_ids=[fixed_token] if fixed_token is not None else None,
    )
    outputs = llm.generate(
        [{"prompt_token_ids": tokens} for tokens in prompts], sampling, use_tqdm=False
    )
    prefill, decode = [], []
    for ids, out in zip(prompts, outputs, strict=True):
        sampled = out.outputs[0]
        response = list(sampled.token_ids)
        if fixed_token is not None and response != [fixed_token] * sampling.max_tokens:
            raise RuntimeError("Native continuation did not match the fixed teacher-forced tokens")
        tokens = ids + response
        expected = score(hf, tokens)
        vocab = hf.config.vocab_size
        raw = _raw_log_probs(out, vocab)
        labels = torch.tensor(tokens[1:])
        split = len(ids) - 1
        prefill.append((expected[:split], raw[:split], labels[:split]))
        decode.append((expected[split:], raw[split:], labels[split:]))
    assert outputs[0].outputs[0].token_ids == outputs[-1].outputs[0].token_ids
    metadata["gate_failures"] = {}
    for phase, records in (("prefill", prefill), ("decode", decode)):
        expected, observed, labels = (torch.cat(part) for part in zip(*records, strict=True))
        raw_metrics = compare_log_probs(expected, observed, labels)
        metrics = flatten_distribution_metrics(raw_metrics)
        metadata[phase] = metrics
        failures = cross_runtime_failures(raw_metrics)
        if failures:
            metadata["gate_failures"][phase] = failures
        print(f"{phase}: {json.dumps(metrics)}", flush=True)
    if trace:
        metadata["single_trajectory"] = trace_single_trajectory(hf, llm, prompts[4], sampling)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loops", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--mode", choices=("dense", "naive", "damped"), required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--attention-backend")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--fixed-token", type=int, choices=range(4, 64))
    args = parser.parse_args()
    if args.mode == "dense" and args.loops != 1:
        parser.error("Dense baseline requires --loops 1")
    result = validate(
        args.output,
        args.loops,
        args.mode,
        dtype=args.dtype,
        attention_backend=args.attention_backend,
        trace=args.trace,
        fixed_token=args.fixed_token,
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["gate_failures"]:
        raise SystemExit(f"Strict parity gates failed: {result['gate_failures']}")
    print(f"Strict parity gates passed. Report: {args.output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
