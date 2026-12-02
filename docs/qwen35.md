# Qwen3.5 Hugging Face text reference

The `qwen3_5_loop` adapter runs a dense Qwen3.5 text checkpoint with a fixed shared layer range. It uses the upstream Qwen3.5 decoder layers, including gated full attention and Gated DeltaNet. LoopRL retains one parameter set per physical layer. The logical schedule repeats only the calls. Naive and inverse-depth damping (`alpha = 1/K`) use the same schedule contract as Qwen3. [Transformers 5.6.2 model source](https://github.com/huggingface/transformers/blob/v5.6.2/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

## Load and train

```python
from looprl.core import LoopConfig
from looprl.models.qwen35 import Qwen35LoopForCausalLM

model = Qwen35LoopForCausalLM.from_dense_pretrained(
    "/path/to/qwen3.5-checkpoint",
    LoopConfig(start_layer=12, end_layer=16, num_loops=2, mode="damped"),
    local_files_only=True,
    attn_implementation="sdpa",
)
model.train()
result = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
result.loss.backward()
```

The loader accepts either a `qwen3_5_text` checkpoint or the dense `qwen3_5` conditional-generation wrapper used by the 9B Base release. With the wrapper, it loads `model.language_model.*` as text decoder weights and discards the vision tower and MTP parameters. It checks loading errors and preserves the source's embedding tying. `save_pretrained` writes the canonical text parameter names. Import `looprl.hf_registration` before loading the result with an HF auto class. Use the source checkpoint's text tokenizer.

## Cache and position contract

The architecture fingerprint includes physical layer kinds, attention and linear-state dimensions, RoPE settings, and the loop schedule. Each cache belongs to one model instance and fingerprint. Create a fresh cache for each request or checkpoint change.

| Logical layer kind | State | Lifetime |
| --- | --- | --- |
| Full attention | Upstream `DynamicLayer` K/V tensors | Prefill appends the prefix. Decode appends a key and value per token. |
| Gated DeltaNet | Upstream `LinearAttentionLayer` convolution and recurrent tensors | Prefill initializes both. Decode consumes and updates both for each token. |

The layer's physical ID stays constant across repeats. The cache adapter maps its writes and its direct Gated DeltaNet tensor reads to the current logical slot. Text position IDs stay token-relative across repeats. The backend accepts 2-D text masks and 2-D position IDs. Cached batched generation uses left padding, a full prefix mask, and one token per decode call. The pinned upstream Gated DeltaNet layer would initialize from an empty state for cached chunks larger than one token, so the adapter rejects that case. [Transformers 5.6.2 cache source](https://github.com/huggingface/transformers/blob/v5.6.2/src/transformers/cache_utils.py)

The supported reference path is eager or SDPA, uncached training, and cached or uncached greedy generation and sampling. Explicitly unsupported inputs include images, video and spatial position IDs. Static, offloaded and foreign caches, beam or assisted decoding, quantized checkpoints, and non-hybrid layer configurations are outside this adapter's contract. Training cache is disabled to keep mutable state out of gradient recomputation.

## Evidence and remaining validation

Tiny CPU tests exercise exact single-pass equivalence with the upstream text model in FP32 and BF16, shared gradients against independent unrolling, one state slot per logical call, padded cached decode against uncached forward, batch generation, and dense/text-from-wrapper conversion followed by auto-class reload. Run `python -m pytest -q tests/numerical/test_qwen35_hf.py` with the project HF dependencies.

The Qwen3.5-9B-Base snapshot at revision `68c46c4b3498877f3ef123c856ecfde50c39f404` passed all four official shard SHA-256 checks, Safetensors index validation for 775 entries, and CPU configuration and tokenizer checks.

A full-weight forward, fused Gated DeltaNet kernels, veRL/FSDP2, and native vLLM rollout still require resource-scheduled validation. vLLM 0.28.0 dispatches Qwen3.5 linear layers to its hybrid Gated DeltaNet path and uses separate Mamba-style state shape, dtype and copy functions. A native loop implementation must register separate runtime state and prefix/scheduler metadata for every logical execution while preserving physical weights. The HF reference cache is specific to Transformers. [vLLM 0.28.0 model source](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/models/qwen3_5.py)
