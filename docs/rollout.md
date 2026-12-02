# Native rollout and synchronous GRPO validation

LoopRL registers one native vLLM model for checkpoints declaring `Qwen3LoopForCausalLM`. Projection, normalization, and MLP weights are stored under the physical layer names. Recurrent passes allocate independently named attention modules and preserve the physical weight count. Damping uses the full residual stream. The saved input to each damped pass owns separate storage because vLLM’s fused RMSNorm may mutate a residual argument in place.

The tested profile uses TP=1, PP=1, eager execution, full causal attention, and unquantized Paged KV. Prefix caching, chunked prefill, speculative decoding, and quantized weights are disabled. The integration tests choose FlashAttention for attention and the PyTorch sampler explicitly so they can run with the prebuilt CUDA libraries.

## GPU integration commands

Install the LoopRL package as an editable package in the native environment so its vLLM plugin entry point is visible. A one-GPU test creates a tiny local model and tokenizer and compares the native runtime against Hugging Face on exactly the same token trajectories.

```sh
VLLM_PLUGINS=looprl CUDA_VISIBLE_DEVICES=0 python tests/integration/verify_native_rollout.py \
  --loops 2 --mode damped --output outputs/native-k2
```

The synchronous integration driver runs the upstream veRL V1 trainer under Ray. It configures two FSDP2 learner ranks and one TP=1 rollout replica on each device. It verifies finite nonzero actor updates, a fresh behavior-policy version, and learner/rollout log-probs before each update. Audit records and checkpoints are written under the output directory.

```sh
VLLM_PLUGINS=looprl CUDA_VISIBLE_DEVICES=0,1 python tests/integration/verify_sync_grpo.py \
  --output outputs/sync-grpo-two-gpus
```
