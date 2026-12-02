# Qwen3 numerical parity diagnostics

The offline probe aligns token IDs, padding masks and rotary positions across runs. A tiny checkpoint can distinguish discrepancies that also affect dense Qwen3 from discrepancies that first appear at a recurrent block or a damping boundary. Real-model attribution needs a controlled run on the target accelerator and kernels.

## CPU matrix

```sh
PYTHONPATH=src python -m looprl.diagnostics --output cpu-parity.json
```

The matrix uses a single weight initialization for Dense with one pass, Naive with two and four passes, and Damping with two and four passes. Every architecture uses FP32 and BF16 in both eager and SDPA attention. It scores the same left-padded inputs in cached and uncached forwards, checks logical KV slot lengths and isolation, and verifies that each repeated logical call reaches the same physical Q projection. `--scores-only` skips activation capture for a smaller report.

Each result includes a separate prefill and decode report. The final prefill position predicts the first response token. A decode frame consumes the latest token and predicts the next one. Each hidden-state comparison aligns real token rows before computing error. The probe also compares FP32 and BF16 log-softmax on identical BF16 logits to isolate log-prob rounding from model-forward differences.

The CPU matrix passed with PyTorch 2.12.1+cpu and Transformers 5.6.2. All five variants retained 33,440 parameters, with 4, 6 or 10 logical cache slots. The maximum FP32 eager cached-versus-uncached decode difference was `2.39e-7` in selected token log-prob. This is a tiny-model CPU result. The GPU-trained 1.7B discrepancy remains open.

## Native vLLM probe

Run only after a GPU is scheduled. Install the plugin in the pinned native environment and create a fresh output directory for each invocation.

```sh
VLLM_PLUGINS=looprl CUDA_VISIBLE_DEVICES=0 python tests/integration/verify_native_rollout.py \
  --mode dense --loops 1 --dtype bfloat16 --fixed-token 19 --trace --output native-dense-bf16
VLLM_PLUGINS=looprl CUDA_VISIBLE_DEVICES=0 python tests/integration/verify_native_rollout.py \
  --mode damped --loops 2 --dtype bfloat16 --fixed-token 19 --trace --output native-damped-k2-bf16
```

Use `--mode naive` or `--mode damped` and `--loops 2` or `--loops 4` for the loop arms. BF16 defaults to FlashAttention. FP32 defaults to `TRITON_ATTN`, which advertises FP32 in the pinned vLLM source. Use `--attention-backend TRITON_ATTN` in both precision arms to hold the native backend choice fixed. The FP32 and traced native profiles await GPU validation. This probe scores small full vocabularies and short fixed trajectories.

`--fixed-token` holds each continuation constant across architectures and precisions by forcing one repeated token. vLLM reports the original pre-constraint log-probs in `raw_logprobs` mode. These ratios compare the underlying distributions on the forced trajectory. The existing greedy regression uses its own generated continuation when the option is absent.

The existing multi-request log-prob regression retains its prefill and decode buckets and strict limits: mean absolute difference ≤ 0.02, P99 ≤ 0.10, max ≤ 0.25, forward KL ≤ 0.005 and top-1 agreement ≥ 98%. Failed gates are written to `result.json` and return a nonzero exit code. An additional `--trace` trajectory separates the final prompt prediction from incremental decode explicitly and includes both HF cache variants. This single-request trace expects exact scheduler alignment and rejects mismatched forward counts or row counts.

Hooks capture each logical layer's input, RMSNorm outputs, attention projection, residual before and after fused normalization, MLP delta, and layer output. Damped passes capture the input at block entry and the applied output at the next logical call or final RMSNorm. Copies are taken before fused arguments can be mutated. For a native fused call the pre-normalization residual and post-MLP stream are reconstructed from the observed operands. The native kernel may normalize its internal sum at higher precision. Use the measured normalization output and the saved carry to identify this boundary without assuming which kernel operation caused the error. Native cache checks inspect independently named Paged KV tensors.

## Score interpretation and synchronization

The reported likelihood ratio is `exp(HF learner log-prob − native behavior log-prob)` for the same token. Reports include signed and absolute error, quantiles, largest-error row coordinates, forward and reverse full-vocabulary KL, top-1 agreement, and top-k set overlap. `outside_clip_fraction` counts ratios outside `[0.8, 1.2]`. The `compare_selected_log_probs` API can also accept aligned advantages and report the sign-aware PPO clipping fraction. Full-vocabulary KL normalizes each distribution in FP32 for comparison while the chosen-token ratios use the original recorded precision.

The existing dual-H100 GRPO driver now writes `weight_sync.json`. It checks the ordered publication, independent score, update and next publication events, and rejects stale behavior versions. This tracks score quality across published versions using the real GRPO audit. Prompts can differ across updates. The final published weight version has no score unless the driver generates another batch. The full-vocabulary and layer-trace probe covers fixed model snapshots, and the synchronized training audit covers selected response tokens.

`summarize_synchronization(events, audit_stride=50)` can verify a production log that recomputes scores at step 1 and every 50 steps. It still requires behavior tokens and the matching weight version before every update. Pass events through the last completed publication for a live log. The default requires independent score statistics at every step.

To isolate the cause of a production mismatch, compare Dense against the recurrent variants with the same backend, weights and token trajectories first. Compare the two precision modes, controlled padding, and cached versus uncached HF paths before attributing a vLLM–learner gap to the loop or to damping.
