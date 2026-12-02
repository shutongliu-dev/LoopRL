# Architecture

A dense Qwen3 checkpoint supplies all L physical decoder layers. A loop is a contiguous half-open interval [start_layer, end_layer) of M physical layers. The execution schedule is prelude, K passes of the shared block, and coda. Its length is L + M × (K − 1). Learner and rollout use the same logical-to-physical mapping with the ordered logical index as the cache identity.

For K = 1 the default schedule evaluates the block once and produces the original dense result. Naive mode assigns x ← B(x). Damped mode assigns x ← x + α(B(x) − x) for every pass, including the first. The default is α = 1/K. HF Qwen3 evaluation also accepts an explicit fixed-alpha schedule, including α < 1 at K = 1. The default schedule keeps its serialized representation and fingerprint. B returns the complete residual stream. Damping runs before the coda or final norm. Each layer retains its original normalizations and Q/K rotary embeddings follow the token position across repeats. Gradients flow through every pass. The physical parameter namespace remains dense-compatible. [Depth evaluation](depth_evaluation.md)

Architecture fingerprints are derived from the normalized schedule contract and resolved Qwen3 structural configuration. Record the checkpoint revision and weight version separately. Match fingerprints across learner, rollout and evaluation. The reference policy must declare its own architecture and checkpoint revision.

Qwen3.5 text has full-attention and Gated DeltaNet layers. Its HF adapter retains one module per physical layer and separates attention KV, convolution and recurrent state by logical call. Native rollout and distributed training for that backend require their own qualification. [Qwen3.5 support](qwen35.md)

Dynamic sequence-level policies and trace replay are implemented in a separate CPU reference. The fixed-depth learner and rollout use static logical schedules. [Dynamic depth design](dynamic_depth.md)

## Synchronous GRPO

The controller assigns each prompt a unique group ID, samples G responses on the current rollout snapshot, collects rewards, and recomputes learner old-policy and reference log-probs on the sampled trajectory. Group-relative advantage runs globally on the driver before the actor update. Retain masks, raw rollout log-probs and the snapshot version with the batch. Update the learner with upstream GRPO, then synchronize and publish the next rollout snapshot. Reject sampling if an update is partial, cache invalidation fails or the rollout version differs from the requested snapshot.

## Acceptance gates

- Reference FP32 K = 1 is exact on the same eager backend. The explicit independent unroll oracle uses FP32 forward rtol 1e-5, atol 1e-6 and gradient rtol 2e-4, atol 2e-6. Cache tests check lengths, prefix order, per-slot storage and cached versus uncached logits. Reference BF16 forward uses rtol 2e-2 and atol 2e-2.
- Distributed correctness uses the same global token loss and identical microbatches. Compare FP32 per-parameter gradients and post-step parameters with rtol 2e-4 and atol 2e-6, then validate accumulation and optimizer/checkpoint replay with those tolerances.
- Cross-runtime BF16 uses greedy-independent teacher-forced trajectories with temperature 1 and no top-k or top-p filtering. For unmasked scored response tokens require mean absolute delta log-prob ≤ 0.02, P99 ≤ 0.10, maximum ≤ 0.25, mean forward KL ≤ 0.005 and top-1 agreement ≥ 98%. Also report median, P95, maximum, outlier positions, ratio quantiles and top-k agreement. Compare FP32 and block outputs to diagnose failures. These gates precede any parity results.
- Run three real policy updates with synchronized weights before benchmarking. Confirm checkpoint-resume and reject any stale behavior snapshot. Apply the parity gate at initial load and after each synchronization. See [benchmark design](benchmark.md).


The tiny BF16 learner smoke compares against the same BF16 parameter-cast and autocast reference with gradient rtol 0.05 and atol 0.001 to allow differences from accumulation order. AdamW state and checkpoint replay keep the FP32 learner gates.
