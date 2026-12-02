# Known issues

- vLLM 0.28.0 is the validated native profile. Runtime qualification of the vLLM 0.24.0 candidate is pending.
- The support matrix does not yet include sequence packing, Ulysses, quantized KV, CUDA graphs, chunked prefill, prefix caching, tensor parallelism beyond one or pipeline parallelism.

- HF recurrent generation supports greedy decoding and sampling with either no cache or the logical dynamic cache. Static/offloaded cache, beam search, speculative decoding and compile paths have no acceptance tests. Discard HF caches after any weight update.


- The first full-size Qwen3-1.7B run measured larger BF16 log-prob tails than the tiny fixture. It uses saved rollout log-probs as the behavior denominator and independently audits a subset of steps. Numerical root-cause localization and new native diagnostic variants are pending GPU time. [Parity diagnostics](parity_diagnostics.md)
- veRL's built-in LoopRL MFU output is unavailable. The new analytic profiler has an explicit peak-rate convention and an opt-in budget adapter. The live GPU budget path and hardware utilization remain unqualified. [Compute profiler](compute_profiler.md)
- In the expanded BF16 single-pass probe on Transformers 5.22.1, decode top-1 agreement with HF measured 97.84% against the 98% gate. Numerical log-prob and KL tolerances passed. The measured damped two-pass rollout on the validated GRPO profile passed the ranking gate.
- Qwen3.5 is an HF text-only CPU-qualified reference. Cached Gated DeltaNet continuation is limited to one token per call. The staged 9B Base snapshot has a short first weight shard against the Hub manifest. Full 9B, fused GPU kernels and stateful native vLLM require qualification. [Qwen3.5 support](qwen35.md)
- Fixed-alpha damping is supported for HF Qwen3 evaluation only. Dynamic depth is a sequence-level CPU reference with stateless blocks. [Depth evaluation](depth_evaluation.md) · [Dynamic depth](dynamic_depth.md)
