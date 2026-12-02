# Benchmark design

On a pinned Qwen3-1.7B-Base revision and fixed data revisions, seeds and generated token budgets, compare original Dense veRL/vLLM, LoopRL K=1, LoopRL naive K=2, LoopRL damped K=2, and the legacy damped trainer. Verify correctness first. Warm up before measuring and preserve individual steps and raw measurements.

Report rollout/train tokens per second, end-to-end step time, prefill latency, decode throughput, synchronization latency, peak allocated and reserved memory, KV cache footprint, utilization, reward and parity. Separate model parameters, optimizer/gradient state, activations and cache in memory measurements. Strong scaling fixes global batch/group size. Weak scaling fixes per-device load and reports global batch explicitly. Save the config, checkpoint and dataset revisions, runtime versions, GPU details, commit, timings and manifest for each result.

Use the same named arithmetic model and stop rule in both arms of a compute-matched run. Log the budget overshoot after the final full update. Report modeled useful FLOPs, recomputation and observed time separately. Wall-clock and inference-budget comparisons are independent. [Profiler scope and budget setup](compute_profiler.md)

The first post-release runs are preregistered with control variables and stopping criteria. Compare test depth at fixed alpha and inverse-depth alpha separately. Keep checkpoint selection on validation data and reserve paired test sets for reporting. [Experiment queue](experiment_queue.md) · [Depth evaluation](depth_evaluation.md)

