# Project status

| Milestone | State | Evidence |
| --- | --- | --- |
| M0 Upstream investigation | Verified against pinned upstream source | [Integration audit](docs/upstream_integration.md) and [compatibility](docs/compatibility.md) |
| M1 Hugging Face reference | Implemented and verified on CPU | [Reference test record](docs/validation.md) |
| M2 Distributed learner | Single and dual H100 learner verified | [FP32 and BF16 gradients, optimizer state, reference scores and checkpoint replay](docs/validation.md) |
| M3 Native rollout | Tiny Qwen3 verified on vLLM 0.28.0 | [Shared weights, Paged KV and paired log-probs](docs/validation.md) |
| M4 Synchronous GRPO | Tiny dual-H100 end-to-end verified | [Three optimizer updates, rollout parity and weight synchronization](docs/validation.md) |
| M5 Benchmarks | In progress | First Qwen3-1.7B dual-H100 run underway. Controlled A–E comparison pending. [Research record](docs/research_progress.md) |
| M6 Release preparation | Pending | Opt-in runtime feature tests |

| Research module | Verified scope | Further qualification |
| --- | --- | --- |
| [Numerical diagnostics](docs/parity_diagnostics.md) | CPU HF matrix and archived synchronization audit | Paired native FP32/BF16 and 1.7B stage localization |
| [Qwen3.5 text](docs/qwen35.md) | Tiny HF CPU forward, cache, gradients and round-trip. 9B Base snapshot integrity verified. | Full-weight forward, accelerator kernels, veRL and vLLM |
| [Compute profiler](docs/compute_profiler.md) | Analytic model, historical shape cross-check and CPU budget lifecycle tests | Live GPU budget and MFU integration |
| [Paired research analysis](docs/mechanism_analysis.md) | Historical full GSM8K and MATH-500 replay from saved outputs | Multi-seed confirmation and fixed-alpha controls |
| [Depth evaluation](docs/depth_evaluation.md) | CPU checkpoint sweep, independent alpha and depth, missing checkpoints and paired outputs | Full-task comparison and GPU performance |
| [Dynamic depth](docs/dynamic_depth.md) | CPU policy and trace replay reference | Distributed execution, stateful cache and adaptive GRPO design |
| [Experimental loop methods](docs/experiments/README.md) | Tiny CPU Cross-depth GRPO updates, paired gradients, loop-state readouts, learned scalar damping and curriculum budget replay | Real-checkpoint comparisons, distributed rollout and training quality |

The validated native runtime is vLLM 0.28.0. Qualification of vLLM 0.24.0 remains pending. [Known issues](docs/known_issues.md)
