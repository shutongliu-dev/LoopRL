# Project status

| Milestone | State | Evidence |
| --- | --- | --- |
| M0 Upstream investigation | Verified against pinned upstream source | [Integration audit](docs/upstream_integration.md) and [compatibility](docs/compatibility.md) |
| M1 Hugging Face reference | Implemented and verified on CPU | [Reference test record](docs/validation.md) |
| M2 Distributed learner | Single and dual H100 learner verified | [FP32 and BF16 gradients, optimizer state, reference scores and checkpoint replay](docs/validation.md) |
| M3 Native rollout | Tiny Qwen3 verified on vLLM 0.28.0 | [Shared weights, Paged KV and paired log-probs](docs/validation.md) |
| M4 Synchronous GRPO | Tiny dual-H100 end-to-end verified | [Three optimizer updates, rollout parity and weight synchronization](docs/validation.md) |
| M5 Benchmarks | Pending | Controlled 1.7B A–E runs |
| M6 Release preparation | Pending | Opt-in runtime feature tests |

The tiny two-H100 synchronous run passed with Ray, FSDP2 and native vLLM. The 1.7B benchmark and vLLM 0.24.0 runtime qualification are pending. See [known issues](docs/known_issues.md).
