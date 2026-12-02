# Project status

| Milestone | State | Evidence |
| --- | --- | --- |
| M0 Upstream investigation | Verified against pinned upstream source | [Integration audit](docs/upstream_integration.md) and [compatibility](docs/compatibility.md) |
| M1 Hugging Face reference | Implemented and verified on CPU | [Reference test record](docs/validation.md) |
| M2 Distributed learner | Single and dual H100 learner verified | [FP32 and BF16 gradients, optimizer state, reference scores and checkpoint replay](docs/validation.md) |
| M3 Native rollout | Pending | Paged KV and actual vLLM execution |
| M4 Synchronous GRPO | Pending | Backend parity and three real optimizer updates |
| M5 Benchmarks | Pending | Controlled 1.7B A–E runs |
| M6 Release preparation | Pending | Opt-in runtime feature tests |

The one- and two-H100 learner gates passed. Ray controller integration and native vLLM rollout are pending. See [known issues](docs/known_issues.md).
