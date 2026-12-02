# Project status

| Milestone | State | Evidence |
| --- | --- | --- |
| M0 Upstream investigation | Verified against pinned upstream source | [Integration audit](docs/upstream_integration.md) and [compatibility](docs/compatibility.md) |
| M1 Hugging Face reference | Implemented and verified on CPU | [Reference test record](docs/validation.md) |
| M2 Distributed learner | Pending | Single and dual H100 gradients and checkpoint resume |
| M3 Native rollout | Pending | Paged KV and actual vLLM execution |
| M4 Synchronous GRPO | Pending | Backend parity and three real optimizer updates |
| M5 Benchmarks | Pending | Controlled 1.7B A–E runs |
| M6 Release preparation | Pending | Opt-in runtime feature tests |

Current gate is M2. See [known issues](docs/known_issues.md).
