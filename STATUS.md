# Project status

| Milestone | State | Evidence |
| --- | --- | --- |
| M0 Upstream investigation | Verified against pinned upstream source | [Integration audit](docs/upstream_integration.md) and [compatibility](docs/compatibility.md) |
| M1 Hugging Face reference | Implemented and verified on CPU | [Reference test record](docs/validation.md) |
| M2 Distributed learner | Single H100 verified, dual H100 pending | FP32 and BF16 gradients, optimizer, reference scores and checkpoint replay |
| M3 Native rollout | Pending | Paged KV and actual vLLM execution |
| M4 Synchronous GRPO | Pending | Backend parity and three real optimizer updates |
| M5 Benchmarks | Pending | Controlled 1.7B A–E runs |
| M6 Release preparation | Pending | Opt-in runtime feature tests |

Current acceptance gate is the two-H100 learner check. Ray controller and native vLLM rollout are pending. See [known issues](docs/known_issues.md).
