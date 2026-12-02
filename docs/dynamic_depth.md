# Dynamic loop depth design

`looprl.core.policy` exposes a CPU reference for one sequence with a shared, stateless recurrent block. The policy sees a phase, sequence ID, completed pass count and optional state delta. It selects repeat or exit after each pass. Fixed depth, seeded random depth, convergence-based exit and exact trace replay use this interface. The training and inference callers may use different policies. Shared parameters and tensor state keep autograd across all executed passes.

`LoopTrace` records every decision in order and exposes the actual executed depth. A random-depth trace records the conditional log-probability of each sampled repeat or exit. Hard minimum and maximum boundary decisions are marked forced and omitted from policy likelihood. A learned policy can use the same decision contract. Its implementation will need an explicit trainable distribution and a differentiable learner-side likelihood.

## Runtime extensions

| Concern | Initial production contract |
| --- | --- |
| Scope | Choose one depth per completion before generation first. Per-token policies require explicit execution and cache semantics across consecutive tokens. |
| Batch execution | Bucket sequence-level schedules with a stable logical-slot layout. For future mixed-depth execution, mask inactive sequences and suppress their state and cache writes. |
| Cache and state | Key by request, logical layer and token or recurrent position. Record the schedule with the cache and release it with the completed request. Abruptly increasing depth mid-request requires computing missing prefix states or rejecting that schedule. |
| FSDP | All ranks need the same collective ordering, including ranks with no active sequence for a pass. Qualify fixed buckets before mixed schedules. Sum shared-layer gradients over the actual local visits. |
| vLLM | The current executor provisions a static logical layout. A dynamic scheduler must define separate capacity or layout decisions, invalidation and request-level cache ownership. |
| Rollout and learner | Record architecture, policy/config version, weight snapshot, sequence ID, RNG seed and every action. The learner replays the sampled trace even if its current action probabilities have changed. |
| Compute | Count actual layer visits and generated lengths. Penalize compute or cap depth using the declared budget scope. |

For learned exits, keep latent decisions, their rollout log-probs, forced-decision masks, token log-probs and rewards in the trajectory. Define how advantages attach to decisions, how the objective combines latent and token likelihoods, and how a frozen reference treats replayed paths before running policy optimization. Stochastic replay and collective/cache correctness are prerequisites for dynamic GRPO. The current reference has no cache, batch scheduler, FSDP or vLLM integration.
