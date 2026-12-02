# Cross-depth GRPO reference

The experimental control is where depth varies within a GRPO batch. The reference runs the following three controls using the same prompt IDs and group sizes.

| Control | Schedule |
| --- | --- |
| `fixed` | One declared depth for every response |
| `group_random` | One depth per prompt, with a shuffled balanced assignment over prompts |
| `mixed` | Every prompt gets an equal number of responses at each depth, independently shuffled over response slots |

The distribution over recorded response depths matches exactly between the last two controls on a complete paired batch. Use a prompt count and group size both divisible by the number of depths when comparing them. The prompts are canonically ordered and the response RNG is seeded by prompt and slot, so the assignment and sampling are independent of input dictionary order. A fixed-depth arm can have a different expected depth. Even a matched response-depth histogram can yield differences in realized training FLOPs through early EOS and response length. Use the same profiler convention and budget for a full comparison. [Compute profiler](../compute_profiler.md)

## Behavior and replay

Each trajectory retains its prompt, sampled response tokens, exact `LoopConfig`, reward and behavior token log-probs. A batch records the behavior weight version and temperature. The learner validates the complete group and recorded version, then teacher-forces each trajectory at its recorded depth and damping. The depth allocation is exogenous and fixed during the update. The likelihood ratio is conditional on that allocation, so only token probabilities enter the ratio.

Include all depths for a prompt in the reward mean and standard deviation. The default uses population standard deviation and an additive epsilon. Set `correction=1` for sample standard deviation. The reference broadcasts the response advantage over its scoreable tokens and reduces the clipped PPO objective by token mean across the batch. EOS is scored once. There are no padded responses, learned depth probabilities, reference KL or distributed collectives in this CPU reference.

`inverse_depth` sets alpha to `1/K`. Use `fixed` to hold alpha constant when isolating depth. With fixed alpha below one, a one-pass execution still applies damping. Use `none` or inverse-depth damping at depth one for a single undamped execution.

## Run the CPU smoke

```sh
python -m looprl.research.cross_depth_demo --output cross-depth.json
python -m looprl.research.cross_depth_demo --damping fixed --alpha 0.5 --output fixed-alpha.json
```

The smoke uses randomly initialized tiny Qwen3, the same initial weights in all arms and a synthetic token reward. It samples real tokens, checks same-weight FP32 learner and behavior scores, then applies one optimizer step and records the shared-query projection update. The serial HF adapter uses eval mode without KV caching or gradient checkpointing. Stateful schedulers need explicit per-trajectory depth propagation and replay before integration with veRL or vLLM.

Use a compute-matched comparison of the three controls and report each evaluation depth separately. Fix alpha across depths in one comparison. To investigate iterative reasoning, pair final accuracy with intermediate state probes or controlled depth interventions. An accuracy change alone is compatible with shared-parameter adaptation.
