# Loop curriculum and compute-matched controls

`DepthBudgetPlan` chooses a recurrence schedule before each complete update. The reference comparison has a four-stage curriculum at depths 1, 2, 3 and 4, fixed-depth controls at 2 and 4, and a seeded random-depth control that uses one depth per update. Every arm receives the same modeled training FLOP cap. The default curriculum allocates one quarter of that cap to each stage. Explicit ordered cumulative FLOP cutoffs can allocate a different budget.

```sh
python -m looprl.research.loop_curriculum --budget 4e8 --output outputs/curriculum_replay.json
```

The example uses synthetic token lengths and the same LoopRL estimator for all arms. It shows depth assignments, stage boundaries, budget crossing and whole-update overshoot. The fixed and random arms can take different numbers of updates. The serialized plan digest and ledger make the next assignment reproducible across resume. A phase boundary is applied to the next update after the ledger crosses it. If a single update crosses multiple boundaries, report the skipped stages and revise the allocation before interpreting a training trial.

For the research comparison, start from one Base revision and lock the data order, block interval, optimizer, verifier, rollout group sizes and output cap. Charge the measured trajectory lengths using the same named FLOP model. Report realized depth exposure, the overshoot and per-seed held-out performance. Preserve the validation/test split and choose evaluation depth on validation. The default `alpha=1/K` allows the initial stage to use the dense forward. A separate fixed-alpha control isolates depth from the change in damping strength.

This module is a schedule and accounting reference. Changing depth on a running distributed job requires restoring the optimizer, creating matching learner/reference and rollout schedules, validating the new fingerprints and invalidating old caches before the next rollout. No distributed scheduler transition is implemented here. The random-per-update control changes both ordering and realized depth exposure. Isolating ordering alone requires an exposure-matched shuffled control. The cross-depth GRPO experiment provides a distinct random-per-group control.
