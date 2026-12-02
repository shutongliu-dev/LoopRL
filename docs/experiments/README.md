# Experimental loop methods

These CPU prototypes isolate five hypotheses before adding new distributed training paths. Run them with the tested [research environment](../compatibility.md). Their tiny-model outputs verify execution and measurement. Scientific comparisons require matched real checkpoints, data and budgets.

| Method | Runnable prototype | Main control |
| --- | --- | --- |
| [Cross-depth GRPO](cross_depth_grpo.md) | `python -m looprl.research.cross_depth_demo --output outputs/cross_depth.json` | Fixed depth, randomized homogeneous groups and mixed groups. The latter two have the same realized depth histogram. |
| [Depth-aware gradients](depth_gradient_analysis.md) | `python -m looprl.research.depth_gradients --damping fixed --alpha 0.5 --output outputs/gradients.json` | Same weights, trajectories and scalar objective at every compared depth. Run separately sampled trajectories as a different comparison. |
| [Loop-wise credit probe](loop_credit.md) | `python -m looprl.research.loop_credit --depth 4 --output outputs/loop_credit.json` | The same coda and output head read each intermediate state in one actual forward. The deltas are predictive measurements. |
| [Learnable damping](learnable_damping.md) | `python -m looprl.research.learnable_damping --output outputs/alpha.json` | The initial fixed scalar, learned scalar with frozen weights, and joint tuning are separate conditions. |
| [Compute-matched loop curriculum](loop_curriculum.md) | `python -m looprl.research.loop_curriculum --budget 4e8 --output outputs/curriculum.json` | Curriculum 1→2→3→4, fixed 2 and 4, and random depth per update share an analytic FLOP cap. Record actual exposure by depth. |

For comparisons at different loop depths, report constant alpha and inverse-depth alpha separately. Hold the checkpoint, inputs, loss and inference budget fixed wherever the hypothesis calls for it. Matching allocated depths does not fix the realized FLOPs when response lengths vary. Use the [compute profiler](../compute_profiler.md) to charge the actual trajectories with the same scope in each arm.
