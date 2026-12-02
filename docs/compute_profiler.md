# Loop-aware compute profiling

`looprl.profiling` estimates the useful arithmetic of dense and shared-layer Qwen3 text models and Qwen3.5 text decoders. It reads model configurations without loading weights. `ModelProfile.from_model(model)` can use the parameter count from an already loaded, unsharded text model. Both paths track physical parameters and the ordered logical layer executions separately.

```python
from looprl.profiling import (
    LearnerWork,
    ModelProfile,
    Trajectory,
    estimate_rollout,
    estimate_training_step,
)

# config can be an HF text config or a dictionary loaded from config.json.
profile = ModelProfile.from_config(config)
rows = [Trajectory(prompt_tokens=128, response_tokens=48)]
inference = estimate_rollout(profile, rows, use_cache=True)
update = estimate_training_step(
    profile,
    rows,
    work=LearnerWork(gradient_checkpointing=True, reference_forwards=1),
    reference_model=profile,
)
```

For a different evaluation depth, pass `loop=LoopConfig(...)` explicitly. Calling `estimate_rollout(..., use_cache=False)` charges repeated full context passes instead of KV-reusing decode. It can consume actual per-item token lengths from evaluation output.

## Arithmetic convention

| Term | Analytic convention |
| --- | --- |
| Dense projections and MLP | Two FLOPs per multiply-add. Q/K/V and output use their true widths, including grouped KV and the doubled Q projection for the Qwen3.5 full-attention output gate. SwiGLU uses three projections. |
| Full attention | Each causally valid query-key pair costs four times the total query-head width for QK and AV. Batch padding and discarded attention tiles are outside this estimate. |
| Gated DeltaNet | Count the projection matrices, depthwise causal convolution and per-token recurrence over each value head's key-by-value state. The prefill estimate uses recurrent-equivalent work. Chunk padding and the actual chunk algorithm can require different hardware work. |
| Fixed-depth loop | Evaluate the projection and attention or state cost for each logical execution. The physical parameter count stays fixed. Damping adds three residual arithmetic operations per hidden value per pass, where applied. |
| Inference | Prefill generates the first sampled token. Cached decode processes each subsequent token at the appropriate context length. A completion of length one has no decode work. The estimate uses one vocabulary projection per emitted token. |
| Learner | Each actor epoch uses a teacher-forced sequence forward and a backward estimate of twice that forward. Decoder checkpoint recompute adds one modeled decoder-layer forward. Old-policy and frozen-reference forwards are separate terms and may use different model shapes or LM-head position counts. |

Softmax, losses, normalization, elementwise activations, optimizer operations and collectives are outside the analytic count. Real kernels can do more or less work through padding, batching, prefix caching, sparse issue or fusion. `TrainingEstimate.useful_flops` includes the counted rollout and learner passes and excludes recomputation. `total_flops` adds modeled recomputation. Neither value is a hardware counter.

`report_performance` accepts an observed time window, GPU count and optional allocator peaks or hardware counters. It reports GPU-hours, rollout token rate and end-to-end token rate. An explicit per-device theoretical rate and label are required for MFU. Label the accelerator, precision and dense or sparse convention. The estimated MFU numerator is useful FLOPs. The modeled utilization includes recomputation. The measured hardware utilization requires a separate observed FLOP count over the same devices and time window. Values retain their scope and are not clipped.

## Optional training budget in veRL V1

Declare the mixin before the existing synchronous trainer class and use that class in the task runner where it creates the trainer. The standard path remains unchanged when the budget is absent.

```python
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

from looprl.integrations.verl_compute import ComputeBudgetMixin


class BudgetedSyncTrainer(ComputeBudgetMixin, PPOTrainerSync):
    pass


trainer = BudgetedSyncTrainer(config=config)
trainer.init()
```

Add the optional `trainer.max_training_flops` setting to the trainer config. Use Hydra's `+trainer.max_training_flops=1.5e18` to insert the key into the stock structured config. A configured step cap remains a second limit. To report MFU, provide both `trainer.looprl_peak_flops_per_second` and `trainer.looprl_peak_label`.

The current adapter covers veRL V1 synchronous, single-turn vLLM Qwen3 GRPO with full-parameter FSDP2 and standard HF logits. It reads true lengths from the TransferQueue tags of each real trajectory and models each scheduled actor epoch, the configured old-policy forward and the reference forward if enabled. Custom diagnostic forwards that bypass this standard lifecycle, partial generations, filtering and speculative rollout require separate accounting. The adapter rejects known incomplete modes. It uses model-level unpadded counts and records the analytic terms under `compute/*`. The `step` interval includes synchronization and saving and excludes validation. Actor memory metrics, when available, describe the learner allocator and can differ from device-wide peaks.

The trainer stops after the first completed update that reaches the FLOP limit and may overshoot by one update's compute. It saves that update even when the usual save cadence would miss it. Budget checkpoints carry `looprl_compute_budget.json` with the cumulative FLOPs and accounting signature. Resume requires a matching ledger and retains consumed FLOPs, including when the cap is extended. Use the depth evaluation workflow for a final held-out comparison across the selected checkpoints.

## Verification

The CPU tests validate GQA, mixed logical layer accounting, cache-aware token lengths, exact physical parameter counting on tiny HF Qwen3, invalid scopes, and budget crossing and resume using an upstream-shaped trainer stub. The historical Qwen3-1.7B Damping run logged 1,720,574,976 physical parameters and 32 logical layer executions from 28 physical layers. The profiler reproduces both counts and the historical attention-pair and vocabulary-projection slopes. It estimates 3,221,225,472 linear FLOPs per token versus the legacy 3,221,508,096, a 0.0088% difference due to counting projection weights directly. The earlier cumulative training budget used a different scope. Recompute both arms with a single declared convention before reusing old totals.

After GPU scheduling, the tiny retained smoke can exercise the opt-in stop and verify both actor shards plus the budget ledger. The argument forces a budget crossing on the first successful update while the normal save interval is later. It preserves the original numerical gates.

```sh
VLLM_PLUGINS=looprl OMP_NUM_THREADS=1 python tests/integration/verify_sync_grpo.py \
  --output <empty-output-directory> --verify-compute-budget
```

The live veRL budget and MFU integration await GPU validation. Hardware-measured FLOPs and Qwen3.5 chunk-kernel accounting remain separate qualification tasks.
