# Depth-aware gradient analysis

Measure how changing loop depth affects the direction and scale of gradients on the same physical parameter tensors. The first probe uses a single randomly initialized tiny HF Qwen3 on CPU with paired teacher-forced completion tokens.

## Run the probe

```sh
python -m looprl.research.depth_gradients --damping fixed --alpha 0.5
python -m looprl.research.depth_gradients --damping inverse_depth --output inverse.json
```

The CLI compares K=1/2/3/4. `fixed` holds alpha constant, including at K=1. Consequently, fixed alpha below 1 applies damping even at K=1. `inverse_depth` uses alpha=1/K and varies both depth and per-pass damping. `naive` measures undamped recurrence. Run the policies separately to distinguish these conditions.

The forward passes reuse the same model with the same token IDs, attention mask, left-padding position IDs, response mask, and signed sequence advantages. The fixture uses invented tokens and advantages. The diagnostic loss is the negative token-mean advantage-weighted log-probability of the completion tokens. Every forward uses evaluation mode and disables KV cache. Autograd snapshots trainable gradients without populating `.grad`. The probe restores the original schedule and module training flags, including on a forward error.

For each parameter group the output reports the gradient L2 norm at each depth, the pairwise dot products, the pairwise cosines, and the count of unconnected tensors at each depth. Groups cover all trainable parameters, the shared loop block and its attention and MLP, decoder prelude and coda, and parameters outside the decoder layers. Call `gradient_alignment` with named tensor groups to add individual parameters or other partitions. Snapshot keys must identify the same physical parameters. An unconnected gradient contributes a zero vector, and a zero-norm group produces `null` cosine. The matrix axes follow the reported depth order.

## Interpret the results

At fixed alpha, the paired design isolates the forward-depth change conditional on these trajectories and advantages. A second, on-policy analysis should sample responses and rewards at each depth from a frozen checkpoint. Differences in the on-policy matrices can include changes in generated tokens, reward composition, and the depth-conditioned forward function. For realistic GRPO gradients, use `snapshot_named_gradients` to capture the loss gradient on each depth's recorded rollout and use `gradient_alignment` to compare the same named parameters. Save prompt and trajectory IDs, behavior log-probabilities, reward grouping, checkpoint version, and any clipping or normalization settings alongside the matrices.

A negative cosine indicates local gradient opposition for the measured batch and loss. Stratify across prompt batches and seeds and inspect gradient norms, especially on the shared block, before deciding whether to change the training loss. The synthetic CPU output demonstrates the measurement path. Claims about task accuracy or conflicts in trained models require separate evidence. Full per-depth snapshots use host memory proportional to the number of measured depths and checkpoint parameters.
