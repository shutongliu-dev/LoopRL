# Learnable scalar damping

The experimental HF Qwen3 wrapper learns one scalar logit shared by every pass of a contiguous loop block. It maps the logit to a bounded interpolation coefficient and applies `h + alpha * (F(h) - h)`. Physical decoder parameters are reused. The wrapper adds one trainable parameter and leaves the source model configuration intact.

```sh
python -m looprl.research.learnable_damping --output outputs/alpha_calibration.json
```

The CPU example freezes a randomly initialized tiny Qwen3 and fits the scalar using synthetic teacher logits produced at a known alpha. This checks that the parameter can be optimized through repeated block execution. The supervised calibration measures parameter recovery on synthetic inputs. GRPO reward and math accuracy require separate experiments.

For an initial GRPO comparison, fix the block, training depth, seeds, initial weights, verifier and output budget. Compare the fixed-alpha counterpart initialized at the same value with scalar-only and joint backbone/alpha updates. If the goal is to test depth extrapolation, also report the `alpha=1/K` evaluation rule separately. A learned scalar below one applies damping at test depth 1, which changes that execution relative to an undamped single pass.

The wrapper uses a cache-free teacher-forced forward and supports HF Qwen3 eager or SDPA full attention. `frozen_schedule(K)` exports the current coefficient to the fixed-alpha HF depth evaluator. PyTorch `state_dict` includes the scalar and the source parameters. Native rollout, cache-aware differentiated execution and synchronized scalar updates remain outside this experiment.
