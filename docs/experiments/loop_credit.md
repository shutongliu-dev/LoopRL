# Loop-wise readout probe

Run a single trained HF Qwen3 loop checkpoint at its configured depth and damping. Observe
`h0` just before the shared block and `h1` through `hK` after each full pass and damping update.
The probe captures these boundaries from the actual forward, preserving the same inputs,
positions, attention mask, and alpha across the trajectory. It applies the checkpoint's coda,
final norm, and language-model head to each captured state. The coda starts at the first
physical layer following the shared block. A block ending at the last layer goes directly
through the final norm and head.

For each sequence, (V(h_k)) is the mean log-probability of the selected reference tokens
conditioned on their teacher-forced prefixes. The probe reports token-level scores and the
consecutive difference (V(h_k)-V(h_{k-1})). It also reports the proportion of reference
tokens ranked first and per-sequence averages. These are observational readouts conditioned on
the reference prefix. Establishing causal credit requires a separate intervention, and answer
accuracy requires free decoding and verification.

## CPU demo

```bash
python -m looprl.research.loop_credit --depth 4 --output outputs/loop-credit-tiny.json
```

Seed 42 uses a randomly initialized four-layer model and a hand-built token batch. With
`K=4` and `alpha=0.25`, the mean target log-probabilities at successive boundaries are about
−3.6862, −3.6909, −3.6944, −3.6964, and −3.6967. Interpret the toy run only as an execution
and score-alignment check.

To score a local loop checkpoint on CPU, use its saved schedule and pass a batch in this JSON format.

```json
{
  "input_ids": [[0, 7, 3, 8, 9], [4, 1, 2, 6, 8]],
  "attention_mask": [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
  "labels": [[-100, -100, -100, 8, 9], [-100, -100, -100, 6, 8]]
}
```

```bash
python -m looprl.research.loop_credit --checkpoint checkpoint-dir \
  --batch-json batch.json --output outputs/loop-credit-reference.json
```

Labels use the next-token alignment of causal language modeling. Put `-100` on prompt tokens
to score a response span. Both the target and predictor positions must be active in the
attention mask. An optional `position_ids` array pins RoPE positions for padded batches.
The JSON report includes the architecture fingerprint, schedule, target counts, aggregate
scores and per-sequence deltas.

## Python API and resource use

Call `probe_loop_credit(model.eval(), input_ids, labels=labels, attention_mask=mask)` on an
HF Qwen3 loop model. The probe runs under inference mode with caching disabled. It removes its
temporary hooks on success and failure. Give it exclusive use of the model instance while the
hooks are registered. `return_hidden_states=True` exposes the captured boundaries as detached
CPU tensors for offline analysis.

Each probe holds `K+1` residual states and replays the coda once per scored boundary.
`readout_chunk_size` bounds the number of positions projected to the vocabulary together.
Use small enough probe batches for the chosen reference model. Tests compare the final
checkpoint-conditioned readout against a separate ordinary HF forward, including padding,
fixed and inverse-depth damping, and a schedule with an empty coda.
