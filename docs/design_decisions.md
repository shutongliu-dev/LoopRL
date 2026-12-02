# Design decisions

1. Follow the research reference at revision 8b453ca for the half-open range, weight sharing and complete residual damping. Default K=1 is dense for both modes. Default inverse-depth alpha is derived as 1/K and an explicitly serialized value must match it. Fixed-alpha is a separately marked HF Qwen3 evaluation schedule. Anchor is outside fixed-depth LoopRL.
2. Use HF AutoConfig/AutoModel registration for the learner and the native vLLM general plugin for rollout. Keep the schedule and fingerprint in the project core. Preserve physical checkpoint names and distinguish logical execution from parameters.
3. Keep independent reference and native dependency profiles while qualifying the latter. Record exact binaries and GPU availability for each validation. Use the same golden inputs to test both.
4. Use the upstream full named-tensor transport initially. A version goes live after weight completeness, architecture identity, and cache invalidation are verified. The rollout remains unable to accept the next snapshot until those checks pass.

5. Use a per-call view around HF DynamicCache so physical weights and HF Attention.layer_idx remain unchanged. Cache slots belong to the model instance and architecture. Reject foreign caches and unsupported generation modes. Callers must discard caches after changing weights.


6. Isolate the learner gradient check from optimizer sensitivity to tiny gradient differences. Compare the engine gradient to an independently computed HF gradient, then feed the same validated gradient into both optimizers to test AdamW and its state. The BF16 oracle mirrors parameter casts, preserves FP32 RoPE buffers, and accumulates microbatch gradients in FP32. The FP32 oracle computes the entire global batch independently.

7. Qualify the two-rank FSDP2 worker on the same seeded fixture and global batch as the single-rank test. Keep the Ray controller and vLLM rollout gates separate from the learner checks.

8. Keep independent vLLM Attention modules for recurrent invocations and reuse the physical projection, RMSNorm, and MLP weights. Copy only the damping entry state before execution because the native fused residual operation can mutate its input.
9. Run the synchronous workflow through veRL V1 on Ray and gate each actor update on both the upstream rollout weight version and sampled-token log-prob parity. Accept weights as synchronized only after the upstream update operation returns.

10. Keep arithmetic estimates, hardware counter measurements and elapsed time separate. Budgeted jobs opt in to a per-checkpoint ledger. Cross-budget comparisons use the same arithmetic signature and resume only from a matching ledger.

11. Keep Qwen3.5 hybrid state access in the model adapter. Route logical calls to independent attention and linear-state slots, and reject a cached continuation that the supported upstream linear-attention path cannot replay correctly.

12. Keep dynamic policy decisions out of the fixed-depth runtime until execution traces, cache capacity and distributed collective ordering have production contracts. Use the stateless reference to test action ordering, autograd and replay first.
