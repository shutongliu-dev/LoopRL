# Validation records

## M0

Reviewed the pinned veRL, vLLM, Transformers and PyTorch source and the research implementation at revision 8b453ca. The combined vLLM dependency profile is source-audited.

## M1

On 2026-12-02, 34 tests passed with CUDA hidden in a separate Linux reference environment on the H100 host. Python 3.10.12, PyTorch 2.9.1+cu128 and Transformers 5.6.2 were installed. Tests used tiny Qwen3 configurations and fixed inputs/seeds. Coverage includes:

- Exact FP32 and BF16 dense logits for K=1 with and without damping.
- FP32 forward and per-parameter gradients against independent unrolled copies, including non-reentrant activation recomputation.
- BF16 forward against FP32, invariant parameter count and shared storage within repeated calls.
- Tied/untied dense checkpoint loading and strict HF auto-class round-trip.
- Eager/SDPA cache lengths, multiple prefixes and batches with varied left padding, logical storage separation, incremental logit parity, and cached greedy generation.
- Invalid schedules, unsupported generation modes, and foreign cache rejection.

Run with `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q`.


## M2, single H100

On 2026-12-02, tested the actual veRL 0.9.1 FSDP2 engine on one H100 80 GB with PyTorch 2.9.1+cu128, Transformers 5.6.2, CUDA 12.8 and NCCL 2.27.5. A four-layer tiny checkpoint used damped K=2 with physical layers [1, 3), seed 113, global batch 4 and microbatch size 1. SDPA used padded token trajectories, resharding and non-reentrant gradient checkpointing.

| Compute | Maximum absolute gradient difference | Maximum AdamW parameter difference on the same gradient | Checkpoint replay |
| --- | ---: | ---: | --- |
| FP32 | 8.195638656616211e-08 | 0 | Exact |
| BF16 | 0.001953125 | 0 | Exact |

Both profiles passed the predetermined combined relative and absolute gradient tolerances. The frozen reference scores matched the learner initially and stayed unchanged after actor updates. AdamW state compared against PyTorch AdamW. The BF16 oracle was corrected to model BF16 parameter casting without converting FP32 RoPE buffers. Tolerances remained fixed.

The expanded CPU test suite passed 39 tests. Ruff lint/format and strict type checks for the pure Python core passed. The GPU verifier uses a token likelihood objective and does not include an online rollout or GRPO updates.

## M2, dual H100

On 2026-12-02, ran commit `12e76c4c5f67cc859ad949cacf8c15db66862b7d` on two H100 80 GB GPUs connected by NVLink. Both NCCL ranks used the same veRL 0.9.1 and CUDA 12.8 stack and the same tiny seed-113 Damping Loop checkpoint as the single-GPU test. The global batch remained four trajectories, split across two devices with microbatch size one per device. The run disabled veRL's optional Flash Attention cross-entropy for deterministic log-prob checks.

| Compute | Maximum absolute gradient difference versus the independent reference | Maximum AdamW parameter difference on the same gradient | Checkpoint replay |
| --- | ---: | ---: | --- |
| FP32 | 8.195638656616211e-08 | 0 | Exact |
| BF16 | 0.001953125 | 0 | Exact |

Both runs exited successfully. Both ranks wrote and restored their model, optimizer, scheduler, and RNG state. Replaying the next update after restore reproduced the parameters exactly. The two-rank reference log-probs initially matched the learner and were unchanged by actor updates.
