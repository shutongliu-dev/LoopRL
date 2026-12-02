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

## M3, native vLLM

A single H100 ran vLLM 0.28.0 in eager BF16 mode with FlashAttention and TP=1. The focal fixed-weight parity check uses two damped passes in both the HF reference and the vLLM executor. The non-training prefill and decode checks confirmed four physical layers, six distinct populated logical cache tensors, and the same parameter count as the HF checkpoint. The check with Transformers 5.9.0 scored 507 prefill tokens and 231 decode tokens. The mean absolute log-prob differences were 0.00123 and 0.00129, respectively. Mean forward KL was below 0.000002 in both phases and top-1 agreement exceeded 98% in both phases.

A separate vLLM 0.28.0 probe with Transformers 5.22.1 passed the same gates for naive two and four passes and damped four passes. Its expanded single-pass decode ranking was 97.84% despite passing the log-prob and KL budgets. See [known issues](known_issues.md).

## M4, two-H100 synchronous GRPO

On 2026-12-02, the fixed-depth tiny fixture completed three actual veRL V1 GRPO updates with Ray and two FSDP2 ranks, each colocated with one TP=1 native vLLM replica. The learner, frozen reference, and rollout use damped two-pass execution. The stack was Python 3.11, PyTorch 2.13.0+cu130, Transformers 5.9.0, veRL 0.9.1, Ray 2.55.1, and vLLM 0.28.0.

| GRPO step | Rollout weight version | Mean absolute log-prob difference | P99 absolute difference | Maximum absolute difference | Scored response tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.001382 | 0.004183 | 0.005609 | 128 |
| 2 | 1 | 0.001041 | 0.003386 | 0.003804 | 128 |
| 3 | 2 | 0.000921 | 0.003013 | 0.003730 | 120 |

The run published initial weights and then versions 1, 2 and 3. Every observed rollout trajectory used the expected version. Both ranks wrote model, optimizer and runtime state at every step. In the shared layer 1 query projection, all 8,192 entries on each rank changed between steps 1 and 2 and again between steps 2 and 3. The run exited with status zero. See [the integration runbook](rollout.md).

## Research infrastructure CPU qualification

On 2026-12-02 the integrated worktree passed all 100 CPU tests on Python 3.13.1, PyTorch 2.12.1 CPU and Transformers 5.6.2. Ruff lint and format, strict mypy on the core and profiler, and compilation of GPU entry points also passed. [Dependency profile](compatibility.md)

- The diagnostic CLI exercised five schedules across FP32/BF16 and eager/SDPA. Logical cache counts were 4, 6 and 10 for the four-layer fixture at 1, 2 and 4 passes. Offline replay validated version ordering on both the tiny H100 trace and the current 1.7B trace with explicitly scheduled recomputations. The 1.7B trace still contains larger numerical tails than the tiny run. [Parity diagnostics](parity_diagnostics.md)
- Qwen3.5 tiny HF tests verified exact single-pass logits, shifted cache positions, separate convolution and recurrent state, gradients against an independent unroll and strict checkpoint reload. [Qwen3.5 scope](qwen35.md)
- CPU tests covered analytic inference and learner cost, early budget crossing and checkpoint-ledger replay with a trainer stub. The cross-check used the historical Qwen3-1.7B architecture and FLOP estimate. [Profiler validation](compute_profiler.md)
- The depth evaluator ran a tiny CPU checkpoint through all three damping modes and two depths, emitted costed results and marked missing checkpoints. Dynamic policy tests checked trace identity and shared parameter gradients. [Depth evaluation](depth_evaluation.md) · [Dynamic depth](dynamic_depth.md)

Native parity, live budget stopping, the Qwen3.5 GPU backend and full-task depth curves still require accelerator qualification. The production training environment and ongoing run were isolated from this worktree.

## Experimental methods

The integrated five-method worktree passed 136 CPU tests on the locked research profile. Cross-depth tests exercise a real tiny Qwen3 optimizer update with fixed, random-group and mixed-group rollouts. The gradient probe uses paired teacher-forced inputs and an independent unroll oracle for the shared gradient. The loop-wise probe checks that its final readout matches the standard HF forward and leaves the model unmodified. Learned damping tests cover scalar gradients and exact fixed-alpha readout parity in FP32 and BF16. The curriculum tests use a single compute ledger convention, check whole-update stop and overshoot, and replay the next depth on resume. [Prototype entry points](experiments/README.md)
