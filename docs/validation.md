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
