# Changelog

## Unreleased

- Define the fixed-depth Qwen3 architecture and pin the upstream integration profiles.
- Implement the CPU-validated HF learner and dynamic cache reference.


- Add padded veRL FSDP2 learner configuration and one- and two-H100 FP32 and BF16 verification.

- Add native vLLM fixed-depth rollout with independent recurrent cache slots.
- Validate three dual-H100 synchronous GRPO updates with Ray, FSDP2, and weight version auditing.
