# veRL learner verification

The learner profile in `looprl.integrations.verl` registers the LoopRL checkpoint via veRL's external_lib setting and initializes upstream FSDP2 with one or two NCCL ranks. It uses padded SDPA, disables fused loss and Liger, keeps Ulysses at one, and reshards each physical layer while reusing its weights across passes. Enable non-reentrant activation recomputation by default. The forward-only reference is initialized from its own explicit checkpoint.

## Reference server profile

For Linux x86-64 and Python 3.10, reproduce the tested package set in a fresh environment. The package list reflects the H100 environment used for validation. The native vLLM profile uses a separate stack.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/learner-cu128.txt
git clone --branch v0.9.1 --depth 1 https://github.com/verl-project/verl.git vendor/verl
test "$(git -C vendor/verl rev-parse HEAD)" = 1876b06d0a3e4e71e06230be10af14492ca8a75b
python -m pip install --no-deps -e vendor/verl -e .
python -m pip check
```

The test uses a deterministic tiny Qwen3 checkpoint and synthetic token trajectories. It verifies independent gradients, AdamW state, frozen reference scores and exact checkpoint replay. Use GPUs allocated to this test and a fresh output directory for each launch.

```sh
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 \
  tests/distributed/validate_verl_learner.py --world-size 1 --output outputs/m2-fp32-1gpu

CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 \
  tests/distributed/validate_verl_learner.py --world-size 1 --compute-dtype bf16 \
  --output outputs/m2-bf16-1gpu

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  tests/distributed/validate_verl_learner.py --world-size 2 --output outputs/m2-fp32-2gpu
```

The two-device launcher uses the same four trajectories and microbatch size as the one-device launcher. It checks the requested world size and fails if the configuration and CUDA/NCCL group disagree. See [validation](validation.md) for executed profiles.
