# LoopRL

LoopRL retrofits dense Qwen3 checkpoints with a fixed-depth shared block for reinforcement learning. The project targets veRL synchronous GRPO with an FSDP2 learner and native vLLM rollout.

See [status](STATUS.md) for verified features, [architecture](docs/architecture.md) for the model contract, and [compatibility](docs/compatibility.md) for dependency pins.

## Reference quickstart

Use Python 3.10 or 3.11. To run CPU tests, install the matching PyTorch CPU build before installing LoopRL.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[hf,test]'
pytest -q
ruff check .
mypy
```

```python
from looprl.core import LoopConfig
from looprl.models.qwen3 import Qwen3LoopForCausalLM

model = Qwen3LoopForCausalLM.from_dense_pretrained(
    "/path/to/pinned/dense-qwen3",
    LoopConfig(start_layer=12, end_layer=16, num_loops=2, mode="damped"),
)
model.save_pretrained("checkpoints/my-loop")
```

Import `looprl.hf_registration` before loading the saved checkpoint through the HF auto classes.
Use the original checkpoint's tokenizer. Optional reference caching requires evaluation mode and
`use_cache=True`. Start a fresh cache after changing weights.

| Backend | Model | Support |
| --- | --- | --- |
| Hugging Face | Dense Qwen3 converted to fixed-depth Loop Qwen3 | FP32 and BF16 reference. Eager/SDPA with full attention and dynamic cache |
| veRL FSDP2 | Loop Qwen3 | Single and dual H100 FP32/BF16 learner and reference validated ([runbook](docs/learner.md)) |
| Native vLLM | Loop Qwen3 | Tiny vLLM 0.28.0 prefill, decode, and two-H100 synchronous GRPO verified ([runbook](docs/rollout.md)) |
