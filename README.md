# LoopRL

LoopRL retrofits pretrained language models with a fixed-depth shared block for reinforcement learning. The validated Qwen3 runtime uses veRL synchronous GRPO with an FSDP2 learner and native vLLM rollout. Qwen3.5 text has a separate Hugging Face reference backend.

See [status](STATUS.md) for verified features, [architecture](docs/architecture.md) for the model contract, and [compatibility](docs/compatibility.md) for dependency pins.

Dense-to-Loop experiments and their research record live in the main project repository. [densetolooprl](https://github.com/shutongliu-dev/densetolooprl) · [Research record (中文)](docs/research_progress.md)

The [experiment queue](docs/experiment_queue.md) defines the next comparisons and their launch gates.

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
| Hugging Face | Loop Qwen3.5 text | Tiny CPU reference with logical KV and recurrent states ([support](docs/qwen35.md)) |

## Research tools

- [Numerical diagnostics](docs/parity_diagnostics.md) for prefill, decode, cached execution and synchronized weights.
- [Compute estimates and FLOP budgets](docs/compute_profiler.md) for matched training comparisons.
- [Checkpoint-depth evaluation](docs/depth_evaluation.md) and [paired error analysis](docs/mechanism_analysis.md). Install the `research` extra for YAML plans and plots.
- [Dynamic depth reference](docs/dynamic_depth.md) for sequence-level policies and replay.
- [Experimental loop methods](docs/experiments/README.md) for cross-depth GRPO, gradient and credit probes, learnable damping, and curriculum schedules.
