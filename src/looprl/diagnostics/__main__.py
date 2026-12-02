"""Run the offline CPU Qwen3 parity matrix without checkpoints or a GPU."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM

from looprl.core import LoopConfig
from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM

from .trajectory import TokenTrajectory, compare_trajectories, score_hf_trajectory


def run_cpu_matrix(*, trace_hidden: bool = True) -> dict[str, object]:
    base = Qwen3Config(
        vocab_size=37,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        pad_token_id=0,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        dense = Qwen3ForCausalLM(deepcopy(base))
        weights = dense.state_dict()
        parameters = sum(p.numel() for p in dense.parameters())
    ids = torch.tensor([[0, 0, 4, 5, 6, 7], [0, 9, 8, 14, 12, 11], [7, 6, 5, 4, 3, 8]])
    trajectory = TokenTrajectory(ids, ids.ne(0), prefix_length=4)
    results = []
    for mode, loops in (("dense", 1), ("naive", 2), ("naive", 4), ("damped", 2), ("damped", 4)):
        scores = {}
        comparisons = {}
        logical_layers = base.num_hidden_layers
        for attention in ("eager", "sdpa"):
            for dtype in (torch.float32, torch.bfloat16):
                config = deepcopy(base)
                if mode == "dense":
                    model_cls = Qwen3ForCausalLM
                else:
                    schedule = LoopConfig(1, 3, loops, mode)
                    logical_layers = len(schedule.logical_layers(config.num_hidden_layers))
                    config = Qwen3LoopConfig.from_dense(config, schedule)
                    model_cls = Qwen3LoopForCausalLM
                config._attn_implementation = attention
                model = model_cls(config).eval()
                model.load_state_dict(weights, strict=True)
                model.to(dtype)
                if sum(p.numel() for p in model.parameters()) != parameters:
                    raise ValueError("Loop architecture changed the physical parameter count")
                cached = score_hf_trajectory(
                    model, trajectory, cached=True, trace_hidden=trace_hidden
                )
                uncached = score_hf_trajectory(
                    model, trajectory, cached=False, trace_hidden=trace_hidden
                )
                scores[attention, dtype] = cached
                comparisons[f"cache/{attention}/{dtype}"] = compare_trajectories(cached, uncached)
        for attention in ("eager", "sdpa"):
            bf16 = scores[attention, torch.bfloat16]
            fp32 = scores[attention, torch.float32]
            comparisons[f"precision/{attention}"] = compare_trajectories(fp32, bf16)
            comparisons[f"log_softmax/{attention}/same_bf16_logits"] = compare_trajectories(
                bf16, bf16, behavior_reduction=torch.bfloat16
            )
        for dtype in (torch.float32, torch.bfloat16):
            comparisons[f"attention/eager_vs_sdpa/{dtype}"] = compare_trajectories(
                scores["eager", dtype], scores["sdpa", dtype]
            )
        results.append(
            {
                "mode": mode,
                "loops": loops,
                "parameter_count": parameters,
                "physical_layers": base.num_hidden_layers,
                "logical_layers": logical_layers,
                "logical_kv_slots": bf16.logical_cache_slots,
                "comparisons": comparisons,
            }
        )
    return {
        "backend": "hf-cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trajectory": {
            "token_ids": ids.tolist(),
            "prefix_length": trajectory.prefix_length,
            "position_ids": trajectory.positions().tolist(),
            "left_padding": True,
        },
        "scores": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file to preserve existing artifacts")
    torch.set_num_threads(1)
    report = run_cpu_matrix(trace_hidden=not args.scores_only)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
