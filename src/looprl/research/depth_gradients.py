"""Measure depth-conditioned gradient alignment on paired completion tokens."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Mapping, Sequence

import torch
from torch import Tensor, nn

from looprl.core import LoopConfig

if TYPE_CHECKING:
    from looprl.models.qwen3 import Qwen3LoopForCausalLM


NamedGradients = Mapping[str, Tensor | None]
Damping = Literal["naive", "inverse_depth", "fixed"]
_GRAM_CHUNK = 1024**2


@dataclass(frozen=True)
class PairedCompletionBatch:
    input_ids: Tensor
    attention_mask: Tensor
    response_mask: Tensor
    advantages: Tensor

    def __post_init__(self) -> None:
        if self.input_ids.ndim != 2 or self.input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a rank-two long tensor")
        masks = (self.attention_mask, self.response_mask)
        if any(mask.dtype != torch.bool or mask.shape != self.input_ids.shape for mask in masks):
            raise ValueError("attention_mask and response_mask must be boolean token masks")
        if (
            self.advantages.shape != self.input_ids.shape[:1]
            or not self.advantages.is_floating_point()
        ):
            raise ValueError("Provide one floating-point advantage per sequence")
        if any(x.device != self.input_ids.device for x in (*masks, self.advantages)):
            raise ValueError("All batch tensors must be on the same device")
        if not self.advantages.isfinite().all():
            raise ValueError("Advantages must be finite")
        response = self.response_mask[:, 1:]
        valid_target = self.attention_mask[:, 1:] & self.attention_mask[:, :-1]
        if (
            self.response_mask[:, :1].any()
            or (response & ~valid_target).any()
            or not response.any()
        ):
            raise ValueError("Scored response tokens need an attended target and predecessor")


@dataclass(frozen=True)
class DepthGradients:
    losses: Mapping[int, float]
    snapshots: Mapping[int, NamedGradients]


@dataclass(frozen=True)
class GroupAlignment:
    parameter_tensors: int
    missing_gradients: tuple[int, ...]
    norms: tuple[float, ...]
    dots: tuple[tuple[float, ...], ...]
    cosine: tuple[tuple[float | None, ...], ...]


def weighted_completion_nll(logits: Tensor, batch: PairedCompletionBatch) -> Tensor:
    """Negative token-mean advantage-weighted log-probability on the fixed batch."""
    if logits.ndim != 3 or logits.shape[:2] != batch.input_ids.shape:
        raise ValueError("logits must cover the paired token batch")
    mask = batch.response_mask[:, 1:]
    scores = logits[:, :-1][mask]
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    targets = batch.input_ids[:, 1:][mask]
    logp = scores.log_softmax(dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    advantages = batch.advantages.detach().unsqueeze(1).expand_as(mask)[mask].to(logp)
    return -(advantages * logp).mean()


def snapshot_named_gradients(model: nn.Module, loss: Tensor) -> dict[str, Tensor | None]:
    """Capture trainable gradients on CPU without touching parameter .grad fields."""
    if loss.ndim != 0 or not loss.isfinite().item():
        raise ValueError("Expected a finite scalar loss")
    names_and_params = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    if not names_and_params:
        raise ValueError("No trainable parameters to compare")
    names, params = zip(*names_and_params, strict=True)
    gradients = torch.autograd.grad(loss, params, allow_unused=True)
    return {
        name: None if gradient is None else gradient.detach().to(device="cpu", copy=True)
        for name, gradient in zip(names, gradients, strict=True)
    }


def qwen3_schedules(
    start_layer: int,
    end_layer: int,
    depths: Sequence[int],
    *,
    damping: Damping = "inverse_depth",
    alpha: float | None = None,
) -> tuple[LoopConfig, ...]:
    if damping not in ("naive", "inverse_depth", "fixed"):
        raise ValueError(f"Unknown damping mode: {damping}")
    if (damping == "fixed") != (alpha is not None):
        raise ValueError("Specify alpha only for fixed damping")
    if not depths or len(set(depths)) != len(depths):
        raise ValueError("Depths must be nonempty and distinct")
    return tuple(
        LoopConfig(
            start_layer,
            end_layer,
            depth,
            mode="naive" if damping == "naive" else "damped",
            damping_alpha=alpha,
            damping_policy="fixed" if damping == "fixed" else "inverse_depth",
        )
        for depth in depths
    )


def measure_qwen3_depth_gradients(
    model: Qwen3LoopForCausalLM,
    schedules: Sequence[LoopConfig],
    batch: PairedCompletionBatch,
) -> DepthGradients:
    """Evaluate every depth on one model instance and the same fixed completion batch."""
    if torch.is_inference_mode_enabled():
        raise ValueError("Gradient analysis requires autograd outside torch.inference_mode")
    depths = [schedule.num_loops for schedule in schedules]
    if not depths or len(set(depths)) != len(depths):
        raise ValueError("Schedules must have nonempty distinct depths")
    contracts = {
        (
            schedule.start_layer,
            schedule.end_layer,
            schedule.mode,
            schedule.damping_policy,
            schedule.damping_alpha if schedule.damping_policy == "fixed" else None,
        )
        for schedule in schedules
    }
    if len(contracts) != 1:
        raise ValueError("Use one loop block and damping contract per comparison")
    for schedule in schedules:
        schedule.stages(model.config.num_hidden_layers)

    original_loop = model.config.loop
    training_flags = [(module, module.training) for module in model.modules()]
    losses: dict[int, float] = {}
    snapshots: dict[int, NamedGradients] = {}
    position_ids = (batch.attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
    try:
        model.eval()
        with torch.enable_grad():
            for schedule in schedules:
                depth = schedule.num_loops
                model.config.loop = schedule.to_dict()
                logits = model(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                ).logits
                loss = weighted_completion_nll(logits, batch)
                losses[depth] = loss.item()
                snapshots[depth] = snapshot_named_gradients(model, loss)
    finally:
        model.config.loop = original_loop
        for module, was_training in training_flags:
            module.training = was_training
    return DepthGradients(losses, snapshots)


def qwen3_parameter_groups(
    parameter_names: Sequence[str], schedule: LoopConfig
) -> dict[str, tuple[str, ...]]:
    """Partition by physical decoder range and component of the repeated block."""
    groups: dict[str, list[str]] = {"global": list(parameter_names)}
    for name in parameter_names:
        if not name.startswith("model.layers."):
            groups.setdefault("non_decoder", []).append(name)
            continue
        _, _, index, suffix = name.split(".", maxsplit=3)
        physical = int(index)
        if physical < schedule.start_layer:
            groups.setdefault("prelude", []).append(name)
        elif physical >= schedule.end_layer:
            groups.setdefault("coda", []).append(name)
        else:
            groups.setdefault("shared", []).append(name)
            component = suffix.split(".", maxsplit=1)[0]
            if component in ("self_attn", "mlp"):
                groups.setdefault(f"shared_{component}", []).append(name)
    return {name: tuple(members) for name, members in groups.items() if members}


def _tensor_gram(gradients: Sequence[Tensor | None]) -> Tensor:
    gram = torch.zeros((len(gradients), len(gradients)), dtype=torch.float64)
    present = [(index, grad) for index, grad in enumerate(gradients) if grad is not None]
    if not present:
        return gram
    shape = present[0][1].shape
    if any(
        grad.shape != shape or grad.layout != torch.strided or not grad.is_floating_point()
        for _, grad in present
    ):
        raise ValueError("Per-parameter gradients need matching shapes and a real dense dtype")
    vectors = [grad.detach().reshape(-1) for _, grad in present]
    step_gram = torch.zeros((len(vectors), len(vectors)), dtype=torch.float64)
    for offset in range(0, vectors[0].numel(), _GRAM_CHUNK):
        chunk = torch.stack(
            [
                vector[offset : offset + _GRAM_CHUNK].to(device="cpu", dtype=torch.float64)
                for vector in vectors
            ]
        )
        step_gram += chunk @ chunk.T
    if not step_gram.isfinite().all():
        raise ValueError("Non-finite gradient dot product")
    indices = torch.tensor([index for index, _ in present])
    gram[indices[:, None], indices[None, :]] = step_gram
    return gram


def gradient_alignment(
    snapshots: Mapping[int, NamedGradients],
    groups: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, GroupAlignment]:
    """Compare snapshots in mapping order, treating unconnected gradient slots as zeros."""
    if not snapshots:
        raise ValueError("At least one depth snapshot is required")
    columns = tuple(snapshots.values())
    names = set(columns[0])
    if not names or any(set(column) != names for column in columns):
        raise ValueError("Snapshots must share a nonempty named-parameter inventory")
    selected = groups if groups is not None else {"global": tuple(sorted(names))}
    if not selected:
        raise ValueError("At least one parameter group is required")
    for group, members in selected.items():
        if not members or len(set(members)) != len(members) or not set(members) <= names:
            raise ValueError(f"Group {group!r} contains empty, duplicate or unknown names")

    grams: dict[str, Tensor] = {}
    reports = {}
    for group, members in selected.items():
        gram = torch.zeros((len(columns), len(columns)), dtype=torch.float64)
        for param in members:
            if param not in grams:
                grams[param] = _tensor_gram([column[param] for column in columns])
            gram += grams[param]
        if not gram.isfinite().all():
            raise ValueError(f"Non-finite gradient dot product in {group!r}")
        norms = tuple(math.sqrt(value) for value in gram.diag().tolist())
        dots = tuple(tuple(row) for row in gram.tolist())
        cosine = tuple(
            tuple(
                min(1.0, max(-1.0, dot / left / right)) if left and right else None
                for dot, right in zip(row, norms, strict=True)
            )
            for row, left in zip(dots, norms, strict=True)
        )
        missing = tuple(sum(column[param] is None for param in members) for column in columns)
        reports[group] = GroupAlignment(len(members), missing, norms, dots, cosine)
    return reports


def run_tiny_probe(
    *, damping: Damping = "inverse_depth", alpha: float | None = None, seed: int = 17
) -> dict[str, object]:
    """Exercise the reference model with synthetic tokens and fixed signed advantages."""
    from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM

    depths = (1, 2, 3, 4)
    schedules = qwen3_schedules(1, 3, depths, damping=damping, alpha=alpha)
    config = Qwen3LoopConfig(
        vocab_size=37,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Qwen3LoopForCausalLM(config)
    token_ids = torch.tensor([[0, 4, 9, 2, 11, 7], [6, 8, 17, 13, 1, 5]])
    attention = token_ids.ne(0)
    response = torch.tensor(
        [[False, False, False, False, True, True], [False, False, False, True, True, True]]
    )
    batch = PairedCompletionBatch(token_ids, attention, response, torch.tensor([1.0, -1.0]))
    probe = measure_qwen3_depth_gradients(model, schedules, batch)
    groups = qwen3_parameter_groups(tuple(probe.snapshots[1]), schedules[0])
    alignments = gradient_alignment(probe.snapshots, groups)
    return {
        "model": "synthetic tiny HF Qwen3",
        "design": "paired_teacher_forced",
        "loss": "token_mean_advantage_weighted_completion_nll",
        "seed": seed,
        "depths": depths,
        "damping": damping,
        "alphas": [schedule.alpha if schedule.mode == "damped" else 1.0 for schedule in schedules],
        "scored_tokens": int(response.sum()),
        "losses": probe.losses,
        "groups": {name: asdict(report) for name, report in alignments.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--damping", choices=("naive", "inverse_depth", "fixed"), default="inverse_depth"
    )
    parser.add_argument("--alpha", type=float, help="Damping coefficient for fixed mode")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, help="Write to a new JSON file instead of stdout")
    args = parser.parse_args()
    if (args.damping == "fixed") != (args.alpha is not None):
        parser.error("--alpha is required for fixed damping and is only valid in that mode")
    torch.set_num_threads(1)
    report = run_tiny_probe(damping=args.damping, alpha=args.alpha, seed=args.seed)
    formatted = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(formatted)
    else:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(formatted + "\n")


if __name__ == "__main__":
    main()
