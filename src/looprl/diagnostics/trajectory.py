"""Teacher-force one fixed trajectory through cached and recomputed Qwen3 forwards."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from transformers.cache_utils import Cache

from .metrics import compare_log_probs, flatten_distribution_metrics, normalize_logits
from .trace import Qwen3Tracer, TraceFrame, compare_boundaries, select_boundary_rows


@dataclass(frozen=True)
class TokenTrajectory:
    input_ids: Tensor
    attention_mask: Tensor
    prefix_length: int
    position_ids: Tensor | None = None

    def __post_init__(self) -> None:
        ids, mask = self.input_ids, self.attention_mask
        if ids.ndim != 2 or ids.dtype != torch.long or not ids.shape[0]:
            raise ValueError("Provide a nonempty [batch, sequence] int64 token tensor")
        if mask.shape != ids.shape or mask.dtype != torch.bool or mask.device != ids.device:
            raise ValueError("Provide a boolean left-padding mask aligned with token ids")
        if not 1 <= self.prefix_length < ids.shape[-1] - 1:
            raise ValueError("Trajectory must contain a prefix and at least two response tokens")
        if (mask[:, :-1] & ~mask[:, 1:]).any() or not mask[:, self.prefix_length - 1].all():
            raise ValueError("Each prefix needs valid tokens and may only be left padded")
        pos = self.position_ids
        if pos is not None and (
            pos.shape != ids.shape
            or pos.device != ids.device
            or pos.dtype != torch.long
            or (pos < 0).any()
        ):
            raise ValueError("Position ids must be nonnegative and aligned with token ids")

    def positions(self) -> Tensor:
        if self.position_ids is not None:
            return self.position_ids
        return (self.attention_mask.long().cumsum(-1) - 1).clamp_min(0)


@dataclass(frozen=True)
class ForwardScores:
    logits: Tensor
    hidden: TraceFrame | None


@dataclass(frozen=True)
class TrajectoryScores:
    prefill: ForwardScores
    decode: tuple[ForwardScores, ...]
    input_ids: Tensor
    position_ids: Tensor
    labels: Tensor
    token_mask: Tensor
    logical_cache_slots: int


def _audit_cache(cache: Cache, num_slots: int, length: int) -> int:
    if len(cache.layers) != num_slots:
        raise ValueError(f"Expected {num_slots} logical cache slots, found {len(cache.layers)}")
    storage = set()
    for index, layer in enumerate(cache.layers):
        if cache.get_seq_length(index) != length:
            raise ValueError(f"Cache length mismatch in logical slot {index}")
        for tensor in (layer.keys, layer.values):
            if tensor is None or not tensor.numel():
                raise ValueError(f"Empty KV tensor in logical slot {index}")
            pointer = tensor.untyped_storage().data_ptr()
            if pointer in storage:
                raise ValueError(f"Aliased KV storage in logical slot {index}")
            storage.add(pointer)
    return num_slots


@torch.inference_mode()
def score_hf_trajectory(
    model: nn.Module, trajectory: TokenTrajectory, *, cached: bool, trace_hidden: bool = True
) -> TrajectoryScores:
    if model.training:
        raise ValueError("Trajectory diagnostics require an eval-mode HF model")
    ids, mask = trajectory.input_ids, trajectory.attention_mask
    prefix, length = trajectory.prefix_length, ids.shape[1]
    position_ids = trajectory.positions()
    saved_ids = ids.detach().to(device="cpu", copy=True)
    labels = saved_ids[:, 1:]
    token_mask = (mask[:, :-1] & mask[:, 1:]).detach().cpu()
    tracer = Qwen3Tracer(model, backend="hf") if trace_hidden else None
    loop = getattr(model.config, "loop_config", None)
    physical_count = model.config.num_hidden_layers
    num_slots = physical_count if loop is None else len(loop.logical_layers(physical_count))
    slots = 0
    cache = None
    frames = []
    with tracer if tracer is not None else nullcontext():
        for end in range(prefix, length):
            prefill = end == prefix
            start = 0 if prefill or not cached else end - 1
            output = model(
                input_ids=ids[:, start:end],
                attention_mask=mask[:, :end],
                position_ids=position_ids[:, start:end],
                past_key_values=cache,
                use_cache=cached,
            )
            if cached:
                cache = output.past_key_values
                if cache is None:
                    raise ValueError("HF returned no cache for the cached probe")
                slots = _audit_cache(cache, num_slots, end)
            rows = token_mask[:, :prefix] if prefill else token_mask[:, end - 1 : end]
            if not prefill and not cached:
                # Recompute the whole prefix, but compare only this incremental decode row.
                rows = torch.zeros_like(token_mask[:, :end])
                rows[:, -1] = token_mask[:, end - 1]
            frames.append(
                ForwardScores(
                    logits=(output.logits if prefill else output.logits[:, -1:]).detach().cpu(),
                    hidden=select_boundary_rows(tracer.frames.pop(), rows) if tracer else None,
                )
            )
    return TrajectoryScores(
        frames[0],
        tuple(frames[1:]),
        saved_ids,
        position_ids.detach().to(device="cpu", copy=True),
        labels,
        token_mask,
        slots,
    )


def compare_trajectories(
    current: TrajectoryScores,
    behavior: TrajectoryScores,
    *,
    current_reduction: torch.dtype = torch.float32,
    behavior_reduction: torch.dtype = torch.float32,
) -> dict[str, object]:
    if (
        not torch.equal(current.input_ids, behavior.input_ids)
        or not torch.equal(current.position_ids, behavior.position_ids)
        or not torch.equal(current.labels, behavior.labels)
        or not torch.equal(current.token_mask, behavior.token_mask)
        or len(current.decode) != len(behavior.decode)
    ):
        raise ValueError("The two traces must score the same tokens and positions")
    split = current.prefill.logits.shape[1]
    if split != behavior.prefill.logits.shape[1]:
        raise ValueError("Trajectories must agree on the prefill length")
    report: dict[str, object] = {}
    for phase, lhs, rhs, region in (
        ("prefill", (current.prefill,), (behavior.prefill,), slice(0, split)),
        ("decode", current.decode, behavior.decode, slice(split, None)),
    ):
        lhs_logits = torch.cat([frame.logits for frame in lhs], dim=1)
        rhs_logits = torch.cat([frame.logits for frame in rhs], dim=1)
        report[phase] = flatten_distribution_metrics(
            compare_log_probs(
                normalize_logits(lhs_logits, reduction_dtype=current_reduction),
                normalize_logits(rhs_logits, reduction_dtype=behavior_reduction),
                current.labels[:, region],
                token_mask=current.token_mask[:, region],
                top_k=min(5, lhs_logits.shape[-1]),
            )
        )
        if (lhs[0].hidden is None) != (rhs[0].hidden is None):
            raise ValueError("Both trajectories must use the same hidden trace setting")
        if lhs[0].hidden is not None:
            reports = []
            for left, right in zip(lhs, rhs, strict=True):
                if left.hidden is None or right.hidden is None:
                    raise ValueError("Hidden trace missing from a forward")
                boundaries = compare_boundaries(left.hidden, right.hidden)
                reports.append([asdict(row) for row in boundaries])
            report[f"{phase}_hidden_by_forward"] = reports
    return report
