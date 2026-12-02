"""Observe fixed-depth Qwen3 boundaries through removable forward hooks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle


@dataclass(frozen=True)
class StageKey:
    logical_layer: int
    physical_layer: int | None
    stage: str


@dataclass(frozen=True)
class BoundaryError:
    logical_layer: int
    physical_layer: int | None
    stage: str
    mean_abs: float
    rms: float
    max_abs: float
    relative_rms: float | None


TraceFrame = dict[StageKey, Tensor]


def _tensor(output: Tensor | tuple[Tensor, ...]) -> Tensor:
    return output if isinstance(output, Tensor) else output[0]


def _residual(inputs: tuple[Tensor, ...]) -> Tensor:
    # The native API can pass a delta plus a residual to its fused normalization.
    return inputs[0] + inputs[1] if len(inputs) == 2 else inputs[0]


class Qwen3Tracer:
    """Capture one frame per forward for an eager HF or TP=1 native executor."""

    def __init__(self, model: nn.Module, *, backend: Literal["hf", "vllm"]):
        if backend not in ("hf", "vllm"):
            raise ValueError("Expected the hf or vllm Qwen3 backend")
        self.model = model
        self.native = backend == "vllm"
        config = model.config
        self.schedule = getattr(config, "loop_config", None)
        self.layers = model.model.layers
        count = config.num_hidden_layers
        self.physical = (
            tuple(range(count)) if self.schedule is None else self.schedule.logical_layers(count)
        )
        self.damped_starts: set[int] = set()
        self.damped_ends: set[int] = set()
        if self.schedule is not None and self.schedule.should_damp:
            _, block, _ = self.schedule.stages(count)
            self.damped_starts.update(
                self.schedule.start_layer + k * len(block) for k in range(self.schedule.num_loops)
            )
            self.damped_ends.update(start + len(block) - 1 for start in self.damped_starts)
        self.frames: list[TraceFrame] = []
        self._handles: list[RemovableHandle] = []
        self._current: TraceFrame = {}
        self._logical = -1
        self._post_attention: Tensor | None = None
        self._physical_storage: dict[int, int] = {}

    def __enter__(self) -> Qwen3Tracer:
        if self._handles:
            raise RuntimeError("Trace hooks are already installed")
        try:
            self._install_hooks()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _install_hooks(self) -> None:
        for physical, layer in enumerate(self.layers):
            self._handles.append(
                layer.input_layernorm.register_forward_pre_hook(self._start_layer(physical))
            )
            self._handles.append(
                layer.input_layernorm.register_forward_hook(self._stage_hook("input_norm"))
            )
            # A repeated native call bypasses the physical Attention wrapper, but uses o_proj.
            attention = layer.self_attn.o_proj if self.native else layer.self_attn
            self._handles.append(attention.register_forward_hook(self._stage_hook("attention")))
            self._handles.append(
                layer.post_attention_layernorm.register_forward_pre_hook(self._before_post_norm)
            )
            self._handles.append(
                layer.post_attention_layernorm.register_forward_hook(self._after_post_norm)
            )
            self._handles.append(layer.mlp.register_forward_hook(self._after_mlp))
            if not self.native:
                self._handles.append(layer.register_forward_hook(self._stage_hook("layer_output")))
        norm = self.model.model.norm
        self._handles.append(norm.register_forward_pre_hook(self._before_final_norm))
        self._handles.append(norm.register_forward_hook(self._finish))

    def _capture(self, stage: str, value: Tensor, *, logical: int | None = None) -> Tensor:
        logical = self._logical if logical is None else logical
        physical = self.physical[logical] if logical < len(self.physical) else None
        key = StageKey(logical, physical, stage)
        if key in self._current:
            raise RuntimeError(f"Duplicate trace boundary {key}")
        # CPU can share the original allocation unless copy is explicit. Fused add/RMSNorm
        # can mutate the original native residual after a hook has returned.
        copied = value.detach().to(device="cpu", copy=True)
        self._current[key] = copied
        return copied

    def _start_layer(self, physical: int) -> Callable[[nn.Module, tuple[Tensor, ...]], None]:
        def hook(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            self._logical += 1
            if self._logical >= len(self.physical) or self.physical[self._logical] != physical:
                raise RuntimeError("Actual decoder calls do not match the logical layer schedule")
            attn = self.layers[physical].self_attn
            projection = attn.qkv_proj if self.native else attn.q_proj
            pointer = projection.weight.untyped_storage().data_ptr()
            if self._physical_storage.setdefault(physical, pointer) != pointer:
                raise RuntimeError("A repeated logical call changed its physical Q projection")
            incoming = _residual(inputs)
            if self._logical - 1 in self.damped_ends:
                self._capture("damping_output", incoming, logical=self._logical - 1)
            if self._logical in self.damped_starts:
                self._capture("damping_input", incoming)
            self._capture("layer_input", incoming)

        return hook

    def _stage_hook(
        self, stage: str
    ) -> Callable[[nn.Module, tuple[object, ...], Tensor | tuple[Tensor, ...]], None]:
        def hook(
            module: nn.Module, args: tuple[object, ...], output: Tensor | tuple[Tensor, ...]
        ) -> None:
            self._capture(stage, _tensor(output))

        return hook

    def _before_post_norm(self, module: nn.Module, args: tuple[Tensor, ...]) -> None:
        self._capture("attention_residual", _residual(args))

    def _after_post_norm(
        self, module: nn.Module, args: tuple[Tensor, ...], output: Tensor | tuple[Tensor, ...]
    ) -> None:
        self._capture("post_attention_norm", _tensor(output))
        if self.native:
            if not isinstance(output, tuple) or len(output) != 2:
                raise RuntimeError("Expected native normalization output and residual")
            self._post_attention = self._capture("post_attention_carry", output[1])
        else:
            key = StageKey(self._logical, self.physical[self._logical], "attention_residual")
            self._capture("post_attention_carry", self._current[key])

    def _after_mlp(self, module: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
        mlp = self._capture("mlp", output)
        if self.native:
            assert self._post_attention is not None
            self._capture("layer_output", self._post_attention + mlp)
            self._post_attention = None

    def _before_final_norm(self, module: nn.Module, args: tuple[Tensor, ...]) -> None:
        if self._logical != len(self.physical) - 1:
            raise RuntimeError("Final normalization occurred before completing the schedule")
        incoming = _residual(args)
        if self._logical in self.damped_ends:
            self._capture("damping_output", incoming)
        self._capture("final_norm_input", incoming, logical=len(self.physical))

    def _finish(
        self, module: nn.Module, args: tuple[Tensor, ...], output: Tensor | tuple[Tensor, ...]
    ) -> None:
        self._capture("final_norm", _tensor(output), logical=len(self.physical))
        if len(set(self._physical_storage.values())) != len(self.layers):
            raise RuntimeError("Physical layers unexpectedly share Q projection storage")
        self.frames.append(self._current)
        self._current = {}
        self._logical = -1


def select_boundary_rows(frame: TraceFrame, token_mask: Tensor) -> TraceFrame:
    """Align padded HF or flattened native traces by valid token rows in execution order."""
    if token_mask.dtype != torch.bool or not token_mask.any():
        raise ValueError("At least one diagnostic token row is required")
    mask = token_mask.detach().cpu().flatten()
    rows = {}
    for key, value in frame.items():
        values = value.reshape(-1, value.shape[-1])
        if len(values) != len(mask):
            raise ValueError(f"Input token mask does not align with {key}")
        rows[key] = values[mask]
    return rows


def compare_boundaries(reference: TraceFrame, observed: TraceFrame) -> list[BoundaryError]:
    if reference.keys() != observed.keys() or not reference:
        raise ValueError("Expected traces of aligned logical layers and stages")
    reports = []
    for key, expected in reference.items():
        actual = observed[key]
        if expected.shape != actual.shape or not expected.numel():
            raise ValueError(f"Boundary rows are not aligned for {key}")
        expected = expected.float()
        delta = expected - actual.float()
        if not torch.isfinite(delta).all():
            raise ValueError(f"Found nonfinite activation differences for {key}")
        rms = delta.square().mean().sqrt().item()
        base_rms = expected.square().mean().sqrt().item()
        reports.append(
            BoundaryError(
                logical_layer=key.logical_layer,
                physical_layer=key.physical_layer,
                stage=key.stage,
                mean_abs=delta.abs().mean().item(),
                rms=rms,
                max_abs=delta.abs().max().item(),
                relative_rms=rms / base_rms if base_rms else None,
            )
        )
    return reports
