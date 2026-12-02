"""Keep observed performance separate from model-arithmetic FLOP estimates."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .model import integer


@dataclass(frozen=True)
class RuntimeObservation:
    wall_seconds: float
    gpu_count: int
    rollout_seconds: float | None = None
    peak_allocated_bytes: int | None = None
    peak_reserved_bytes: int | None = None
    observed_hardware_flops: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.wall_seconds) or self.wall_seconds <= 0:
            raise ValueError("wall_seconds must be positive and finite")
        integer(self.gpu_count, "gpu_count")
        if self.rollout_seconds is not None and (
            not math.isfinite(self.rollout_seconds)
            or not 0 < self.rollout_seconds <= self.wall_seconds
        ):
            raise ValueError("rollout_seconds must be positive and no greater than wall_seconds")
        for name in ("peak_allocated_bytes", "peak_reserved_bytes", "observed_hardware_flops"):
            value = getattr(self, name)
            if value is not None:
                integer(value, name, minimum=0)
        if (
            self.peak_allocated_bytes is not None
            and self.peak_reserved_bytes is not None
            and self.peak_allocated_bytes > self.peak_reserved_bytes
        ):
            raise ValueError("Allocator reserved peak cannot be below allocated peak")


@dataclass(frozen=True)
class TheoreticalPeak:
    """Per-device peak for an explicitly stated dtype, sparsity and hardware."""

    flops_per_second: float
    label: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.flops_per_second) or self.flops_per_second <= 0:
            raise ValueError("flops_per_second must be positive and finite")
        if not self.label.strip():
            raise ValueError("Label the device and peak convention")


@dataclass(frozen=True)
class PerformanceReport:
    observation: RuntimeObservation
    gpu_hours: float
    rollout_tokens_per_second: float | None
    end_to_end_tokens_per_second: float
    theoretical_peak: TheoreticalPeak | None
    estimated_mfu: float | None
    modeled_flop_utilization_with_recompute: float | None
    measured_hw_flop_utilization: float | None


def report_performance(
    observation: RuntimeObservation,
    *,
    rollout_tokens: int,
    end_to_end_tokens: int,
    useful_model_flops: int,
    modeled_flops_with_recompute: int,
    peak: TheoreticalPeak | None = None,
) -> PerformanceReport:
    """Use an explicit wall-time window and an aggregate device FLOP denominator."""
    integer(rollout_tokens, "rollout_tokens", minimum=0)
    integer(end_to_end_tokens, "end_to_end_tokens", minimum=0)
    integer(useful_model_flops, "useful_model_flops", minimum=0)
    integer(
        modeled_flops_with_recompute, "modeled_flops_with_recompute", minimum=useful_model_flops
    )
    capacity = (
        None
        if peak is None
        else peak.flops_per_second * observation.gpu_count * observation.wall_seconds
    )
    hardware = observation.observed_hardware_flops
    return PerformanceReport(
        observation=observation,
        gpu_hours=observation.gpu_count * observation.wall_seconds / 3600,
        rollout_tokens_per_second=(
            None
            if observation.rollout_seconds is None
            else rollout_tokens / observation.rollout_seconds
        ),
        end_to_end_tokens_per_second=end_to_end_tokens / observation.wall_seconds,
        theoretical_peak=peak,
        estimated_mfu=None if capacity is None else useful_model_flops / capacity,
        modeled_flop_utilization_with_recompute=(
            None if capacity is None else modeled_flops_with_recompute / capacity
        ),
        measured_hw_flop_utilization=(
            None if capacity is None or hardware is None else hardware / capacity
        ),
    )
