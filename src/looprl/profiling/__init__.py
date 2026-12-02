"""Dependency-free LoopRL compute accounting."""

from .budget import TrainingBudget
from .costs import (
    ForwardEstimate,
    LearnerWork,
    RolloutEstimate,
    TrainingEstimate,
    Trajectory,
    estimate_forward,
    estimate_learner_forward,
    estimate_rollout,
    estimate_training_step,
)
from .model import GatedDeltaNet, GroupedAttention, LayerKind, ModelProfile
from .runtime import (
    PerformanceReport,
    RuntimeObservation,
    TheoreticalPeak,
    report_performance,
)

__all__ = [
    "ForwardEstimate",
    "GatedDeltaNet",
    "GroupedAttention",
    "LayerKind",
    "LearnerWork",
    "ModelProfile",
    "PerformanceReport",
    "RolloutEstimate",
    "RuntimeObservation",
    "TheoreticalPeak",
    "TrainingBudget",
    "TrainingEstimate",
    "Trajectory",
    "estimate_forward",
    "estimate_learner_forward",
    "estimate_rollout",
    "estimate_training_step",
    "report_performance",
]
