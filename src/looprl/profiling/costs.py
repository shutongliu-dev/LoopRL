"""Useful model FLOPs for causal text rollout and full-parameter policy updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from .model import ModelProfile, integer

LogitPositions = Literal["all", "response"]


@dataclass(frozen=True)
class Trajectory:
    prompt_tokens: int
    response_tokens: int

    def __post_init__(self) -> None:
        integer(self.prompt_tokens, "prompt_tokens")
        integer(self.response_tokens, "response_tokens", minimum=0)


@dataclass(frozen=True)
class ForwardEstimate:
    input_tokens: int
    causal_pairs: int
    logit_positions: int
    logical_layer_calls: int
    projection_flops: int
    mlp_flops: int
    full_attention_flops: int
    linear_attention_flops: int
    damping_flops: int
    lm_head_flops: int

    @property
    def layer_flops(self) -> int:
        return (
            self.projection_flops
            + self.mlp_flops
            + self.full_attention_flops
            + self.linear_attention_flops
        )

    @property
    def total_flops(self) -> int:
        return self.layer_flops + self.damping_flops + self.lm_head_flops


def estimate_forward(
    profile: ModelProfile, *, input_tokens: int, causal_pairs: int, logit_positions: int
) -> ForwardEstimate:
    """Count useful work over all query tokens and their visible causal keys."""
    integer(input_tokens, "input_tokens", minimum=0)
    integer(causal_pairs, "causal_pairs", minimum=input_tokens)
    integer(logit_positions, "logit_positions", minimum=0)
    if logit_positions > input_tokens or (not input_tokens and causal_pairs):
        raise ValueError("Invalid forward shape or output positions")

    hidden = profile.hidden_size
    full_layers = profile.logical_full_attention_layers
    linear_layers = profile.logical_linear_attention_layers
    gqa = profile.grouped_attention
    delta = profile.gated_delta_net
    projection_weights = 0 if gqa is None else full_layers * gqa.projection_weights(hidden)
    if delta is not None:
        projection_weights += linear_layers * delta.projection_weights(hidden)
    linear_flops = 0
    if delta is not None:
        conv_and_state = 2 * delta.convolution_weights + delta.recurrence_flops_per_token
        linear_flops = input_tokens * linear_layers * conv_and_state
    return ForwardEstimate(
        input_tokens=input_tokens,
        causal_pairs=causal_pairs,
        logit_positions=logit_positions,
        logical_layer_calls=input_tokens * len(profile.logical_layers),
        projection_flops=2 * input_tokens * projection_weights,
        mlp_flops=6
        * input_tokens
        * hidden
        * profile.intermediate_size
        * len(profile.logical_layers),
        full_attention_flops=0
        if gqa is None
        else causal_pairs * full_layers * gqa.flops_per_causal_pair,
        linear_attention_flops=linear_flops,
        damping_flops=3 * input_tokens * hidden * profile.damping_passes,
        lm_head_flops=2 * logit_positions * hidden * profile.vocab_size,
    )


def _triangle(n: int) -> int:
    return n * (n + 1) // 2


def _sum_triangles(n: int) -> int:
    return n * (n + 1) * (n + 2) // 6


@dataclass(frozen=True)
class RolloutEstimate:
    prefill: ForwardEstimate
    decode: ForwardEstimate
    prompt_tokens: int
    response_tokens: int
    use_cache: bool

    @property
    def prefill_flops(self) -> int:
        return self.prefill.total_flops

    @property
    def decode_flops(self) -> int:
        return self.decode.total_flops

    @property
    def total_flops(self) -> int:
        return self.prefill_flops + self.decode_flops


def estimate_rollout(
    profile: ModelProfile, trajectories: Iterable[Trajectory], *, use_cache: bool = True
) -> RolloutEstimate:
    """Count one prefill logit and one later decode logit per emitted token."""
    prompt_tokens = response_tokens = 0
    prefill_tokens = prefill_pairs = prefill_logits = 0
    decode_tokens = decode_pairs = decode_logits = 0
    for row in trajectories:
        prompt, response = row.prompt_tokens, row.response_tokens
        prompt_tokens += prompt
        response_tokens += response
        if not response:
            continue
        prefill_tokens += prompt
        prefill_pairs += _triangle(prompt)
        prefill_logits += 1
        decode_steps = response - 1
        decode_logits += decode_steps
        if use_cache:
            decode_tokens += decode_steps
            decode_pairs += decode_steps * prompt + _triangle(decode_steps)
        else:
            end = prompt + decode_steps
            decode_tokens += _triangle(end) - _triangle(prompt)
            decode_pairs += _sum_triangles(end) - _sum_triangles(prompt)

    prefill = estimate_forward(
        profile,
        input_tokens=prefill_tokens,
        causal_pairs=prefill_pairs,
        logit_positions=prefill_logits,
    )
    decode = estimate_forward(
        profile,
        input_tokens=decode_tokens,
        causal_pairs=decode_pairs,
        logit_positions=decode_logits,
    )
    return RolloutEstimate(prefill, decode, prompt_tokens, response_tokens, use_cache)


@dataclass(frozen=True)
class LearnerWork:
    """Forward counts from the training algorithm and independently executed diagnostics."""

    actor_epochs: int = 1
    old_policy_forwards: int = 0
    reference_forwards: int = 0
    gradient_checkpointing: bool = False
    actor_logits: LogitPositions = "all"
    reference_logits: LogitPositions = "all"

    def __post_init__(self) -> None:
        for name in ("actor_epochs", "old_policy_forwards", "reference_forwards"):
            integer(getattr(self, name), name, minimum=0)
        if self.actor_logits not in ("all", "response") or self.reference_logits not in (
            "all",
            "response",
        ):
            raise ValueError("Logit positions must be 'all' or 'response'")


@dataclass(frozen=True)
class TrainingEstimate:
    rollout: RolloutEstimate
    actor_forward_flops: int
    actor_backward_flops: int
    actor_recompute_flops: int
    old_policy_flops: int
    reference_flops: int

    @property
    def useful_flops(self) -> int:
        return (
            self.rollout.total_flops
            + self.actor_forward_flops
            + self.actor_backward_flops
            + self.old_policy_flops
            + self.reference_flops
        )

    @property
    def total_flops(self) -> int:
        return self.useful_flops + self.actor_recompute_flops


def estimate_learner_forward(
    profile: ModelProfile, trajectories: Iterable[Trajectory], *, logits: LogitPositions = "all"
) -> ForwardEstimate:
    """Count useful, unpadded full-sequence work for one learner pass per row."""
    if logits not in ("all", "response"):
        raise ValueError("Logit positions must be 'all' or 'response'")
    tokens = pairs = positions = 0
    for row in trajectories:
        length = row.prompt_tokens + row.response_tokens
        tokens += length
        pairs += _triangle(length)
        positions += length if logits == "all" else row.response_tokens
    return estimate_forward(
        profile, input_tokens=tokens, causal_pairs=pairs, logit_positions=positions
    )


def estimate_training_step(
    actor: ModelProfile,
    trajectories: Iterable[Trajectory],
    *,
    work: LearnerWork = LearnerWork(),
    rollout_model: ModelProfile | None = None,
    reference_model: ModelProfile | None = None,
    use_cache: bool = True,
) -> TrainingEstimate:
    """Count an end-to-end update using full-parameter backward ≈ twice forward."""
    if work.reference_forwards and reference_model is None:
        raise ValueError("Supply reference_model for reference forwards")
    rows = tuple(trajectories)
    learner = estimate_learner_forward(actor, rows, logits=work.actor_logits)
    reference_flops = 0
    if work.reference_forwards and reference_model is not None:
        reference = estimate_learner_forward(reference_model, rows, logits=work.reference_logits)
        reference_flops = reference.total_flops * work.reference_forwards
    actor_forward = learner.total_flops * work.actor_epochs
    return TrainingEstimate(
        rollout=estimate_rollout(rollout_model or actor, rows, use_cache=use_cache),
        actor_forward_flops=actor_forward,
        actor_backward_flops=2 * actor_forward,
        actor_recompute_flops=learner.layer_flops * work.actor_epochs
        if work.gradient_checkpointing
        else 0,
        old_policy_flops=learner.total_flops * work.old_policy_forwards,
        reference_flops=reference_flops,
    )
