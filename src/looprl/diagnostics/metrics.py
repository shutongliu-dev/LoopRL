"""Teacher-forced token scores and strict cross-runtime acceptance checks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenOutlier:
    index: tuple[int, ...]
    log_prob_delta: float


@dataclass(frozen=True)
class SelectedTokenMetrics:
    total_tokens: int
    signed_mean: float
    mean: float
    median: float
    p95: float
    p99: float
    max: float
    ratio_min: float
    ratio_p01: float
    ratio_median: float
    ratio_p99: float
    ratio_max: float
    ratio_mean: float
    outside_clip_fraction: float
    ppo_clip_fraction: float | None
    outliers: tuple[TokenOutlier, ...]


@dataclass(frozen=True)
class DistributionMetrics:
    selected: SelectedTokenMetrics
    mean_forward_kl: float
    mean_reverse_kl: float
    top1_agreement: float
    top_k: int
    top_k_overlap: float


def normalize_logits(logits: Tensor, *, reduction_dtype: torch.dtype = torch.float32) -> Tensor:
    """Use an explicit log-softmax precision without changing the stored logits."""
    if (
        not logits.ndim
        or not logits.shape[-1]
        or not logits.is_floating_point()
        or not reduction_dtype.is_floating_point
    ):
        raise ValueError("Logits and their reduction dtype must be floating point")
    return logits.log_softmax(-1, dtype=reduction_dtype)


def _valid_mask(shape: torch.Size, mask: Tensor | None, device: torch.device) -> Tensor:
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    if mask.shape != shape or mask.dtype != torch.bool or mask.device != device:
        raise ValueError("A boolean token mask must match the score shape and device")
    return mask


def compare_selected_log_probs(
    current: Tensor,
    behavior: Tensor,
    *,
    token_mask: Tensor | None = None,
    advantages: Tensor | None = None,
    clip_lower: float = 0.2,
    clip_upper: float = 0.2,
    outlier_count: int = 5,
) -> SelectedTokenMetrics:
    """Score log(current / behavior) for the same tokens and trace any bad positions."""
    if current.shape != behavior.shape or current.device != behavior.device:
        raise ValueError("Current and behavior scores must be aligned on one device")
    if not current.is_floating_point() or not behavior.is_floating_point():
        raise ValueError("Token log-probs must be floating point")
    if not 0 <= clip_lower < 1 or not math.isfinite(clip_upper) or clip_upper < 0:
        raise ValueError("Invalid PPO clip bounds")
    if outlier_count < 0:
        raise ValueError("Outlier count must be nonnegative")
    mask = _valid_mask(current.shape, token_mask, current.device)
    delta = current[mask].float() - behavior[mask].float()
    ratios = delta.exp()
    if not delta.numel() or not torch.isfinite(delta).all() or not torch.isfinite(ratios).all():
        raise ValueError("Expected at least one finite scored token and importance ratio")

    below = ratios < 1 - clip_lower
    above = ratios > 1 + clip_upper
    ppo_clip_fraction = None
    if advantages is not None:
        if advantages.shape != current.shape or advantages.device != current.device:
            raise ValueError("Advantages must be aligned with the token scores")
        valid_advantages = advantages[mask]
        if not torch.isfinite(valid_advantages).all():
            raise ValueError("Expected finite advantages for every scored token")
        clipped = (below & (valid_advantages < 0)) | (above & (valid_advantages > 0))
        ppo_clip_fraction = clipped.float().mean().item()

    absolute = delta.abs()
    ids = absolute.argsort(descending=True, stable=True)[:outlier_count]
    coordinates = mask.nonzero()[ids].tolist()
    return SelectedTokenMetrics(
        total_tokens=delta.numel(),
        signed_mean=delta.mean().item(),
        mean=absolute.mean().item(),
        median=absolute.median().item(),
        p95=absolute.quantile(0.95).item(),
        p99=absolute.quantile(0.99).item(),
        max=absolute.max().item(),
        ratio_min=ratios.min().item(),
        ratio_p01=ratios.quantile(0.01).item(),
        ratio_median=ratios.quantile(0.50).item(),
        ratio_p99=ratios.quantile(0.99).item(),
        ratio_max=ratios.max().item(),
        ratio_mean=ratios.mean().item(),
        outside_clip_fraction=(below | above).float().mean().item(),
        ppo_clip_fraction=ppo_clip_fraction,
        outliers=tuple(
            TokenOutlier(tuple(index), value)
            for index, value in zip(coordinates, delta[ids].tolist(), strict=True)
        ),
    )


def compare_log_probs(
    current: Tensor,
    behavior: Tensor,
    labels: Tensor,
    *,
    token_mask: Tensor | None = None,
    advantages: Tensor | None = None,
    top_k: int = 5,
) -> DistributionMetrics:
    """Compare complete vocabularies and retain the actual selected log-probs for ratios."""
    if current.shape != behavior.shape or current.device != behavior.device:
        raise ValueError("Current and behavior vocabularies must be aligned on one device")
    if not current.ndim or not current.is_floating_point() or not behavior.is_floating_point():
        raise ValueError("Expected floating point log-prob distributions")
    if labels.shape != current.shape[:-1] or labels.device != current.device:
        raise ValueError("Labels must match the token shape and device")
    if labels.dtype != torch.long or not 1 <= top_k <= current.shape[-1]:
        raise ValueError("Expected int64 labels and a valid top-k")
    mask = _valid_mask(labels.shape, token_mask, current.device)
    chosen = labels[mask]
    if not chosen.numel() or ((chosen < 0) | (chosen >= current.shape[-1])).any():
        raise ValueError("Expected at least one scored label in the vocabulary")

    indices = labels.masked_fill(~mask, 0).unsqueeze(-1)
    selected = compare_selected_log_probs(
        current.gather(-1, indices).squeeze(-1),
        behavior.gather(-1, indices).squeeze(-1),
        token_mask=mask,
        advantages=advantages,
    )
    raw_current, raw_behavior = current[mask].float(), behavior[mask].float()
    if not torch.isfinite(raw_current).all() or not torch.isfinite(raw_behavior).all():
        raise ValueError("Full-vocabulary comparison requires finite scores")
    # BF16 log-softmax can round away normalization. Normalize only for distribution KL.
    log_p, log_q = raw_current.log_softmax(-1), raw_behavior.log_softmax(-1)
    diff = log_p - log_q
    forward_kl = (log_p.exp() * diff).sum(-1).clamp_min(0)
    reverse_kl = (-log_q.exp() * diff).sum(-1).clamp_min(0)
    top_p = log_p.topk(top_k).indices
    top_q = log_q.topk(top_k).indices
    overlap = (top_p.unsqueeze(-1) == top_q.unsqueeze(-2)).any(-1).float()
    return DistributionMetrics(
        selected=selected,
        mean_forward_kl=forward_kl.mean().item(),
        mean_reverse_kl=reverse_kl.mean().item(),
        top1_agreement=(raw_current.argmax(-1) == raw_behavior.argmax(-1)).float().mean().item(),
        top_k=top_k,
        top_k_overlap=overlap.mean().item(),
    )


def cross_runtime_failures(metrics: DistributionMetrics) -> tuple[str, ...]:
    """The published BF16 gates, with no diagnostic mode exemptions."""
    upper_bounds = (
        ("mean", metrics.selected.mean, 0.02),
        ("p99", metrics.selected.p99, 0.10),
        ("max", metrics.selected.max, 0.25),
        ("mean_forward_kl", metrics.mean_forward_kl, 0.005),
    )
    failures = [
        f"{name}={value:.6g} > {limit:g}"
        for name, value, limit in upper_bounds
        if not math.isfinite(value) or value > limit
    ]
    if not math.isfinite(metrics.top1_agreement) or metrics.top1_agreement < 0.98:
        failures.append(f"top1_agreement={metrics.top1_agreement:.6g} < 0.98")
    return tuple(failures)


def flatten_distribution_metrics(metrics: DistributionMetrics) -> dict[str, object]:
    """Preserve the flat metric keys consumed by the existing native integration smoke."""
    fields = asdict(metrics)
    selected = fields.pop("selected")
    return selected | fields
