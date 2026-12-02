import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from looprl.core import LoopConfig
from looprl.diagnostics.__main__ import run_cpu_matrix
from looprl.diagnostics.metrics import (
    compare_log_probs,
    compare_selected_log_probs,
    cross_runtime_failures,
    flatten_distribution_metrics,
    normalize_logits,
)
from looprl.diagnostics.synchronization import summarize_synchronization
from looprl.diagnostics.trace import Qwen3Tracer, StageKey
from looprl.diagnostics.trajectory import TokenTrajectory, compare_trajectories, score_hf_trajectory
from looprl.models.qwen3 import Qwen3LoopForCausalLM


def test_selected_importance_ratio_is_behavior_denominator_and_mask_aware() -> None:
    behavior = torch.full((2, 2), -2.0)
    current = behavior + torch.tensor([[math.log(1.5), math.log(0.5)], [math.log(1.5), torch.nan]])
    metrics = compare_selected_log_probs(
        current,
        behavior,
        token_mask=torch.tensor([[True, True], [True, False]]),
        advantages=torch.tensor([[1.0, -1.0], [-1.0, torch.nan]]),
    )
    assert metrics.total_tokens == 3
    assert metrics.ratio_min == pytest.approx(0.5)
    assert metrics.ratio_max == pytest.approx(1.5)
    assert metrics.outside_clip_fraction == 1
    assert metrics.ppo_clip_fraction == pytest.approx(2 / 3)
    assert metrics.outliers[0].index == (0, 1)
    assert metrics.outliers[0].log_prob_delta < 0


def test_full_distribution_masks_padding_and_enforces_existing_bounds() -> None:
    current = torch.tensor([[[0.7, 0.2, 0.1], [0.0, 0.0, 0.0]]]).log()
    behavior = torch.tensor([[[0.1, 0.3, 0.6], [0.0, 0.0, 0.0]]]).log()
    labels = torch.tensor([[0, -100]])
    mask = torch.tensor([[True, False]])
    exact = compare_log_probs(current, current, labels, token_mask=mask, top_k=2)
    assert exact.mean_forward_kl == 0
    assert exact.top1_agreement == 1
    assert not cross_runtime_failures(exact)
    different = compare_log_probs(current, behavior, labels, token_mask=mask, top_k=2)
    expected = sum(p * math.log(p / q) for p, q in zip((0.7, 0.2, 0.1), (0.1, 0.3, 0.6)))
    assert different.mean_forward_kl == pytest.approx(expected)
    assert different.selected.ratio_mean == pytest.approx(7)
    assert different.top1_agreement == 0
    assert different.top_k_overlap == pytest.approx(0.5)
    assert len(cross_runtime_failures(different)) == 5
    json.dumps(flatten_distribution_metrics(different), allow_nan=False)
    with pytest.raises(ValueError, match="scored label"):
        compare_log_probs(current, behavior, labels, top_k=2)


def test_log_softmax_can_be_isolated_on_same_bfloat16_logits() -> None:
    logits = torch.tensor([[0.12, 0.47, -0.89, 1.23]], dtype=torch.bfloat16)
    precise = normalize_logits(logits)
    rounded = normalize_logits(logits, reduction_dtype=torch.bfloat16)
    assert precise.dtype == torch.float32 and rounded.dtype == torch.bfloat16
    assert not torch.equal(precise, rounded.float())
    torch.testing.assert_close(precise, logits.float().log_softmax(-1), rtol=0, atol=0)


@pytest.mark.parametrize("mode,loops", [("naive", 2), ("naive", 4), ("damped", 2), ("damped", 4)])
def test_hf_prefill_decode_and_damping_boundaries(tiny_config, mode: str, loops: int) -> None:
    schedule = LoopConfig(1, 3, loops, mode)
    config = tiny_config(vars(schedule))
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = Qwen3LoopForCausalLM(config).eval()
    tokens = torch.tensor([[0, 0, 4, 7, 8, 6, 9], [0, 11, 5, 7, 12, 6, 3]])
    trajectory = TokenTrajectory(tokens, tokens.ne(0), prefix_length=4)
    cached = score_hf_trajectory(model, trajectory, cached=True)
    uncached = score_hf_trajectory(model, trajectory, cached=False)
    assert cached.logical_cache_slots == 4 + 2 * (loops - 1)
    assert uncached.logical_cache_slots == 0
    assert len(cached.decode) == len(uncached.decode) == 2
    combined = compare_trajectories(cached, uncached)
    assert combined["prefill"]["total_tokens"] == 5
    assert combined["decode"]["total_tokens"] == 4
    assert combined["decode"]["max"] < 1e-5
    frame = cached.prefill.hidden
    assert frame is not None
    for k in range(loops):
        first = 1 + 2 * k
        end = first + 1
        if mode == "damped":
            before = frame[StageKey(first, 1, "damping_input")]
            candidate = frame[StageKey(end, 2, "layer_output")]
            after = frame[StageKey(end, 2, "damping_output")]
            torch.testing.assert_close(after, before + (candidate - before) / loops, rtol=0, atol=0)
        else:
            assert StageKey(first, 1, "damping_input") not in frame


def test_capture_does_not_alias_and_uninstalls_hooks(tiny_config) -> None:
    config = tiny_config(vars(LoopConfig(1, 3, 2, "damped")))
    model = Qwen3LoopForCausalLM(config).eval()
    inputs = torch.randn(1, 3, config.hidden_size)
    original = inputs.clone()
    with Qwen3Tracer(model, backend="hf") as tracer, torch.inference_mode():
        model(inputs_embeds=inputs, use_cache=False)
        inputs.zero_()
    torch.testing.assert_close(tracer.frames[0][StageKey(0, 0, "layer_input")], original)
    with torch.inference_mode():
        model(inputs_embeds=inputs, use_cache=False)
    assert len(tracer.frames) == 1


class _FusedNorm(nn.Module):
    def forward(
        self, hidden: Tensor, carry: Tensor | None = None
    ) -> Tensor | tuple[Tensor, Tensor]:
        if carry is None:
            return hidden * 0.5
        carry.add_(hidden)
        hidden.zero_()
        return carry * 0.5, carry


class _NativeProjection(nn.Module):
    def forward(self, hidden: Tensor) -> tuple[Tensor, None]:
        return hidden * 2, None


class _FusedDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_layernorm = _FusedNorm()
        self.post_attention_layernorm = _FusedNorm()
        self.self_attn = nn.Module()
        self.self_attn.qkv_proj = nn.Linear(2, 6)
        self.self_attn.o_proj = _NativeProjection()
        self.mlp = nn.Identity()

    def forward(self, hidden: Tensor, residual: Tensor | None) -> tuple[Tensor, Tensor]:
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        hidden, _ = self.self_attn.o_proj(hidden)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden), residual


def test_native_trace_copies_fused_operands_before_inplace_mutation() -> None:
    model = nn.Module()
    model.config = SimpleNamespace(num_hidden_layers=1)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([_FusedDecoder()])
    model.model.norm = _FusedNorm()
    input_states = torch.tensor([[2.0, 4.0]])
    with torch.inference_mode(), Qwen3Tracer(model, backend="vllm") as tracer:
        hidden, residual = model.model.layers[0](input_states, None)
        model.model.norm(hidden, residual)
    [frame] = tracer.frames
    assert not torch.equal(input_states, torch.tensor([[2.0, 4.0]]))
    torch.testing.assert_close(frame[StageKey(0, 0, "layer_input")], torch.tensor([[2.0, 4.0]]))
    torch.testing.assert_close(frame[StageKey(0, 0, "attention")], torch.tensor([[2.0, 4.0]]))
    torch.testing.assert_close(
        frame[StageKey(0, 0, "post_attention_carry")], torch.tensor([[4.0, 8.0]])
    )
    torch.testing.assert_close(
        frame[StageKey(1, None, "final_norm_input")], torch.tensor([[6.0, 12.0]])
    )


def test_padded_batched_decode_aligns_with_unpadded_positions(tiny_config) -> None:
    config = tiny_config(vars(LoopConfig(1, 3, 2, "damped")))
    model = Qwen3LoopForCausalLM(config).eval()
    tokens = torch.tensor([[0, 4, 7, 8, 6], [4, 4, 7, 8, 6]])
    padded = TokenTrajectory(tokens, tokens.ne(0), prefix_length=3)
    solo_tokens = tokens[0:1, 1:]
    solo = TokenTrajectory(solo_tokens, solo_tokens.ne(0), prefix_length=2)
    first = score_hf_trajectory(model, padded, cached=True)
    second = score_hf_trajectory(model, solo, cached=True)
    torch.testing.assert_close(first.prefill.logits[0, 1:], second.prefill.logits[0])
    torch.testing.assert_close(first.decode[0].logits[0], second.decode[0].logits[0])


def test_cpu_matrix_includes_dense_and_shared_loop_variants() -> None:
    profiles = run_cpu_matrix(trace_hidden=False)["scores"]
    assert [(p["mode"], p["loops"]) for p in profiles] == [
        ("dense", 1),
        ("naive", 2),
        ("naive", 4),
        ("damped", 2),
        ("damped", 4),
    ]
    assert [p["logical_kv_slots"] for p in profiles] == [4, 6, 10, 6, 10]
    assert len({p["parameter_count"] for p in profiles}) == 1
    assert all(len(p["comparisons"]) == 10 for p in profiles)


def test_synchronization_publishes_before_scoring_and_rejects_stale_version() -> None:
    events = [{"event": "weights_synced", "step": 0}]
    for step in (1, 2):
        events.extend(
            [
                {
                    "event": "before_update",
                    "step": step,
                    "weight_version": step - 1,
                    "mean": 0.001,
                    "p99": 0.003,
                    "max": 0.004,
                    "ratio_mean": 1.0,
                    "scored_tokens": 120,
                },
                {"event": "actor_updated", "step": step},
                {"event": "weights_synced", "step": step},
            ]
        )
    report = summarize_synchronization(events)
    assert [score.published_version for score in report.scored_versions] == [0, 1]
    assert report.final_published_version == 2
    sparse = [dict(event) for event in events]
    for metric in ("mean", "p99", "max", "ratio_mean"):
        sparse[4].pop(metric)
    assert len(summarize_synchronization(sparse, audit_stride=50).scored_versions) == 1
    with pytest.raises(ValueError, match="score statistics"):
        summarize_synchronization(sparse)
    events[4]["weight_version"] = 0
    with pytest.raises(ValueError, match="Stale"):
        summarize_synchronization(events)
