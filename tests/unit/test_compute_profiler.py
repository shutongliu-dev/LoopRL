import pytest

from looprl.core import LoopConfig
from looprl.profiling import (
    LearnerWork,
    ModelProfile,
    RuntimeObservation,
    TheoreticalPeak,
    TrainingBudget,
    Trajectory,
    estimate_forward,
    estimate_learner_forward,
    estimate_rollout,
    estimate_training_step,
    report_performance,
)


def qwen3_config(**overrides):
    row = {
        "model_type": "qwen3",
        "hidden_size": 32,
        "intermediate_size": 48,
        "vocab_size": 37,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "tie_word_embeddings": True,
    }
    return row | overrides


def test_attention_cost_uses_gqa_projections_and_all_query_heads():
    profile = ModelProfile.from_config(qwen3_config())
    cost = estimate_forward(profile, input_tokens=3, causal_pairs=6, logit_positions=1)
    assert cost.projection_flops == 2 * 3 * 4 * 32 * (2 * 32 + 2 * 16)
    assert cost.full_attention_flops == 6 * 4 * 4 * 32
    assert cost.mlp_flops == 6 * 3 * 4 * 32 * 48
    assert cost.lm_head_flops == 2 * 32 * 37
    assert cost.logical_layer_calls == 12
    mha = ModelProfile.from_config(qwen3_config(num_key_value_heads=4))
    mha_cost = estimate_forward(mha, input_tokens=3, causal_pairs=6, logit_positions=1)
    assert mha_cost.full_attention_flops == cost.full_attention_flops
    assert mha_cost.projection_flops > cost.projection_flops


def test_loop_increases_execution_but_keeps_physical_parameters():
    config = qwen3_config()
    dense = ModelProfile.from_config(config)
    one = ModelProfile.from_config(config, loop=LoopConfig(1, 3, 1, "damped"))
    loop = ModelProfile.from_config(config, loop=LoopConfig(1, 3, 2, "damped"))
    assert one == dense
    assert loop.physical_parameter_count == dense.physical_parameter_count
    assert loop.logical_layers == (0, 1, 2, 1, 2, 3)
    cost = estimate_forward(loop, input_tokens=3, causal_pairs=6, logit_positions=0)
    assert cost.damping_flops == 3 * 3 * 32 * 2
    assert cost.logical_layer_calls == 18


def test_historical_qwen3_parameter_geometry():
    config = qwen3_config(
        hidden_size=2048,
        intermediate_size=6144,
        vocab_size=151936,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        model_type="qwen3_loop",
        loop={"start_layer": 12, "end_layer": 16, "num_loops": 2, "mode": "damped"},
    )
    profile = ModelProfile.from_config(config)
    assert profile.physical_parameter_count == 1_720_574_976
    assert len(profile.logical_layers) == 32
    one = estimate_forward(profile, input_tokens=1, causal_pairs=1, logit_positions=1)
    assert one.full_attention_flops == 262_144
    assert one.lm_head_flops == 622_329_856
    # Historical counter modeled linear work as twice the executed layer parameter count,
    # including RMSNorm. The new counter accounts for the projection MACs directly.
    assert one.projection_flops + one.mlp_flops == 3_221_225_472
    assert (3_221_508_096 - (one.projection_flops + one.mlp_flops)) / 3_221_508_096 < 0.0001


def test_qwen35_respects_logical_layer_types_and_state_dimensions():
    config = qwen3_config(
        model_type="qwen3_5_text",
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=5,
        linear_conv_kernel_dim=3,
    )
    profile = ModelProfile.from_config(config, loop=LoopConfig(1, 3, 2))
    assert profile.logical_full_attention_layers == 2
    assert profile.logical_linear_attention_layers == 4
    cost = estimate_forward(profile, input_tokens=2, causal_pairs=3, logit_positions=1)
    assert cost.projection_flops == 2 * 2 * (2 * 32 * (3 * 32 + 2 * 16) + 4 * 32 * (36 + 40 + 8))
    assert cost.linear_attention_flops == 2 * 4 * (2 * 36 * 3 + 7 * 4 * 4 * 5)
    assert cost.full_attention_flops == 3 * 2 * 4 * 32
    assert cost.damping_flops == 0


def test_profile_rejects_windows_and_multimodal_envelopes():
    with pytest.raises(ValueError, match="Sliding-window"):
        ModelProfile.from_config(qwen3_config(use_sliding_window=True))
    with pytest.raises(ValueError, match="text config"):
        ModelProfile.from_config({"model_type": "qwen3_5", "text_config": qwen3_config()})


def test_rollout_prefill_generates_first_token_and_last_token_is_not_fed_back():
    profile = ModelProfile.from_config(qwen3_config())
    items = [Trajectory(3, 3), Trajectory(2, 1)]
    cached = estimate_rollout(profile, items)
    uncached = estimate_rollout(profile, items, use_cache=False)
    assert (cached.prompt_tokens, cached.response_tokens) == (5, 4)
    assert cached.prefill == uncached.prefill
    assert cached.prefill.causal_pairs == 6 + 3
    assert cached.prefill.logit_positions == 2
    assert cached.decode.logit_positions == uncached.decode.logit_positions == 2
    assert (cached.decode.input_tokens, cached.decode.causal_pairs) == (2, 4 + 5)
    assert (uncached.decode.input_tokens, uncached.decode.causal_pairs) == (4 + 5, 10 + 15)
    assert cached.total_flops < uncached.total_flops
    assert estimate_rollout(profile, [Trajectory(3, 0)]).total_flops == 0


def test_training_breakdown_separates_reference_old_policy_and_checkpoint_recompute():
    cfg = qwen3_config()
    actor = ModelProfile.from_config(cfg, loop=LoopConfig(1, 3, 2, "damped"))
    ref = ModelProfile.from_config(cfg)
    rows = [Trajectory(3, 1), Trajectory(2, 3)]
    work = LearnerWork(
        actor_epochs=2,
        old_policy_forwards=1,
        reference_forwards=1,
        gradient_checkpointing=True,
        reference_logits="response",
    )
    actor_one = estimate_learner_forward(actor, rows)
    ref_one = estimate_learner_forward(ref, rows, logits="response")
    estimate = estimate_training_step(actor, iter(rows), work=work, reference_model=ref)
    assert actor_one.logit_positions == 9
    assert ref_one.logit_positions == 4
    assert estimate.actor_forward_flops == 2 * actor_one.total_flops
    assert estimate.actor_backward_flops == 4 * actor_one.total_flops
    assert estimate.actor_recompute_flops == 2 * actor_one.layer_flops
    assert estimate.old_policy_flops == actor_one.total_flops
    assert estimate.reference_flops == ref_one.total_flops
    assert estimate.total_flops == estimate.useful_flops + estimate.actor_recompute_flops
    with pytest.raises(ValueError, match="reference_model"):
        estimate_training_step(actor, rows, work=work)


def test_budget_crossing_preserves_cumulative_and_overshoot():
    ledger = TrainingBudget.from_config("1.5e3")
    ledger = ledger.advance(step=1, step_flops=900)
    assert not ledger.exhausted
    with pytest.raises(ValueError, match="exactly one"):
        ledger.advance(step=1, step_flops=1)
    ledger = ledger.advance(step=2, step_flops=700)
    assert ledger.exhausted
    assert ledger.overshoot_flops == 100
    with pytest.raises(ValueError, match="active"):
        ledger.advance(step=3, step_flops=100)


@pytest.mark.parametrize("raw", [0, "-5", "inf", "NaN", "3.1", True])
def test_invalid_budget_limits(raw):
    with pytest.raises(ValueError, match="positive finite integer"):
        TrainingBudget.from_config(raw)


def test_runtime_mfu_and_gpu_time_keep_observed_and_modeled_totals_separate():
    observation = RuntimeObservation(
        10,
        2,
        rollout_seconds=5,
        peak_allocated_bytes=100,
        peak_reserved_bytes=120,
        observed_hardware_flops=1800,
    )
    report = report_performance(
        observation,
        rollout_tokens=40,
        end_to_end_tokens=100,
        useful_model_flops=1000,
        modeled_flops_with_recompute=1300,
        peak=TheoreticalPeak(100, "test accelerator BF16 dense"),
    )
    assert report.gpu_hours == pytest.approx(20 / 3600)
    assert report.rollout_tokens_per_second == 8
    assert report.end_to_end_tokens_per_second == 10
    assert report.estimated_mfu == 0.5
    assert report.modeled_flop_utilization_with_recompute == 0.65
    assert report.measured_hw_flop_utilization == 0.9
    assert report.observation.peak_allocated_bytes == 100


def test_shape_parameter_count_matches_actual_tiny_model(tiny_config):
    from looprl.models.qwen3 import Qwen3LoopForCausalLM

    config = tiny_config({"start_layer": 1, "end_layer": 3, "num_loops": 2, "mode": "damped"})
    model = Qwen3LoopForCausalLM(config)
    estimate = ModelProfile.from_config(config)
    measured = ModelProfile.from_model(model)
    assert estimate.physical_parameter_count == measured.physical_parameter_count
    assert measured.parameter_count_source == "provided"
    assert measured.logical_layers == estimate.logical_layers
