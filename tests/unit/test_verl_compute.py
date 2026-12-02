import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from looprl.integrations.verl_compute import ComputeBudgetMixin
from looprl.profiling import ModelProfile


class Config(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


class StubSyncTrainer:
    trainer_mode = "sync"
    parameter_sync_step = 1
    use_critic = False
    use_reference_policy = True

    def __init__(self, root, *, limit=None, resume_step=0):
        self.root = root
        self.resume_step = resume_step
        self.total_training_steps = 9
        self.config = Config(
            trainer=Config(
                max_training_flops=limit,
                save_freq=8,
                default_local_dir=str(root),
                resume_mode="auto",
                nnodes=1,
                n_gpus_per_node=2,
                looprl_peak_flops_per_second=1.0e12,
                looprl_peak_label="synthetic BF16 dense",
                v1=Config(sampler=Config()),
            ),
            data=Config(train_batch_size=1),
            actor_rollout_ref=Config(
                actor=Config(strategy="fsdp2", ppo_epochs=1, checkpoint=Config()),
                model=Config(enable_gradient_checkpointing=True),
                rollout=Config(
                    name="vllm",
                    n=2,
                    agent=Config(default_agent_loop="single_turn_agent"),
                    multi_turn=Config(),
                ),
            ),
            algorithm=Config(rollout_correction=Config(bypass_mode=True)),
            skip=Config(rollout_tq=Config()),
        )
        self.events = []

    def init(self):
        self.events.append("init")
        self._load_checkpoint()

    def _load_checkpoint(self):
        self.global_steps = self.resume_step

    def _save_checkpoint(self):
        self.events.append(f"save {self.global_steps}")
        (self.root / f"global_step_{self.global_steps}").mkdir(exist_ok=True)

    def step(self, metrics, timing):
        self.events.append(f"step {self.global_steps}")
        metrics["actor/perf/max_memory_allocated_gb"] = 2.0
        metrics["actor/perf/max_memory_reserved_gb"] = 4.0
        timing.update(step=10.0, gen=4.0)
        return SimpleNamespace(
            tags=[
                {"prompt_len": 10, "response_len": 4},
                {"prompt_len": 13, "response_len": 7},
                {"prompt_len": 10, "response_len": 4, "is_padding": True},
            ]
        )

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        metrics["upstream"] = True

    def on_step_end(self):
        self.events.append(f"sync {self.global_steps}")


class BudgetedTrainer(ComputeBudgetMixin, StubSyncTrainer):
    def _load_compute_profile(self):
        return ModelProfile.from_config(
            {
                "model_type": "qwen3",
                "hidden_size": 16,
                "intermediate_size": 32,
                "vocab_size": 100,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
            }
        )


def _step(trainer, step):
    trainer.global_steps = step
    metrics, timing = {}, {}
    batch = trainer.step(metrics, timing)
    trainer.on_step_end()
    trainer._compute_metrics(batch, metrics, timing, step, epoch=0)
    return metrics


def test_budget_crossing_forces_one_local_save_before_final_sync(tmp_path):
    trainer = BudgetedTrainer(tmp_path, limit=1)
    trainer.init()
    metrics = _step(trainer, 1)

    assert trainer.total_training_steps == 1
    assert trainer.events == ["init", "step 1", "save 1", "sync 1"]
    state = tmp_path / "global_step_1" / "looprl_compute_budget.json"
    payload = json.loads(state.read_text())
    assert payload["cumulative_flops"] == metrics["compute/cumulative_flops"]
    assert metrics["compute/old_policy_flops"] == 0
    assert metrics["compute/reference_flops"] > 0
    assert metrics["compute/budget_exhausted"] == 1
    assert metrics["compute/rollout_tokens_per_second"] == 11 / 4
    assert metrics["compute/end_to_end_tokens_per_second"] == 34 / 10
    assert metrics["compute/actor_peak_allocated_bytes"] == 2 * 1024**3
    assert metrics["upstream"] is True

    restored = BudgetedTrainer(tmp_path, limit=2 * payload["cumulative_flops"], resume_step=1)
    restored.init()
    second = _step(restored, 2)
    assert second["compute/cumulative_flops"] == 2 * payload["cumulative_flops"]
    assert restored.total_training_steps == 2


def test_disabled_budget_passes_through_and_creates_no_sidecar(tmp_path):
    trainer = BudgetedTrainer(tmp_path)
    trainer.init()
    metrics = _step(trainer, 1)
    assert trainer.total_training_steps == 9
    assert trainer.events == ["init", "step 1", "sync 1"]
    assert not any(key.startswith("compute/") for key in metrics)
    assert not list(tmp_path.iterdir())


def test_budget_rejects_incompatible_resume(tmp_path):
    trainer = BudgetedTrainer(tmp_path, limit=1, resume_step=2)
    with pytest.raises(RuntimeError, match="Cannot resume"):
        trainer.init()

    schema = tmp_path / "global_step_2" / "looprl_compute_budget.json"
    schema.parent.mkdir()
    schema.write_text(json.dumps({"step": 2, "signature": "wrong", "cumulative_flops": 50}))
    with pytest.raises(RuntimeError, match="incompatible"):
        trainer.init()


def test_budget_rejects_filtering_before_upstream_setup(tmp_path):
    trainer = BudgetedTrainer(tmp_path, limit=1)
    trainer.config.algorithm.filter_groups = Config(enable=True)
    with pytest.raises(ValueError, match="complete single-turn"):
        trainer.init()
    assert trainer.events == []


def test_upstream_regular_save_is_not_duplicated_at_crossing(tmp_path):
    trainer = BudgetedTrainer(tmp_path, limit=1)
    trainer.init()
    trainer.global_steps = 1
    trainer.step({}, {})
    trainer._save_checkpoint()
    trainer.on_step_end()
    assert trainer.events.count("save 1") == 1
    assert (Path(tmp_path) / "global_step_1" / "looprl_compute_budget.json").is_file()
