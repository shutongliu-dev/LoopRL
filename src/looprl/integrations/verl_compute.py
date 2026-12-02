"""Opt-in effective-FLOP accounting for the synchronous veRL V1 FSDP2 trainer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from looprl.profiling import (
    LearnerWork,
    ModelProfile,
    RuntimeObservation,
    TheoreticalPeak,
    TrainingBudget,
    TrainingEstimate,
    Trajectory,
    estimate_training_step,
    report_performance,
)

_LEDGER_NAME = "looprl_compute_budget.json"
_SCHEMA = 1
_GIB = 1024**3


def _trajectories_from_tags(tags: Iterable[Mapping[str, Any]]) -> tuple[Trajectory, ...]:
    rows = tuple(
        Trajectory(tag["prompt_len"], tag["response_len"])
        for tag in tags
        if not tag.get("is_padding", False)
    )
    if not rows or any(not row.response_tokens for row in rows):
        raise ValueError("Compute budgeting requires a nonempty response for each real trajectory")
    return rows


class ComputeBudgetMixin:
    """Prepend to the stock V1 PPOTrainerSync MRO before calling trainer.init()."""

    config: Any
    use_critic: bool
    use_reference_policy: bool
    total_training_steps: int
    global_steps: int
    trainer_mode: str
    parameter_sync_step: int
    _budget: TrainingBudget | None = None
    _budget_saved_step: int = 0
    _compute_model: ModelProfile
    _compute_work: LearnerWork
    _compute_peak: TheoreticalPeak | None
    _compute_signature: str
    _step_estimate: TrainingEstimate

    def init(self) -> None:
        limit = self.config.trainer.get("max_training_flops")
        if limit is not None:
            self._configure_budget(TrainingBudget.from_config(limit))
        super().init()  # type: ignore[misc]

    def _configure_budget(self, budget: TrainingBudget) -> None:
        actor_rollout_ref = self.config.actor_rollout_ref
        actor = actor_rollout_ref.actor
        model = actor_rollout_ref.model
        rollout = actor_rollout_ref.rollout
        engine_options = (rollout.get("engine_kwargs") or {}).get("vllm") or {}
        trainer = self.config.trainer
        algorithm = self.config.algorithm
        if (
            self.trainer_mode != "sync"
            or self.parameter_sync_step != 1
            or actor.strategy != "fsdp2"
            or rollout.name != "vllm"
            or self.use_critic
            or trainer.get("critic_warmup", 0) != 0
        ):
            raise ValueError(
                "Compute budgeting requires one-update V1 sync, vLLM, FSDP2 and no critic"
            )
        if (
            rollout.multi_turn.get("enable", False)
            or rollout.agent.get("default_agent_loop") != "single_turn_agent"
            or rollout.agent.get("agent_loop_config_path")
            or rollout.agent.get("agent_loop_manager_class")
            or (algorithm.get("filter_groups") or {}).get("enable", False)
            or trainer.v1.sampler.get("sync_refill_failed_groups", False)
            or self.config.skip.rollout_tq.get("enable", False)
            or (model.get("mtp") or {}).get("enable", False)
            or engine_options.get("speculative_config")
            or rollout.get("over_sample_rate", 0)
        ):
            raise ValueError(
                "Compute budgeting requires complete single-turn rollouts without "
                "filtering, speculation, refill or replay"
            )
        if (
            model.get("lora_rank", 0)
            or model.get("lora_adapter_path")
            or (model.get("lora") or {}).get("rank", 0)
            or model.get("use_fused_kernels")
            or model.get("use_liger")
            or (self.config.get("distillation") or {}).get("enable", False)
        ):
            raise ValueError(
                "Compute budgeting requires full-parameter HF logit updates without teachers"
            )
        if (
            trainer.get("save_freq", 0) <= 0
            or actor.get("checkpoint", {}).get("async_save", False)
            or trainer.get("default_hdfs_dir") is not None
        ):
            raise ValueError("Compute budgeting requires synchronous local checkpoint saves")

        profile = self._load_compute_profile()
        if profile.model_type not in ("qwen3", "qwen3_loop"):
            raise ValueError("This veRL/vLLM adapter currently profiles only the Qwen3 runtime")
        correction = algorithm.get("rollout_correction") or {}
        work = LearnerWork(
            actor_epochs=actor.ppo_epochs,
            gradient_checkpointing=model.enable_gradient_checkpointing,
            old_policy_forwards=int(not correction.get("bypass_mode", False)),
            reference_forwards=int(self.use_reference_policy),
        )
        if work.actor_epochs < 1:
            raise ValueError("Compute budgeting requires at least one actor epoch per step")
        rate = trainer.get("looprl_peak_flops_per_second")
        label = trainer.get("looprl_peak_label")
        if (rate is None) != (label is None):
            raise ValueError("Provide both looprl_peak_flops_per_second and looprl_peak_label")
        self._compute_peak = None if rate is None else TheoreticalPeak(float(rate), str(label))
        self._compute_model = profile
        self._compute_work = work
        self._compute_signature = hashlib.sha256(
            json.dumps(
                {"schema": _SCHEMA, "profile": asdict(profile), "work": asdict(work)},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        self._budget = budget

    def _load_compute_profile(self) -> ModelProfile:
        from omegaconf import OmegaConf
        from verl.utils.config import omega_conf_to_dataclass

        # Use the same model-config resolver as veRL but avoid tokenizer loading.
        settings = OmegaConf.to_container(self.config.actor_rollout_ref.model, resolve=True)
        if not isinstance(settings, dict):
            raise TypeError("Expected a mapping for the veRL model configuration")
        settings.update(load_tokenizer=False, custom_chat_template=None)
        resolved = omega_conf_to_dataclass(OmegaConf.create(settings))
        return ModelProfile.from_config(resolved.hf_config)

    def step(self, metrics: dict[str, Any], timing_raw: dict[str, float]) -> Any:
        batch = super().step(metrics, timing_raw)  # type: ignore[misc]
        if self._budget is None:
            return batch
        rows = _trajectories_from_tags(batch.tags)
        expected_rows = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
        if len(rows) != expected_rows:
            raise RuntimeError(f"Expected {expected_rows} complete trajectories, got {len(rows)}")
        profile = self._compute_model
        estimate = estimate_training_step(
            profile, rows, work=self._compute_work, reference_model=profile
        )
        self._step_estimate = estimate
        self._budget = self._budget.advance(step=self.global_steps, step_flops=estimate.total_flops)
        budget = self._budget
        metrics.update(
            {
                "compute/physical_parameters": profile.physical_parameter_count,
                "compute/logical_layers": len(profile.logical_layers),
                "compute/rollout_prefill_flops": estimate.rollout.prefill_flops,
                "compute/rollout_decode_flops": estimate.rollout.decode_flops,
                "compute/actor_forward_flops": estimate.actor_forward_flops,
                "compute/actor_backward_flops": estimate.actor_backward_flops,
                "compute/actor_recompute_flops": estimate.actor_recompute_flops,
                "compute/old_policy_flops": estimate.old_policy_flops,
                "compute/reference_flops": estimate.reference_flops,
                "compute/useful_flops": estimate.useful_flops,
                "compute/step_flops": estimate.total_flops,
                "compute/cumulative_flops": budget.cumulative_flops,
                "compute/max_training_flops": budget.max_training_flops,
                "compute/budget_exhausted": int(budget.exhausted),
                "compute/budget_overshoot_flops": budget.overshoot_flops,
            }
        )
        if budget.exhausted:
            self.total_training_steps = self.global_steps
        return batch

    def _compute_metrics(
        self,
        batch: Any,
        metrics: dict[str, Any],
        timing_raw: dict[str, float],
        global_steps: int,
        epoch: int,
    ) -> None:
        super()._compute_metrics(  # type: ignore[misc]
            batch, metrics, timing_raw, global_steps, epoch
        )
        if self._budget is None:
            return
        estimate = self._step_estimate
        flags = self.config.trainer
        observation = RuntimeObservation(
            wall_seconds=timing_raw["step"],
            rollout_seconds=timing_raw.get("gen"),
            gpu_count=flags.nnodes * flags.n_gpus_per_node,
            peak_allocated_bytes=_actor_memory_bytes(metrics, "allocated"),
            peak_reserved_bytes=_actor_memory_bytes(metrics, "reserved"),
        )
        report = report_performance(
            observation,
            rollout_tokens=estimate.rollout.response_tokens,
            end_to_end_tokens=estimate.rollout.prompt_tokens + estimate.rollout.response_tokens,
            useful_model_flops=estimate.useful_flops,
            modeled_flops_with_recompute=estimate.total_flops,
            peak=self._compute_peak,
        )
        metrics["compute/step_wall_seconds"] = observation.wall_seconds
        metrics["compute/step_gpu_hours"] = report.gpu_hours
        metrics["compute/end_to_end_tokens_per_second"] = report.end_to_end_tokens_per_second
        if report.rollout_tokens_per_second is not None:
            metrics["compute/rollout_tokens_per_second"] = report.rollout_tokens_per_second
        if observation.peak_allocated_bytes is not None:
            metrics["compute/actor_peak_allocated_bytes"] = observation.peak_allocated_bytes
        if observation.peak_reserved_bytes is not None:
            metrics["compute/actor_peak_reserved_bytes"] = observation.peak_reserved_bytes
        if report.estimated_mfu is not None:
            metrics["compute/estimated_mfu"] = report.estimated_mfu
            metrics["compute/modeled_flop_utilization_with_recompute"] = (
                report.modeled_flop_utilization_with_recompute
            )

    def on_step_end(self) -> None:
        budget = self._budget
        if budget is not None and budget.exhausted and self._budget_saved_step != self.global_steps:
            # Upstream calculates is_last_step before the update. Force a save if it did not.
            self._save_checkpoint()
        super().on_step_end()  # type: ignore[misc]

    def _load_checkpoint(self) -> None:
        super()._load_checkpoint()  # type: ignore[misc]
        if self._budget is None or not self.global_steps:
            return
        path = self._budget_checkpoint_path(resuming=True)
        if not path.is_file():
            raise RuntimeError(f"Cannot resume a FLOP budget without {path.name}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("step") != self.global_steps
            or payload.get("signature") != self._compute_signature
        ):
            raise RuntimeError("Checkpoint FLOP ledger is incompatible with this run's accounting")
        self._budget = TrainingBudget(
            self._budget.max_training_flops, payload["cumulative_flops"], self.global_steps
        )
        self._budget_saved_step = self.global_steps
        if self._budget.exhausted:
            self.total_training_steps = self.global_steps

    def _save_checkpoint(self) -> None:
        super()._save_checkpoint()  # type: ignore[misc]
        budget = self._budget
        if budget is None:
            return
        if budget.last_step != self.global_steps:
            raise RuntimeError("Checkpoint step has no matching FLOP ledger entry")
        path = self._budget_checkpoint_path()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "step": self.global_steps,
                    "signature": self._compute_signature,
                    "max_training_flops": budget.max_training_flops,
                    "cumulative_flops": budget.cumulative_flops,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
        self._budget_saved_step = self.global_steps

    def _budget_checkpoint_path(self, *, resuming: bool = False) -> Path:
        trainer = self.config.trainer
        if resuming and trainer.resume_mode == "resume_path":
            return Path(trainer.resume_from_path) / _LEDGER_NAME
        return Path(trainer.default_local_dir) / f"global_step_{self.global_steps}" / _LEDGER_NAME


def _actor_memory_bytes(metrics: Mapping[str, Any], kind: str) -> int | None:
    value = metrics.get(f"actor/perf/max_memory_{kind}_gb")
    return None if value is None else round(float(value) * _GIB)
