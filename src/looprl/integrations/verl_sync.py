"""Synchronous veRL training with a pre-update behavior-policy gate."""

import json
import math
from pathlib import Path

import torch
import transfer_queue as tq
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync


class LoopPPOTrainerSync(PPOTrainerSync):
    """Run upstream GRPO and audit the rollout snapshot before each learner update."""

    def _record(self, event, **details):
        path = Path(self.config.trainer.default_local_dir) / "looprl_audit.jsonl"
        with path.open("a", encoding="utf-8") as output:
            output.write(json.dumps({"event": event, "step": self.global_steps, **details}) + "\n")

    def on_init_end(self):
        super().on_init_end()
        self._record("weights_synced", initial=True)

    def on_step_end(self):
        super().on_step_end()
        self._record("weights_synced", initial=False)

    def _compute_old_log_prob(self, batch, metrics):
        batch = super()._compute_old_log_prob(batch, metrics)
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["old_log_probs", "rollout_log_probs", "response_mask"],
        ).to_padded_tensor()
        mask = data["response_mask"].bool()
        if not mask.any():
            raise RuntimeError("A GRPO update requires scored response tokens")
        delta = data["old_log_probs"][mask].float() - data["rollout_log_probs"][mask].float()
        if not torch.isfinite(delta).all():
            raise RuntimeError("Non-finite learner or rollout log probabilities")
        absolute = delta.abs()
        summary = {
            "mean": absolute.mean().item(),
            "p99": absolute.quantile(0.99).item(),
            "max": absolute.max().item(),
            "ratio_mean": delta.exp().mean().item(),
            "scored_tokens": delta.numel(),
        }
        versions = {
            (int(tag["min_global_steps"]), int(tag["max_global_steps"]))
            for tag in batch.tags
            if not tag.get("is_padding", False)
        }
        expected = self.global_steps - 1
        if versions != {(expected, expected)}:
            raise RuntimeError(f"Expected rollout weight version {expected}; observed {versions}")
        self._record("before_update", weight_version=expected, **summary)
        if summary["mean"] > 0.02 or summary["p99"] > 0.10 or summary["max"] > 0.25:
            raise RuntimeError(f"LoopRL rollout/learner log-probability parity failed: {summary}")
        return batch

    def _update_actor(self, batch, metrics):
        batch = super()._update_actor(batch, metrics)
        grad_norm = float(metrics["actor/grad_norm"])
        if not math.isfinite(grad_norm) or grad_norm <= 0:
            raise RuntimeError(f"LoopRL smoke requires a real finite update, grad_norm={grad_norm}")
        self._record("actor_updated", grad_norm=grad_norm)
        return batch
