"""Observe teacher-forced readouts along one fixed Qwen3 recurrence."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from looprl.core import LoopConfig
from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM


@dataclass(frozen=True)
class LoopReadout:
    """Scores on the same selected target tokens at one loop boundary."""

    completed_passes: int
    target_log_probs: Tensor
    top1_token_ids: Tensor
    log_prob_delta: Tensor | None


@dataclass(frozen=True)
class LoopCreditReport:
    schedule: LoopConfig
    architecture_fingerprint: str
    batch_size: int
    target_positions: Tensor
    target_ids: Tensor
    readouts: tuple[LoopReadout, ...]
    hidden_states: tuple[Tensor, ...] | None = None

    def summary(self) -> dict[str, Any]:
        """Return JSON-ready aggregate and per-sequence teacher-forced readouts."""
        batch = self.target_positions[:, 0]
        counts = batch.bincount(minlength=self.batch_size)
        stages = []
        for result in self.readouts:
            log_probs = result.target_log_probs
            correct = result.top1_token_ids.eq(self.target_ids)
            delta = result.log_prob_delta
            row_means = batch.bincount(weights=log_probs, minlength=self.batch_size) / counts
            row_accuracy = (
                batch.bincount(weights=correct.float(), minlength=self.batch_size) / counts
            )
            row_delta = (
                None
                if delta is None
                else (batch.bincount(weights=delta, minlength=self.batch_size) / counts).tolist()
            )
            stages.append(
                {
                    "completed_passes": result.completed_passes,
                    "mean_target_log_prob": float(log_probs.mean()),
                    "mean_target_log_prob_delta": None if delta is None else float(delta.mean()),
                    "teacher_forced_top1_accuracy": float(correct.float().mean()),
                    "sequence_mean_target_log_prob": row_means.tolist(),
                    "sequence_mean_target_log_prob_delta": row_delta,
                    "sequence_teacher_forced_top1_accuracy": row_accuracy.tolist(),
                }
            )
        return {
            "schedule": self.schedule.to_dict(),
            "architecture_fingerprint": self.architecture_fingerprint,
            "target_tokens": int(self.target_ids.numel()),
            "target_tokens_per_sequence": counts.tolist(),
            "readout": "teacher_forced_same_coda",
            "passes": stages,
        }


def _targets(
    input_ids: Tensor, labels: Tensor | None, attention_mask: Tensor | None, vocab_size: int
) -> tuple[Tensor, Tensor]:
    if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] < 2:
        raise ValueError("Input tokens must be a nonempty [batch, sequence>=2] tensor")
    if input_ids.dtype != torch.long:
        raise ValueError("Input tokens must use int64")
    labels = input_ids if labels is None else labels
    if labels.shape != input_ids.shape or labels.dtype != torch.long:
        raise ValueError("Labels must be int64 and have the same shape as the input tokens")
    if labels.device != input_ids.device:
        raise ValueError("Labels and input tokens must be on the same device")
    selected = labels[:, 1:].ne(-100)
    if attention_mask is not None:
        if attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device:
            raise ValueError("Attention mask must match the shape and device of the input tokens")
        if not ((attention_mask == 0) | (attention_mask == 1)).all():
            raise ValueError("Attention mask must be binary")
        valid = attention_mask.bool()
        selected &= valid[:, :-1] & valid[:, 1:]
    if not selected.any(dim=1).all():
        raise ValueError("Every sequence must contain a selected non-padding next-token target")
    batch, predictor = selected.nonzero(as_tuple=True)
    positions = torch.stack((batch, predictor + 1), dim=1)
    target_ids = labels[batch, predictor + 1]
    if ((target_ids < 0) | (target_ids >= vocab_size)).any():
        raise ValueError("Selected target ID is outside the vocabulary")
    return positions, target_ids


def _input_state(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Tensor:
    state = args[0] if args else kwargs.get("hidden_states")
    if not isinstance(state, Tensor):
        raise TypeError("Expected a Qwen3 residual tensor at the loop boundary")
    return state.detach().clone()


def _trace(
    model: Qwen3LoopForCausalLM,
    schedule: LoopConfig,
    input_ids: Tensor,
    attention_mask: Tensor | None,
    position_ids: Tensor | None,
) -> tuple[list[Tensor], range, tuple[Any, ...], dict[str, Any]]:
    decoder = model.model
    _, block, coda = schedule.stages(len(decoder.layers))
    states: list[Tensor] = []
    final_state = None
    coda_args: tuple[Any, ...] = ()
    coda_kwargs: dict[str, Any] = {}

    def observe_entry(_: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if final_state is not None:
            raise RuntimeError("A loop pass was observed after the coda boundary")
        states.append(_input_state(args, kwargs))

    def observe_coda(_: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        nonlocal final_state, coda_args, coda_kwargs
        if final_state is not None:
            raise RuntimeError("The coda boundary was observed more than once")
        final_state = _input_state(args, kwargs)
        if coda:
            coda_args = args[1:]
            coda_kwargs = {key: value for key, value in kwargs.items() if key != "hidden_states"}

    downstream = decoder.layers[coda.start] if coda else decoder.norm
    with ExitStack() as hooks:
        hooks.enter_context(
            decoder.layers[block.start].register_forward_pre_hook(observe_entry, with_kwargs=True)
        )
        hooks.enter_context(downstream.register_forward_pre_hook(observe_coda, with_kwargs=True))
        decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
    if len(states) != schedule.num_loops or final_state is None:
        raise RuntimeError("Observed boundary count does not match the configured loop schedule")
    states.append(final_state)
    return states, coda, coda_args, coda_kwargs


@torch.inference_mode()
def probe_loop_credit(
    model: Qwen3LoopForCausalLM,
    input_ids: Tensor,
    *,
    labels: Tensor | None = None,
    attention_mask: Tensor | None = None,
    position_ids: Tensor | None = None,
    readout_chunk_size: int = 128,
    return_hidden_states: bool = False,
) -> LoopCreditReport:
    """Decode h0..hK through the same coda after tracing the actual fixed schedule.

    The eval-mode model is used cache-free. Do not call concurrently on the same instance.
    Selected label positions use the usual next-token shift and honor -100 and padding.
    Output tensors are detached on CPU. The model's weights and config are unchanged.
    """
    if not isinstance(model, Qwen3LoopForCausalLM):
        raise TypeError("The loop credit probe requires the HF Qwen3 loop model")
    if model.training:
        raise ValueError("The loop credit probe requires an eval-mode model")
    schedule = model.config.loop_config
    if schedule is None:
        raise ValueError("The loop credit probe requires a configured loop block")
    if model.config._attn_implementation not in ("eager", "sdpa"):
        raise ValueError("The loop credit probe supports HF eager and SDPA attention")
    if type(readout_chunk_size) is not int or readout_chunk_size < 1:
        raise ValueError("Readout chunk size must be a positive integer")

    positions, target_ids = _targets(input_ids, labels, attention_mask, model.vocab_size)
    states, coda, args, kwargs = _trace(model, schedule, input_ids, attention_mask, position_ids)
    batch, target_position = positions.unbind(dim=1)
    readouts = []
    for depth, state in enumerate(states):
        for layer in coda:
            state = model.model.layers[layer](state, *args, **kwargs)
        selected = model.model.norm(state)[batch, target_position - 1]
        log_probs, top1 = [], []
        for states_chunk, targets in zip(
            selected.split(readout_chunk_size), target_ids.split(readout_chunk_size), strict=True
        ):
            logits = model.lm_head(states_chunk).float()
            log_probs.append(F.log_softmax(logits, dim=-1).gather(-1, targets[:, None])[:, 0])
            top1.append(logits.argmax(dim=-1))
        scores = torch.cat(log_probs).cpu()
        delta = scores - readouts[-1].target_log_probs if readouts else None
        readouts.append(LoopReadout(depth, scores, torch.cat(top1).cpu(), delta))
    return LoopCreditReport(
        schedule,
        model.config.architecture_fingerprint,
        input_ids.shape[0],
        positions.cpu(),
        target_ids.cpu(),
        tuple(readouts),
        tuple(state.cpu() for state in states) if return_hidden_states else None,
    )


def _tiny_model(seed: int, depth: int, alpha: float | None) -> Qwen3LoopForCausalLM:
    policy = "inverse_depth" if alpha is None else "fixed"
    schedule = LoopConfig(1, 3, depth, "damped", alpha, policy)
    config = Qwen3LoopConfig(
        vocab_size=37,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        pad_token_id=0,
        eos_token_id=2,
        loop=schedule.to_dict(),
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Qwen3LoopForCausalLM(config).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-json", type=Path)
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.batch_json is None):
        parser.error("Provide both --checkpoint and --batch-json for a local checkpoint")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    if args.checkpoint is None:
        model = _tiny_model(args.seed, 4 if args.depth is None else args.depth, args.alpha)
        batch = {
            "input_ids": [[0, 7, 3, 8, 9], [4, 1, 2, 6, 8]],
            "attention_mask": [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
            "labels": [[-100, -100, -100, 8, 9], [-100, -100, -100, 6, 8]],
        }
        source = {"kind": "synthetic_random_weights", "seed": args.seed}
    else:
        if args.depth is not None or args.alpha is not None:
            parser.error("Checkpoint probes use the checkpoint's existing loop schedule")
        model = Qwen3LoopForCausalLM.from_pretrained(
            args.checkpoint, local_files_only=True, attn_implementation="eager"
        ).eval()
        batch = json.loads(args.batch_json.read_text(encoding="utf-8"))
        source = {"kind": "local_checkpoint", "path": str(args.checkpoint.resolve())}
    tensors = {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}
    report = probe_loop_credit(model, **tensors)
    payload = json.dumps({"source": source, **report.summary()}, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")


if __name__ == "__main__":
    main()
