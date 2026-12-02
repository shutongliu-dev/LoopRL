# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0
"""Cache-free Qwen3 reference for one learned damping coefficient."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.masking_utils import create_causal_mask

from looprl.core import LoopConfig


class LearnedDamping(nn.Module):
    """One scalar, shared by every block pass, with a bounded sigmoid transform."""

    _edge = 1e-5

    def __init__(self, initial_alpha: float) -> None:
        super().__init__()
        if not self._edge < initial_alpha < 1 - self._edge:
            raise ValueError("initial_alpha must be inside the learnable interval (1e-5, 1-1e-5)")
        scaled = (initial_alpha - self._edge) / (1 - 2 * self._edge)
        self.alpha_logit = nn.Parameter(
            torch.tensor(math.log(scaled / (1 - scaled)), dtype=torch.float32)
        )

    def coefficient(self) -> Tensor:
        return self._edge + (1 - 2 * self._edge) * self.alpha_logit.float().sigmoid()

    def forward(self, before: Tensor, after: Tensor) -> Tensor:
        delta = after - before
        if delta.dtype in (torch.float16, torch.bfloat16):
            # Match the FP32 scalar multiply used by the HF fixed-alpha path.
            update = (self.coefficient() * delta.float()).to(delta.dtype)
        else:
            update = self.coefficient().to(delta) * delta
        return before + update


class LearnableDampedQwen3(nn.Module):
    """Apply a learned block residual step without altering the backbone's config."""

    def __init__(
        self, backbone: Qwen3ForCausalLM, *, start_layer: int, end_layer: int, initial_alpha: float
    ) -> None:
        super().__init__()
        if not isinstance(backbone, Qwen3ForCausalLM):
            raise TypeError("Expected a Qwen3 language model")
        config = backbone.config
        if config.use_sliding_window or any(
            kind != "full_attention" for kind in config.layer_types
        ):
            raise ValueError("The damping experiment supports Qwen3 full attention only")
        LoopConfig(start_layer, end_layer).stages(config.num_hidden_layers)
        self.backbone = backbone
        self.damping = LearnedDamping(initial_alpha).to(
            device=backbone.model.embed_tokens.weight.device
        )
        self.start_layer = start_layer
        self.end_layer = end_layer

    def frozen_schedule(self, depth: int) -> LoopConfig:
        """Export the current coefficient for the standard HF fixed-alpha evaluator."""
        alpha = float(self.damping.coefficient().detach())
        return LoopConfig(self.start_layer, self.end_layer, depth, "damped", alpha, "fixed")

    def forward(
        self,
        input_ids: Tensor,
        *,
        depth: int,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        model = self.backbone.model
        config = model.config
        if config._attn_implementation not in ("eager", "sdpa"):
            raise NotImplementedError("The damping experiment supports eager or SDPA attention")
        if input_ids.ndim != 2 or min(input_ids.shape) == 0:
            raise ValueError("input_ids must have a nonempty [batch, sequence] shape")
        stages = LoopConfig(self.start_layer, self.end_layer, depth).stages(
            config.num_hidden_layers
        )
        state = model.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(state.shape[1], device=state.device).unsqueeze(0)
        mask = create_causal_mask(
            config=config,
            inputs_embeds=state,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=position_ids,
        )
        rope = model.rotary_emb(state, position_ids)

        def layers(hidden: Tensor, indices: range) -> Tensor:
            for index in indices:
                hidden = model.layers[index](
                    hidden,
                    attention_mask=mask,
                    position_embeddings=rope,
                    position_ids=position_ids,
                    past_key_values=None,
                    use_cache=False,
                )
            return hidden

        prelude, block, coda = stages
        state = layers(state, prelude)
        for _ in range(depth):
            state = self.damping(state, layers(state, block))
        return self.backbone.lm_head(model.norm(layers(state, coda)))


def calibrate_tiny_scalar(*, seed: int = 42, updates: int = 50) -> dict[str, Any]:
    """Recover a synthetic target coefficient on a frozen, randomly initialized Qwen3."""
    if type(updates) is not int or updates < 1:
        raise ValueError("updates must be a positive integer")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        cfg = Qwen3Config(
            vocab_size=37,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            pad_token_id=0,
            attn_implementation="eager",
        )
        backbone = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
        learner = LearnableDampedQwen3(backbone, start_layer=1, end_layer=3, initial_alpha=0.5)
        teacher = LearnableDampedQwen3(backbone, start_layer=1, end_layer=3, initial_alpha=0.8)
        tokens = torch.tensor([[5, 6, 7, 3], [8, 9, 10, 11]])
        with torch.no_grad():
            target = teacher(tokens, depth=2)
            scale = target.square().mean().clamp_min(1e-8)
        optimizer = torch.optim.Adam(learner.damping.parameters(), lr=0.08)
        history = []
        for step in range(updates + 1):
            loss = (learner(tokens, depth=2) - target).square().mean() / scale
            history.append(
                {
                    "step": step,
                    "alpha": float(learner.damping.coefficient().detach()),
                    "normalized_logit_mse": float(loss.detach()),
                }
            )
            if step < updates:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return {
            "experiment": "synthetic_scalar_calibration",
            "depth": 2,
            "target_alpha": 0.8,
            "seed": seed,
            "trainable_parameters": 1,
            "history": history,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=50)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = calibrate_tiny_scalar(updates=args.updates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
