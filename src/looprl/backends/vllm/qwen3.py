# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
"""Native fixed-depth Qwen3 executor adapted from vLLM's Qwen3 implementation."""

from __future__ import annotations

from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.utils import maybe_prefix

from looprl.models.qwen3.configuration import Qwen3LoopConfig


class LoopQwen3ForCausalLM(Qwen3ForCausalLM):
    """Keep one weight set per physical layer and one KV slot per layer use."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        if not isinstance(config, Qwen3LoopConfig):
            raise TypeError("LoopRL's native model requires the registered Qwen3LoopConfig")
        schedule = config.loop_config
        if schedule is not None and schedule.damping_policy == "fixed":
            raise NotImplementedError("Fixed-alpha damping is qualified only for HF evaluation")
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise NotImplementedError("LoopRL's native executor requires TP=1 and PP=1")
        if not vllm_config.model_config.enforce_eager:
            raise NotImplementedError("LoopRL's native executor requires enforce_eager=True")
        if vllm_config.cache_config.enable_prefix_caching:
            raise NotImplementedError("LoopRL requires enable_prefix_caching=False")
        if vllm_config.cache_config.cache_dtype != "auto":
            raise NotImplementedError("LoopRL requires the default, unquantized KV cache dtype")
        if vllm_config.scheduler_config.enable_chunked_prefill:
            raise NotImplementedError("LoopRL requires enable_chunked_prefill=False")
        if any((vllm_config.quant_config, vllm_config.lora_config, vllm_config.speculative_config)):
            raise NotImplementedError("LoopRL's native executor requires plain Qwen3 weights")
        if getattr(config, "dual_chunk_attention_config", None) or not getattr(
            config, "is_causal", True
        ):
            raise NotImplementedError("LoopRL requires standard causal attention")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.architecture_fingerprint = config.architecture_fingerprint
        self.loop_schedule = schedule
        self.extra_attentions = nn.ModuleDict()
        physical_ids = (
            range(config.num_hidden_layers)
            if self.loop_schedule is None
            else self.loop_schedule.logical_layers(config.num_hidden_layers)
        )
        seen = set()
        names = []
        for logical_id, physical_id in enumerate(physical_ids):
            physical = self.model.layers[physical_id].self_attn
            if physical_id in seen:
                name = maybe_prefix(prefix, f"loop_attentions.{logical_id}.attn")
                logical = Attention(
                    physical.num_heads,
                    physical.head_dim,
                    physical.scaling,
                    num_kv_heads=physical.num_kv_heads,
                    cache_config=vllm_config.cache_config,
                    prefix=name,
                )
                self.extra_attentions[str(logical_id)] = logical
            else:
                seen.add(physical_id)
                name = physical.attn.layer_name
            names.append(name)
        self.logical_attention_names = tuple(names)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        schedule = self.loop_schedule
        if schedule is None or schedule.num_loops == 1:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        if intermediate_tensors is not None:
            raise ValueError("The native loop executor requires a single pipeline stage")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        state = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        residual = None
        prelude, block, coda = schedule.stages(self.config.num_hidden_layers)
        logical_id = 0

        def run_layers(hidden, carry, indices):
            nonlocal logical_id
            for physical_id in indices:
                layer = self.model.layers[physical_id]
                key = str(logical_id)
                if key in self.extra_attentions:
                    hidden, carry = self._apply_layer(
                        layer,
                        self.extra_attentions[key],
                        positions,
                        hidden,
                        carry,
                    )
                else:
                    hidden, carry = layer(positions, hidden, carry)
                logical_id += 1
            return hidden, carry

        state, residual = run_layers(state, residual, prelude)
        for _ in range(schedule.num_loops):
            if schedule.should_damp:
                # The native layer returns the MLP delta and the pre-MLP residual separately.
                before = state if residual is None else state + residual
                # The fused add/RMSNorm can update the residual input in place.
                delta, carry = run_layers(before.clone(), None, block)
                state = before + schedule.alpha * ((delta + carry) - before)
                residual = None
            else:
                state, residual = run_layers(state, residual, block)
        state, residual = run_layers(state, residual, coda)
        if residual is None:
            return self.model.norm(state)
        return self.model.norm(state, residual)[0]

    @staticmethod
    def _apply_layer(layer, cache_attention, positions, hidden, residual):
        if residual is None:
            residual = hidden
            hidden = layer.input_layernorm(hidden)
        else:
            hidden, residual = layer.input_layernorm(hidden, residual)
        shared = layer.self_attn
        qkv, _ = shared.qkv_proj(hidden)
        q, k, v = qkv.split((shared.q_size, shared.kv_size, shared.kv_size), dim=-1)
        q = shared.q_norm(q.reshape(-1, shared.num_heads, shared.head_dim)).view_as(q)
        k = shared.k_norm(k.reshape(-1, shared.num_kv_heads, shared.head_dim)).view_as(k)
        q, k = shared.rotary_emb(positions, q, k)
        hidden, _ = shared.o_proj(cache_attention(q, k, v))
        hidden, residual = layer.post_attention_layernorm(hidden, residual)
        return layer.mlp(hidden), residual
