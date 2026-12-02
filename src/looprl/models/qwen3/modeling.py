# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0
# Qwen3 forward and initialization adapted for shared recurrent execution.

import torch
from torch import nn
from transformers import Qwen3Config
from transformers.generation.configuration_utils import GenerationMode
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3ForCausalLM,
    Qwen3Model,
    Qwen3PreTrainedModel,
)
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from looprl.core import LoopConfig

from .cache import LoopCache
from .configuration import Qwen3LoopConfig


class Qwen3LoopModel(Qwen3Model):
    config_class = Qwen3LoopConfig

    def __init__(self, config):
        super().__init__(config)
        self._loop_cache_owner = object()

    def new_loop_cache(self) -> LoopCache:
        return LoopCache(self._loop_cache_owner, self.config.architecture_fingerprint)

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        schedule = self.config.loop_config
        if schedule is None or (schedule.num_loops == 1 and not schedule.should_damp):
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if self.config._attn_implementation not in ("eager", "sdpa"):
            raise NotImplementedError("Recurrent Qwen3 requires eager or SDPA attention")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if not use_cache and past_key_values is not None:
            raise ValueError("A recurrent cache requires use_cache=True")
        if use_cache:
            if self.training:
                raise ValueError("Recurrent caching is only supported in eval mode")
            if past_key_values is None:
                past_key_values = self.new_loop_cache()
            if not isinstance(past_key_values, LoopCache):
                raise TypeError("Recurrent Qwen3 requires its own LoopCache")
            if (
                past_key_values.owner is not self._loop_cache_owner
                or past_key_values.fingerprint != self.config.architecture_fingerprint
            ):
                raise ValueError("Cache belongs to a different model or loop configuration")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            seen = past_key_values.get_seq_length() if use_cache else 0
            position_ids = (
                torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + seen
            ).unsqueeze(0)
        if isinstance(attention_mask, dict):
            causal_mask = attention_mask["full_attention"]
        else:
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        prelude, block, coda = schedule.stages(self.config.num_hidden_layers)
        logical_id = 0

        def run_layers(state, indices):
            nonlocal logical_id
            for physical_id in indices:
                slot = past_key_values.for_layer(physical_id, logical_id) if use_cache else None
                state = self.layers[physical_id](
                    state,
                    attention_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=slot,
                    use_cache=use_cache,
                    **kwargs,
                )
                logical_id += 1
            return state

        hidden_states = run_layers(inputs_embeds, prelude)
        for _ in range(schedule.num_loops):
            next_state = run_layers(hidden_states, block)
            if schedule.should_damp:
                hidden_states = hidden_states + schedule.alpha * (next_state - hidden_states)
            else:
                hidden_states = next_state
        hidden_states = run_layers(hidden_states, coda)
        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states), past_key_values=past_key_values
        )


class Qwen3LoopForCausalLM(Qwen3ForCausalLM):
    config_class = Qwen3LoopConfig

    def __init__(self, config):
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = Qwen3LoopModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def from_dense_pretrained(cls, model_id, loop: LoopConfig, **kwargs):
        """Load a dense Qwen3 checkpoint into the unchanged physical parameter namespace."""
        config_kwargs = {
            key: kwargs[key]
            for key in ("revision", "local_files_only", "token", "cache_dir", "subfolder")
            if key in kwargs
        }
        dense_config = Qwen3Config.from_pretrained(model_id, **config_kwargs)
        config = Qwen3LoopConfig.from_dense(dense_config, loop)
        return cls.from_pretrained(model_id, config=config, **kwargs)

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, *a, **kw
    ):
        schedule = self.config.loop_config
        if schedule is None or (schedule.num_loops == 1 and not schedule.should_damp):
            return super()._prepare_cache_for_generation(
                generation_config, model_kwargs, generation_mode, *a, **kw
            )
        if generation_mode not in (GenerationMode.GREEDY_SEARCH, GenerationMode.SAMPLE):
            raise NotImplementedError("Recurrent HF generation supports greedy search and sampling")
        if generation_config.cache_implementation not in (None, "dynamic"):
            raise NotImplementedError(
                "Recurrent HF generation supports only the logical dynamic cache"
            )
        if generation_config.use_cache and model_kwargs.get("past_key_values") is None:
            model_kwargs["past_key_values"] = self.model.new_loop_cache()
