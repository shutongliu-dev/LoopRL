# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0
# Adapts Transformers Qwen3.5 text forward to shared layer execution.

from copy import deepcopy
from os import PathLike
from typing import Any

import torch
from torch import Tensor, nn
from transformers import AutoConfig
from transformers.cache_utils import Cache
from transformers.generation.configuration_utils import GenerationConfig, GenerationMode
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ModelOutputWithPast,
    Qwen3_5PreTrainedModel,
    Qwen3_5TextModel,
)
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from looprl.core import LoopConfig

from .cache import Qwen35LoopCache
from .configuration import Qwen35LoopConfig

_MULTIMODAL_INPUTS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "mm_token_type_ids",
    "rope_deltas",
)


class Qwen35LoopModel(Qwen3_5TextModel):
    config_class = Qwen35LoopConfig

    def __init__(self, config: Qwen35LoopConfig):
        super().__init__(config)
        self._loop_cache_owner = object()

    def new_loop_cache(self) -> Qwen35LoopCache:
        return Qwen35LoopCache(self._loop_cache_owner, self.config)

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> Qwen3_5ModelOutputWithPast:
        if any(kwargs.get(key) is not None for key in _MULTIMODAL_INPUTS):
            raise NotImplementedError("Qwen3.5 Loop supports text-only inputs")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if self.config._attn_implementation not in ("eager", "sdpa"):
            raise NotImplementedError("Qwen3.5 Loop requires eager or SDPA attention")
        batch_size, seq_len = (input_ids if input_ids is not None else inputs_embeds).shape[:2]
        if seq_len == 0:
            raise ValueError("Qwen3.5 Loop requires at least one text token")
        if position_ids is not None and (
            position_ids.ndim != 2
            or position_ids.shape[0] not in (1, batch_size)
            or position_ids.shape[1] != seq_len
        ):
            raise ValueError("Qwen3.5 Loop requires 2-D text position IDs of shape [batch, tokens]")

        cache = self._resolve_cache(past_key_values, bool(use_cache))
        seen = cache.get_seq_length() if cache is not None else 0
        if seen and seq_len != 1:
            raise NotImplementedError("Cached continuation of Qwen3.5 Loop requires one token")
        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor) or attention_mask.shape != (
                batch_size,
                seen + seq_len,
            ):
                raise ValueError("Qwen3.5 Loop requires a 2-D text padding mask")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("Qwen3.5 Loop attention masks must contain only zero or one")
            if cache is not None and (
                not torch.all(attention_mask[:, -1] == 1)
                or torch.any(attention_mask[:, 1:] < attention_mask[:, :-1])
            ):
                raise ValueError("Cached Qwen3.5 Loop supports left padding only")

        schedule = self.config.loop_config
        if schedule is None or schedule.num_loops == 1:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = (torch.arange(seq_len, device=inputs_embeds.device) + seen).expand(
                batch_size, -1
            )
        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=cache,
            position_ids=position_ids,
        )
        linear_mask = self._update_linear_attn_mask(attention_mask, cache)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        prelude, block, coda = schedule.stages(self.config.num_hidden_layers)
        logical_id = 0

        def run_layers(state: Tensor, physical_ids: range) -> Tensor:
            nonlocal logical_id
            for physical_id in physical_ids:
                layer = self.layers[physical_id]
                mask = linear_mask if layer.layer_type == "linear_attention" else causal_mask
                if layer.layer_type == "linear_attention" and mask is not None and batch_size == 1:
                    # The upstream GDN padding helper skips single-row masks.
                    state = state.masked_fill(~mask.bool().unsqueeze(-1), 0)
                slot = cache.for_layer(physical_id, logical_id) if cache is not None else None
                state = layer(
                    state,
                    attention_mask=mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=slot,
                    use_cache=use_cache,
                    **kwargs,
                )
                logical_id += 1
            return state

        state = run_layers(inputs_embeds, prelude)
        for _ in range(schedule.num_loops):
            next_state = run_layers(state, block)
            state = (
                state + schedule.alpha * (next_state - state)
                if schedule.should_damp
                else next_state
            )
        state = run_layers(state, coda)
        return Qwen3_5ModelOutputWithPast(last_hidden_state=self.norm(state), past_key_values=cache)

    def _resolve_cache(self, cache: Cache | None, use_cache: bool) -> Qwen35LoopCache | None:
        if not use_cache:
            if cache is not None:
                raise ValueError("Qwen3.5 Loop cache requires use_cache=True")
            return None
        if self.training:
            raise ValueError("Qwen3.5 Loop cache is supported in eval mode only")
        if cache is None:
            return self.new_loop_cache()
        if not isinstance(cache, Qwen35LoopCache):
            raise TypeError("Qwen3.5 Loop requires its own logical hybrid cache")
        if (
            cache.owner is not self._loop_cache_owner
            or cache.fingerprint != self.config.architecture_fingerprint
        ):
            raise ValueError("Cache belongs to a different model or loop configuration")
        return cache


class Qwen35LoopForCausalLM(Qwen3_5ForCausalLM):
    config_class = Qwen35LoopConfig

    def __init__(self, config: Qwen35LoopConfig):
        Qwen3_5PreTrainedModel.__init__(self, config)
        self.model = Qwen35LoopModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def from_dense_pretrained(
        cls, model_id: str | PathLike[str], loop: LoopConfig, **kwargs: Any
    ) -> "Qwen35LoopForCausalLM":
        """Load only text weights, including from the upstream multimodal wrapper."""
        config_kwargs = {
            key: kwargs[key]
            for key in ("revision", "local_files_only", "token", "cache_dir", "subfolder")
            if key in kwargs
        }
        source = AutoConfig.from_pretrained(model_id, **config_kwargs)
        if getattr(source, "quantization_config", None) or any(
            kwargs.get(key) for key in ("quantization_config", "load_in_4bit", "load_in_8bit")
        ):
            raise NotImplementedError("Quantized Qwen3.5 Loop checkpoints are unsupported")
        reserved = {"config", "key_mapping", "output_loading_info"} & kwargs.keys()
        if reserved:
            raise ValueError(f"Qwen3.5 Loop conversion manages {', '.join(sorted(reserved))}")
        text_config = source.get_text_config()
        if source.model_type == "qwen3_5":
            kwargs["key_mapping"] = {r"^model\.language_model\.": "model."}
            text_config = deepcopy(text_config)
            text_config.tie_word_embeddings = source.tie_word_embeddings
        config = Qwen35LoopConfig.from_dense(text_config, loop)
        model, loading = cls.from_pretrained(
            model_id, config=config, output_loading_info=True, **kwargs
        )
        issues = {key: items for key, items in loading.items() if items}
        if issues:
            raise ValueError(f"Invalid Qwen3.5 text weights: {issues}")
        return model

    def save_pretrained(
        self, *args: Any, save_original_format: bool = False, **kwargs: Any
    ) -> None:
        if save_original_format:
            raise ValueError("Qwen3.5 Loop uses the canonical text checkpoint namespace")
        # Transformers can otherwise reverse the weight renamings used by this loader.
        super().save_pretrained(*args, save_original_format=False, **kwargs)

    def _prepare_cache_for_generation(
        self,
        generation_config: GenerationConfig,
        model_kwargs: dict[str, Any],
        generation_mode: GenerationMode,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if generation_mode not in (GenerationMode.GREEDY_SEARCH, GenerationMode.SAMPLE):
            raise NotImplementedError("Qwen3.5 Loop generation supports greedy search and sampling")
        if generation_config.cache_implementation not in (None, "dynamic"):
            raise NotImplementedError("Qwen3.5 Loop generation supports only its dynamic cache")
        if generation_config.use_cache and model_kwargs.get("past_key_values") is None:
            model_kwargs["past_key_values"] = self.model.new_loop_cache()
