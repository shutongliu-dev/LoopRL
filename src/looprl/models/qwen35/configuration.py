from dataclasses import asdict

from huggingface_hub.dataclasses import strict
from transformers import Qwen3_5TextConfig

from looprl.core import LoopConfig, architecture_fingerprint

_STRUCTURE_FIELDS = (
    "attention_bias",
    "attention_dropout",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "intermediate_size",
    "layer_types",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "max_position_embeddings",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "pad_token_id",
    "rms_norm_eps",
    "rope_parameters",
    "tie_word_embeddings",
    "vocab_size",
)


@strict
class Qwen35LoopConfig(Qwen3_5TextConfig):
    model_type = "qwen3_5_loop"
    loop: dict | None = None
    use_cache: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must contain one entry per physical decoder layer")
        if set(self.layer_types) != {"full_attention", "linear_attention"}:
            raise ValueError("Qwen3.5 Loop requires full-attention and Gated DeltaNet layers")
        if getattr(self, "num_kv_shared_layers", 0):
            raise NotImplementedError("Qwen3.5 Loop requires independent per-layer attention KV")
        if getattr(self, "quantization_config", None):
            raise NotImplementedError("Quantized Qwen3.5 Loop checkpoints are unsupported")
        if self.loop is not None:
            schedule = self.loop_config
            schedule.stages(self.num_hidden_layers)
            if schedule.mode == "damped" and schedule.alpha != 1.0 / schedule.num_loops:
                raise NotImplementedError("Qwen3.5 Loop supports inverse-depth damping")
            self.loop = asdict(schedule)

    @property
    def loop_config(self) -> LoopConfig | None:
        return LoopConfig(**self.loop) if self.loop is not None else None

    @property
    def architecture_fingerprint(self) -> str:
        fields = self.to_dict()
        structure = {key: fields[key] for key in _STRUCTURE_FIELDS}
        structure["model_type"] = "qwen3_5_text"
        return architecture_fingerprint(structure, self.loop_config)

    @classmethod
    def from_dense(cls, config: Qwen3_5TextConfig, loop: LoopConfig) -> "Qwen35LoopConfig":
        if config.model_type != "qwen3_5_text":
            raise ValueError("Expected a dense Qwen3.5 text configuration")
        fields = config.to_dict()
        fields.update(
            model_type=cls.model_type,
            architectures=["Qwen35LoopForCausalLM"],
            loop=asdict(loop),
            use_cache=False,
        )
        return cls.from_dict(fields)
