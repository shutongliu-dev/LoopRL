from dataclasses import asdict

from huggingface_hub.dataclasses import strict
from transformers import Qwen3Config

from looprl.core import LoopConfig, architecture_fingerprint

_STRUCTURE_FIELDS = (
    "attention_bias",
    "attention_dropout",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "intermediate_size",
    "layer_types",
    "max_position_embeddings",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "rms_norm_eps",
    "rope_parameters",
    "tie_word_embeddings",
    "vocab_size",
)


@strict
class Qwen3LoopConfig(Qwen3Config):
    model_type = "qwen3_loop"
    loop: dict | None = None
    use_cache: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.use_sliding_window or any(kind != "full_attention" for kind in self.layer_types):
            raise ValueError("LoopRL requires full causal attention in every physical layer")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must contain one entry per physical layer")
        if self.loop is not None:
            schedule = self.loop_config
            schedule.stages(self.num_hidden_layers)
            self.loop = asdict(schedule)

    @property
    def loop_config(self) -> LoopConfig | None:
        return None if self.loop is None else LoopConfig(**self.loop)

    @property
    def architecture_fingerprint(self) -> str:
        return qwen3_fingerprint(self, self.loop_config)

    @classmethod
    def from_dense(cls, config: Qwen3Config, loop: LoopConfig) -> "Qwen3LoopConfig":
        if config.model_type != "qwen3":
            raise ValueError("Dense checkpoint config must have model_type='qwen3'")
        fields = config.to_dict()
        fields.update(
            model_type=cls.model_type,
            architectures=["Qwen3LoopForCausalLM"],
            loop=asdict(loop),
            use_cache=False,
        )
        return cls.from_dict(fields)


def qwen3_fingerprint(config: Qwen3Config, loop: LoopConfig | None) -> str:
    fields = config.to_dict()
    return architecture_fingerprint({key: fields[key] for key in _STRUCTURE_FIELDS}, loop)
