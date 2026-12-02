"""Shape-based arithmetic for the text-only Qwen3 and Qwen3.5 decoder families."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping, Protocol, cast

from looprl.core import LoopConfig


class ConfigSource(Protocol):
    def to_dict(self) -> Mapping[str, object]: ...


class _Parameter(Protocol):
    def numel(self) -> int: ...


class _TextModel(Protocol):
    config: ConfigSource

    def parameters(self) -> Iterable[_Parameter]: ...


class LayerKind(str, Enum):
    FULL_ATTENTION = "full_attention"
    LINEAR_ATTENTION = "linear_attention"


def integer(value: object, field: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class GroupedAttention:
    query_heads: int
    key_value_heads: int
    head_dim: int
    query_output_gate: bool = False
    bias: bool = False

    def __post_init__(self) -> None:
        integer(self.query_heads, "query_heads")
        integer(self.key_value_heads, "key_value_heads")
        integer(self.head_dim, "head_dim")
        if self.query_heads % self.key_value_heads:
            raise ValueError("query_heads must be divisible by key_value_heads")

    @property
    def query_width(self) -> int:
        return self.query_heads * self.head_dim

    @property
    def key_value_width(self) -> int:
        return self.key_value_heads * self.head_dim

    @property
    def input_projection_width(self) -> int:
        query_width = self.query_width * (1 + int(self.query_output_gate))
        return query_width + 2 * self.key_value_width

    def projection_weights(self, hidden_size: int) -> int:
        return hidden_size * (self.input_projection_width + self.query_width)

    def parameter_count(self, hidden_size: int) -> int:
        # Q/K head normalization is shared across heads, independently of GQA.
        biases = self.input_projection_width + hidden_size if self.bias else 0
        return self.projection_weights(hidden_size) + biases + 2 * self.head_dim

    @property
    def flops_per_causal_pair(self) -> int:
        return 4 * self.query_width


@dataclass(frozen=True)
class GatedDeltaNet:
    key_heads: int
    value_heads: int
    key_head_dim: int
    value_head_dim: int
    convolution_width: int

    def __post_init__(self) -> None:
        integer(self.key_heads, "key_heads")
        integer(self.value_heads, "value_heads")
        integer(self.key_head_dim, "key_head_dim")
        integer(self.value_head_dim, "value_head_dim")
        integer(self.convolution_width, "convolution_width")
        if self.value_heads % self.key_heads:
            raise ValueError("value_heads must be divisible by key_heads")

    @property
    def qkv_width(self) -> int:
        return 2 * self.key_heads * self.key_head_dim + self.value_heads * self.value_head_dim

    @property
    def convolution_weights(self) -> int:
        return self.qkv_width * self.convolution_width

    def projection_weights(self, hidden_size: int) -> int:
        # QKV, Z gate, two per-head gates, and output projection.
        value_width = self.value_heads * self.value_head_dim
        return hidden_size * (self.qkv_width + 2 * value_width + 2 * self.value_heads)

    def parameter_count(self, hidden_size: int) -> int:
        norm_and_decay = self.value_head_dim + 2 * self.value_heads
        return self.projection_weights(hidden_size) + self.convolution_weights + norm_and_decay

    @property
    def recurrence_flops_per_token(self) -> int:
        # State decay, two matrix-vector contractions, and the outer-product update.
        return 7 * self.value_heads * self.key_head_dim * self.value_head_dim


@dataclass(frozen=True)
class ModelProfile:
    model_type: str
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    physical_parameter_count: int
    parameter_count_source: str
    physical_layers: tuple[LayerKind, ...]
    logical_layers: tuple[int, ...]
    grouped_attention: GroupedAttention | None
    gated_delta_net: GatedDeltaNet | None
    damping_passes: int

    @property
    def logical_full_attention_layers(self) -> int:
        return sum(self.physical_layers[i] is LayerKind.FULL_ATTENTION for i in self.logical_layers)

    @property
    def logical_linear_attention_layers(self) -> int:
        return len(self.logical_layers) - self.logical_full_attention_layers

    @classmethod
    def from_model(cls, model: _TextModel) -> ModelProfile:
        """Use the parameter iterator of an already loaded, unsharded text model."""
        count = sum(parameter.numel() for parameter in model.parameters())
        return cls.from_config(model.config, physical_parameter_count=count)

    @classmethod
    def from_config(
        cls,
        config: ConfigSource | Mapping[str, object],
        *,
        loop: LoopConfig | None = None,
        physical_parameter_count: int | None = None,
    ) -> ModelProfile:
        values = config if isinstance(config, Mapping) else config.to_dict()
        kind = values.get("model_type")
        qwen3 = kind in ("qwen3", "qwen3_loop")
        qwen35 = kind in ("qwen3_5_text", "qwen3_5_text_loop", "qwen3_5_loop")
        if not (qwen3 or qwen35) or values.get("text_config") is not None:
            raise ValueError(f"No text decoder compute model for {kind!r}; pass its text config")
        if values.get("use_sliding_window", False):
            raise ValueError("Sliding-window attention needs a different causal-pair model")
        hidden = integer(values["hidden_size"], "hidden_size")
        intermediate = integer(values["intermediate_size"], "intermediate_size")
        vocab = integer(values["vocab_size"], "vocab_size")
        num_layers = integer(values["num_hidden_layers"], "num_hidden_layers")
        raw_layers = values.get("layer_types")
        if raw_layers is None and qwen3:
            layers = (LayerKind.FULL_ATTENTION,) * num_layers
        elif isinstance(raw_layers, (tuple, list)) and len(raw_layers) == num_layers:
            layers = tuple(LayerKind(name) for name in raw_layers)
        else:
            raise ValueError("layer_types must identify every physical layer")
        full_layers = layers.count(LayerKind.FULL_ATTENTION)
        linear_layers = len(layers) - full_layers
        if qwen3 and linear_layers:
            raise ValueError("Qwen3 profiling requires full attention on all layers")
        attention = None
        delta_net = None
        attention_parameters = 0
        if full_layers:
            heads = integer(values["num_attention_heads"], "num_attention_heads")
            kv_heads = values.get("num_key_value_heads")
            head_dim = values.get("head_dim")
            attention = GroupedAttention(
                heads,
                integer(heads if kv_heads is None else kv_heads, "num_key_value_heads"),
                integer(hidden // heads if head_dim is None else head_dim, "head_dim"),
                query_output_gate=qwen35,
                bias=bool(values.get("attention_bias", False)),
            )
            attention_parameters = full_layers * attention.parameter_count(hidden)
        if linear_layers:
            delta_net = GatedDeltaNet(
                integer(values["linear_num_key_heads"], "linear_num_key_heads"),
                integer(values["linear_num_value_heads"], "linear_num_value_heads"),
                integer(values["linear_key_head_dim"], "linear_key_head_dim"),
                integer(values["linear_value_head_dim"], "linear_value_head_dim"),
                integer(values["linear_conv_kernel_dim"], "linear_conv_kernel_dim"),
            )
            attention_parameters += linear_layers * delta_net.parameter_count(hidden)
        if loop is None and (raw_loop := values.get("loop")) is not None:
            if not isinstance(raw_loop, Mapping):
                raise ValueError("loop must be a serialized LoopConfig mapping")
            loop = LoopConfig(**cast(dict[str, object], dict(raw_loop)))  # type: ignore[arg-type]
        logical = tuple(range(num_layers)) if loop is None else loop.logical_layers(num_layers)
        tied = values.get("tie_word_embeddings", False)
        physical = hidden * vocab * (1 if tied else 2) + hidden
        physical += num_layers * (2 * hidden + 3 * hidden * intermediate)
        physical += attention_parameters
        source = "config"
        if physical_parameter_count is not None:
            physical = integer(physical_parameter_count, "physical_parameter_count")
            source = "provided"
        return cls(
            str(kind),
            hidden,
            intermediate,
            vocab,
            physical,
            source,
            layers,
            logical,
            attention,
            delta_net,
            loop.num_loops if loop is not None and loop.should_damp else 0,
        )
