from dataclasses import dataclass

from torch import Tensor
from transformers.cache_utils import Cache, DynamicLayer, LinearAttentionLayer

from .configuration import Qwen35LoopConfig


class Qwen35LoopCache(Cache):
    """One attention or Gated DeltaNet state slot per logical layer call."""

    def __init__(self, owner: object, config: Qwen35LoopConfig):
        schedule = config.loop_config
        physical_count = config.num_hidden_layers
        self.logical_to_physical = (
            schedule.logical_layers(physical_count) if schedule else tuple(range(physical_count))
        )
        layers = [
            LinearAttentionLayer()
            if config.layer_types[index] == "linear_attention"
            else DynamicLayer()
            for index in self.logical_to_physical
        ]
        super().__init__(layers=layers)
        self.owner = owner
        self.fingerprint = config.architecture_fingerprint

    def for_layer(self, physical_id: int, logical_id: int) -> "_CacheSlot":
        if self.logical_to_physical[logical_id] != physical_id:
            raise ValueError("Logical cache slot does not correspond to the requested layer")
        return _CacheSlot(self, physical_id, logical_id)


@dataclass(frozen=True)
class _CacheSlot:
    """Map all cache operations of one upstream decoder invocation to its logical state."""

    cache: Qwen35LoopCache
    physical_id: int
    logical_id: int

    def _logical_index(self, layer_idx: int) -> int:
        if layer_idx != self.physical_id:
            raise ValueError("Qwen3.5 mixer supplied an unexpected physical layer ID")
        return self.logical_id

    @property
    def layers(self) -> dict[int, DynamicLayer | LinearAttentionLayer]:
        # Gated DeltaNet reads the convolution and recurrent tensors directly on decode.
        return {self.physical_id: self.cache.layers[self.logical_id]}

    def update(self, keys: Tensor, values: Tensor, layer_idx: int) -> tuple[Tensor, Tensor]:
        return self.cache.update(keys, values, self._logical_index(layer_idx))

    def has_previous_state(self, layer_idx: int) -> bool:
        return self.cache.has_previous_state(self._logical_index(layer_idx))

    def update_conv_state(self, state: Tensor, layer_idx: int) -> Tensor:
        return self.cache.update_conv_state(state, self._logical_index(layer_idx))

    def update_recurrent_state(self, state: Tensor, layer_idx: int) -> Tensor:
        return self.cache.update_recurrent_state(state, self._logical_index(layer_idx))
