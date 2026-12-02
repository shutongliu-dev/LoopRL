from dataclasses import dataclass

from transformers.cache_utils import DynamicCache


class LoopCache(DynamicCache):
    """Full-attention HF cache with one slot per logical decoder call."""

    def __init__(self, owner: object, fingerprint: str):
        super().__init__()
        self.owner = owner
        self.fingerprint = fingerprint

    def for_layer(self, physical_id: int, logical_id: int) -> "_CacheSlot":
        return _CacheSlot(self, physical_id, logical_id)


@dataclass(frozen=True)
class _CacheSlot:
    """Per-call cache view implementing the Qwen3Attention update contract."""

    cache: LoopCache
    physical_id: int
    logical_id: int

    def update(self, keys, values, layer_idx):
        if layer_idx != self.physical_id:
            raise ValueError("Qwen3Attention supplied an unexpected physical layer ID")
        return self.cache.update(keys, values, self.logical_id)
