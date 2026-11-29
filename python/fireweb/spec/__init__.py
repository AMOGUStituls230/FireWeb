"""FireWeb Track 1 (arch-spec): Speculative Decoding, Paged/Quantized KV-Cache & Memory-Pool Planner."""

from .kv_cache import PagedQuantizedKVCache, KVQuantPrecision, KVBlock
from .speculative import (
    SpeculativeDecoder,
    SpeculativeConfig,
    DraftMode,
    AdaptiveGammaController,
)
from .memory_planner import (
    MemoryPoolPlanner,
    HardwareSpec,
    ModelSpec27B,
    MemoryPlan,
)

__all__ = [
    "PagedQuantizedKVCache",
    "KVQuantPrecision",
    "KVBlock",
    "SpeculativeDecoder",
    "SpeculativeConfig",
    "DraftMode",
    "AdaptiveGammaController",
    "MemoryPoolPlanner",
    "HardwareSpec",
    "ModelSpec27B",
    "MemoryPlan",
]
