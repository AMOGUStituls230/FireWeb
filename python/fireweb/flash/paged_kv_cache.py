"""
FireWeb Track 3: Paged & Quantized KV-Cache Memory Pool.

Supports:
- INT4 (packed uint8, 4.25 bits/elem @ head_dim=128 -> 3.76x VRAM reduction vs FP16)
- INT8 (uint8, 8.25 bits/elem @ head_dim=128 -> 1.94x VRAM reduction vs FP16)
- FP16 (baseline, 16 bits/elem)

Uses vLLM-style fixed-size physical pages (blocks) allocated on demand from a
pre-allocated VRAM pool to eliminate fragmentation and torch.cat copies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch


@dataclass
class KVCacheConfig:
    num_layers: int
    num_kv_heads: int
    head_dim: int = 128
    block_size: int = 16
    max_num_blocks: int = 2048
    max_batch_size: int = 8
    max_seq_len: int = 32768
    kv_dtype: str = "int4"  # "int4", "int8", "fp16"
    device: str = "cuda"

    @property
    def max_blocks_per_seq(self) -> int:
        return (self.max_seq_len + self.block_size - 1) // self.block_size


class PagedQuantizedKVCache:
    """
    Pre-allocated paged KV-cache pool with per-token-head asymmetric quantization.
    """

    def __init__(self, config: KVCacheConfig):
        self.cfg = config
        if config.kv_dtype not in ("int4", "int8", "fp16"):
            raise ValueError(f"Unsupported kv_dtype={config.kv_dtype}")
        if config.head_dim not in (64, 128):
            raise ValueError(f"Unsupported head_dim={config.head_dim}")

        dev = torch.device(config.device)
        L = config.num_layers
        N = config.max_num_blocks
        B = config.block_size
        H = config.num_kv_heads
        D = config.head_dim

        if config.kv_dtype == "fp16":
            self.k_cache = torch.empty((L, N, B, H, D), dtype=torch.float16, device=dev)
            self.v_cache = torch.empty((L, N, B, H, D), dtype=torch.float16, device=dev)
            # Dummy 1-element scale tensors for uniform kernel signature
            self.k_scales = torch.empty((L, 1), dtype=torch.float16, device=dev)
            self.v_scales = torch.empty((L, 1), dtype=torch.float16, device=dev)
        elif config.kv_dtype == "int8":
            self.k_cache = torch.zeros((L, N, B, H, D), dtype=torch.uint8, device=dev)
            self.v_cache = torch.zeros((L, N, B, H, D), dtype=torch.uint8, device=dev)
            self.k_scales = torch.zeros((L, N, B, H, 2), dtype=torch.float16, device=dev)
            self.v_scales = torch.zeros((L, N, B, H, 2), dtype=torch.float16, device=dev)
        else:  # int4
            self.k_cache = torch.zeros((L, N, B, H, D // 2), dtype=torch.uint8, device=dev)
            self.v_cache = torch.zeros((L, N, B, H, D // 2), dtype=torch.uint8, device=dev)
            self.k_scales = torch.zeros((L, N, B, H, 2), dtype=torch.float16, device=dev)
            self.v_scales = torch.zeros((L, N, B, H, 2), dtype=torch.float16, device=dev)

        # GPU-resident block table & context lengths (int32)
        self.block_tables = torch.zeros(
            (config.max_batch_size, config.max_blocks_per_seq), dtype=torch.int32, device=dev
        )
        self.context_lens = torch.zeros((config.max_batch_size,), dtype=torch.int32, device=dev)

        # Free physical block stack (O(1) alloc/free)
        self._free_blocks: List[int] = list(range(N - 1, -1, -1))
        self._seq_blocks: Dict[int, List[int]] = {}
        self._seq_lens: Dict[int, int] = {}

    def _alloc_block(self) -> int:
        if not self._free_blocks:
            raise RuntimeError(
                f"PagedQuantizedKVCache out of blocks (max_num_blocks={self.cfg.max_num_blocks})"
            )
        return self._free_blocks.pop()

    def ensure_capacity(self, batch_idx: int, new_total_len: int) -> None:
        """Ensure enough physical blocks are allocated for batch_idx up to new_total_len."""
        needed_blocks = (new_total_len + self.cfg.block_size - 1) // self.cfg.block_size
        blocks = self._seq_blocks.setdefault(batch_idx, [])
        if needed_blocks > len(blocks):
            for idx in range(len(blocks), needed_blocks):
                phys = self._alloc_block()
                blocks.append(phys)
                self.block_tables[batch_idx, idx] = phys
        self._seq_lens[batch_idx] = new_total_len

    def set_sequence_lengths(self, lengths: List[int]) -> None:
        """Allocate blocks for a batch of sequences and update GPU context_lens."""
        for b, length in enumerate(lengths):
            self.ensure_capacity(b, length)
        self.context_lens[: len(lengths)].copy_(
            torch.tensor(lengths, dtype=torch.int32, device=self.context_lens.device)
        )

    def free_sequence(self, batch_idx: int) -> None:
        """Return all physical blocks of batch_idx to the free pool."""
        blocks = self._seq_blocks.pop(batch_idx, [])
        self._free_blocks.extend(blocks)
        self._seq_lens.pop(batch_idx, None)
        self.context_lens[batch_idx] = 0

    def reset(self) -> None:
        """Reset all allocations without freeing VRAM."""
        self._free_blocks = list(range(self.cfg.max_num_blocks - 1, -1, -1))
        self._seq_blocks.clear()
        self._seq_lens.clear()
        self.context_lens.zero_()

    def bytes_per_token_per_layer(self) -> int:
        """Exact VRAM bytes used per token per layer (K + V + scales)."""
        H = self.cfg.num_kv_heads
        D = self.cfg.head_dim
        if self.cfg.kv_dtype == "fp16":
            return 2 * H * D * 2
        elif self.cfg.kv_dtype == "int8":
            return 2 * H * (D + 4)  # D uint8 + 2 fp16 (4 bytes)
        else:  # int4
            return 2 * H * (D // 2 + 4)  # D/2 uint8 + 2 fp16 (4 bytes)

    def total_vram_bytes(self) -> int:
        """Total VRAM bytes allocated by the KV-cache pool."""
        return (
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
            + self.k_scales.numel() * self.k_scales.element_size()
            + self.v_scales.numel() * self.v_scales.element_size()
            + self.block_tables.numel() * self.block_tables.element_size()
            + self.context_lens.numel() * self.context_lens.element_size()
        )

    def compression_ratio_vs_fp16(self) -> float:
        fp16_bytes = 2 * self.cfg.num_kv_heads * self.cfg.head_dim * 2
        return fp16_bytes / self.bytes_per_token_per_layer()
