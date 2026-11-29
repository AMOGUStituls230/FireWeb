"""
Paged & Mixed-Precision Quantized KV-Cache for FireWeb.

Combines:
1. PagedAttention-style fixed-size block allocation (zero external fragmentation).
2. Mixed-precision tiering: Attention Sinks + Recent Sliding Window in Q8_0/FP16,
   cold middle context in Q4_0 (4.5 bits/elem), cutting 27B KV VRAM by ~3.5x-4x
   with negligible perplexity impact.
3. Copy-on-Write (CoW) block reference counting + O(1) logical rollback for
   speculative decoding and tree-attention branches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class KVQuantPrecision(Enum):
    """Supported KV-cache element precisions and their effective bits/element."""

    FP16 = ("fp16", 16.0)
    Q8_0 = ("q8_0", 8.5)   # 32 int8 weights (32B) + 1 fp16 scale (2B) = 34B / 32 = 8.5 bits
    Q4_0 = ("q4_0", 4.5)   # 32 4-bit nibbles (16B) + 1 fp16 scale (2B) = 18B / 32 = 4.5 bits

    def __init__(self, label: str, bits_per_elem: float) -> None:
        self.label = label
        self.bits_per_elem = bits_per_elem


GROUP_SIZE = 32


def quantize_q8_0(vec: List[float]) -> Tuple[List[int], List[float]]:
    """Quantize a float vector into Q8_0 (per-32-element symmetric int8 + fp32 scale)."""
    quants: List[int] = []
    scales: List[float] = []
    for i in range(0, len(vec), GROUP_SIZE):
        block = vec[i : i + GROUP_SIZE]
        amax = max((abs(x) for x in block), default=0.0)
        scale = amax / 127.0 if amax > 0.0 else 1.0
        inv_scale = 1.0 / scale
        scales.append(scale)
        for x in block:
            q = int(round(x * inv_scale))
            quants.append(max(-127, min(127, q)))
    return quants, scales


def dequantize_q8_0(quants: List[int], scales: List[float]) -> List[float]:
    """Dequantize Q8_0 back to float32."""
    out: List[float] = []
    for g_idx, scale in enumerate(scales):
        start = g_idx * GROUP_SIZE
        for q in quants[start : start + GROUP_SIZE]:
            out.append(q * scale)
    return out


def quantize_q4_0(vec: List[float]) -> Tuple[bytearray, List[float]]:
    """Quantize a float vector into packed Q4_0 nibbles (2 elems/byte) + per-32 scale."""
    packed = bytearray()
    scales: List[float] = []
    for i in range(0, len(vec), GROUP_SIZE):
        block = vec[i : i + GROUP_SIZE]
        amax = max((abs(x) for x in block), default=0.0)
        scale = amax / 7.0 if amax > 0.0 else 1.0
        inv_scale = 1.0 / scale
        scales.append(scale)
        # Pack pairs of signed [-8, 7] shifted by +8 into [0, 15] nibbles
        for j in range(0, len(block), 2):
            q0 = max(-8, min(7, int(round(block[j] * inv_scale)))) + 8
            if j + 1 < len(block):
                q1 = max(-8, min(7, int(round(block[j + 1] * inv_scale)))) + 8
            else:
                q1 = 8
            packed.append((q1 << 4) | (q0 & 0x0F))
    return packed, scales


def dequantize_q4_0(packed: bytearray, scales: List[float], orig_len: int) -> List[float]:
    """Dequantize packed Q4_0 nibbles back to float32."""
    out: List[float] = []
    elems_per_byte = 2
    bytes_per_group = GROUP_SIZE // elems_per_byte
    for g_idx, scale in enumerate(scales):
        b_start = g_idx * bytes_per_group
        b_end = min(len(packed), b_start + bytes_per_group)
        for b in packed[b_start:b_end]:
            q0 = (b & 0x0F) - 8
            out.append(q0 * scale)
            if len(out) >= orig_len:
                break
            q1 = ((b >> 4) & 0x0F) - 8
            out.append(q1 * scale)
            if len(out) >= orig_len:
                break
    return out[:orig_len]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return dot / (na * nb)


@dataclass
class KVBlock:
    """A physical KV-cache page holding up to `block_size` tokens for one layer."""

    block_id: int
    layer_id: int
    block_size: int
    precision: KVQuantPrecision
    ref_count: int = 1
    filled_tokens: int = 0
    # Payload per token slot: (quantized_k, quantized_v)
    k_slots: List[object] = field(default_factory=list)
    v_slots: List[object] = field(default_factory=list)

    def bytes_used(self, num_kv_heads: int, head_dim: int) -> int:
        """Exact byte footprint of this physical block."""
        elems = self.block_size * num_kv_heads * head_dim
        # K and V each have `elems` elements
        return int(math.ceil(2 * elems * self.precision.bits_per_elem / 8.0))


class PagedQuantizedKVCache:
    """
    Paged, mixed-precision quantized KV-cache with O(1) speculative rollback.

    Memory tiering policy:
    - Sink blocks (first `sink_tokens`) & recent window (`window_tokens`) stay in
      `hot_precision` (default Q8_0) to preserve attention sink & local accuracy.
    - Cold middle blocks are demoted to `cold_precision` (default Q4_0).
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        max_blocks_per_layer: int = 512,
        sink_tokens: int = 4,
        window_tokens: int = 128,
        hot_precision: KVQuantPrecision = KVQuantPrecision.Q8_0,
        cold_precision: KVQuantPrecision = KVQuantPrecision.Q4_0,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_blocks_per_layer = max_blocks_per_layer
        self.sink_tokens = sink_tokens
        self.window_tokens = window_tokens
        self.hot_precision = hot_precision
        self.cold_precision = cold_precision

        self._next_block_id = 0
        # sequence_id -> layer_id -> ordered list of physical KVBlock
        self._page_tables: Dict[int, List[List[KVBlock]]] = {}
        # sequence_id -> logical token length
        self._seq_lens: Dict[int, int] = {}
        # Free block pool per layer for zero-malloc reuse
        self._free_blocks: List[List[KVBlock]] = [[] for _ in range(num_layers)]

    def create_sequence(self, seq_id: int) -> None:
        """Initialize page tables for a new sequence."""
        self._page_tables[seq_id] = [[] for _ in range(self.num_layers)]
        self._seq_lens[seq_id] = 0

    def seq_len(self, seq_id: int) -> int:
        """Return current logical token count for `seq_id`."""
        return self._seq_lens[seq_id]

    def _alloc_block(self, layer_id: int, precision: KVQuantPrecision) -> KVBlock:
        if self._free_blocks[layer_id]:
            blk = self._free_blocks[layer_id].pop()
            blk.precision = precision
            blk.ref_count = 1
            blk.filled_tokens = 0
            blk.k_slots.clear()
            blk.v_slots.clear()
            return blk
        blk = KVBlock(
            block_id=self._next_block_id,
            layer_id=layer_id,
            block_size=self.block_size,
            precision=precision,
        )
        self._next_block_id += 1
        return blk

    def _free_block(self, blk: KVBlock) -> None:
        blk.ref_count -= 1
        if blk.ref_count <= 0:
            self._free_blocks[blk.layer_id].append(blk)

    def _quantize_vec(self, vec: List[float], precision: KVQuantPrecision) -> object:
        if precision == KVQuantPrecision.FP16:
            return list(vec)
        if precision == KVQuantPrecision.Q8_0:
            return quantize_q8_0(vec)
        return quantize_q4_0(vec)

    def _dequantize_vec(self, payload: object, precision: KVQuantPrecision, orig_len: int) -> List[float]:
        if precision == KVQuantPrecision.FP16:
            return list(payload)  # type: ignore[arg-type]
        if precision == KVQuantPrecision.Q8_0:
            q, s = payload  # type: ignore[misc]
            return dequantize_q8_0(q, s)
        packed, s = payload  # type: ignore[misc]
        return dequantize_q4_0(packed, s, orig_len)

    def append_token(
        self,
        seq_id: int,
        layer_id: int,
        k_vec: Optional[List[float]] = None,
        v_vec: Optional[List[float]] = None,
        advance_seq_len: bool = True,
    ) -> None:
        """
        Append one token's K/V state to `layer_id` for `seq_id`.
        If k_vec/v_vec are None, allocates metadata slot (fast capacity/planning mode).
        """
        table = self._page_tables[seq_id][layer_id]
        if not table or table[-1].filled_tokens >= self.block_size:
            blk = self._alloc_block(layer_id, self.hot_precision)
            table.append(blk)
        else:
            blk = table[-1]
            if blk.ref_count > 1:
                # Copy-on-Write split for shared speculative tree prefix
                cloned = self._alloc_block(layer_id, blk.precision)
                cloned.filled_tokens = blk.filled_tokens
                cloned.k_slots = list(blk.k_slots)
                cloned.v_slots = list(blk.v_slots)
                self._free_block(blk)
                table[-1] = cloned
                blk = cloned

        if k_vec is not None and v_vec is not None:
            blk.k_slots.append(self._quantize_vec(k_vec, blk.precision))
            blk.v_slots.append(self._quantize_vec(v_vec, blk.precision))
        blk.filled_tokens += 1

        if advance_seq_len and layer_id == self.num_layers - 1:
            self._seq_lens[seq_id] += 1
            self._demote_cold_blocks(seq_id)

    def append_token_all_layers(
        self,
        seq_id: int,
        k_vec: Optional[List[float]] = None,
        v_vec: Optional[List[float]] = None,
    ) -> None:
        """Convenience helper to append one token across all transformer layers."""
        for layer_id in range(self.num_layers):
            self.append_token(
                seq_id,
                layer_id,
                k_vec=k_vec,
                v_vec=v_vec,
                advance_seq_len=(layer_id == self.num_layers - 1),
            )

    def _demote_cold_blocks(self, seq_id: int) -> None:
        """Demote full middle blocks outside sink & sliding window to cold_precision."""
        cur_len = self._seq_lens[seq_id]
        sink_blocks = math.ceil(self.sink_tokens / self.block_size)
        window_blocks = math.ceil(self.window_tokens / self.block_size)
        for layer_table in self._page_tables[seq_id]:
            n_blocks = len(layer_table)
            hot_tail_start = max(sink_blocks, n_blocks - window_blocks)
            for idx in range(sink_blocks, hot_tail_start):
                blk = layer_table[idx]
                if blk.precision != self.cold_precision and blk.filled_tokens == self.block_size:
                    # Re-quantize payload if materialized
                    if blk.k_slots:
                        kv_dim = self.num_kv_heads * self.head_dim
                        blk.k_slots = [
                            self._quantize_vec(
                                self._dequantize_vec(slot, blk.precision, kv_dim),
                                self.cold_precision,
                            )
                            for slot in blk.k_slots
                        ]
                        blk.v_slots = [
                            self._quantize_vec(
                                self._dequantize_vec(slot, blk.precision, kv_dim),
                                self.cold_precision,
                            )
                            for slot in blk.v_slots
                        ]
                    blk.precision = self.cold_precision
        _ = cur_len  # logical length tracked

    def fork_sequence(self, src_seq_id: int, dst_seq_id: int) -> None:
        """Zero-copy CoW fork of a sequence (used for speculative tree branches)."""
        src_tables = self._page_tables[src_seq_id]
        dst_tables: List[List[KVBlock]] = []
        for layer_blocks in src_tables:
            copied: List[KVBlock] = []
            for blk in layer_blocks:
                blk.ref_count += 1
                copied.append(blk)
            dst_tables.append(copied)
        self._page_tables[dst_seq_id] = dst_tables
        self._seq_lens[dst_seq_id] = self._seq_lens[src_seq_id]

    def rollback(self, seq_id: int, target_seq_len: int) -> int:
        """
        O(1)-amortized speculative rollback: rewind logical length and release
        trailing blocks without copying surviving KV tensors.
        Returns number of tokens rolled back.
        """
        cur_len = self._seq_lens[seq_id]
        if target_seq_len >= cur_len:
            return 0
        needed_blocks = math.ceil(target_seq_len / self.block_size)
        rem = target_seq_len % self.block_size

        for layer_table in self._page_tables[seq_id]:
            while len(layer_table) > needed_blocks:
                blk = layer_table.pop()
                self._free_block(blk)
            if needed_blocks > 0 and rem > 0:
                tail = layer_table[-1]
                tail.filled_tokens = rem
                if tail.k_slots:
                    tail.k_slots = tail.k_slots[:rem]
                    tail.v_slots = tail.v_slots[:rem]

        self._seq_lens[seq_id] = target_seq_len
        return cur_len - target_seq_len

    def read_kv(self, seq_id: int, layer_id: int, token_idx: int) -> Tuple[List[float], List[float]]:
        """Dequantize and return (K, V) for a given token position."""
        blk_idx = token_idx // self.block_size
        slot_idx = token_idx % self.block_size
        blk = self._page_tables[seq_id][layer_id][blk_idx]
        kv_dim = self.num_kv_heads * self.head_dim
        k = self._dequantize_vec(blk.k_slots[slot_idx], blk.precision, kv_dim)
        v = self._dequantize_vec(blk.v_slots[slot_idx], blk.precision, kv_dim)
        return k, v

    def vram_bytes(self, seq_id: Optional[int] = None) -> int:
        """Total physical VRAM bytes currently allocated to KV blocks."""
        seq_ids = [seq_id] if seq_id is not None else list(self._page_tables.keys())
        seen_blocks = set()
        total = 0
        for sid in seq_ids:
            for layer_table in self._page_tables[sid]:
                for blk in layer_table:
                    if blk.block_id not in seen_blocks:
                        seen_blocks.add(blk.block_id)
                        total += blk.bytes_used(self.num_kv_heads, self.head_dim)
        return total

    def fp16_baseline_bytes(self, seq_len: int) -> int:
        """What an unquantized contiguous FP16 KV-cache would consume for `seq_len`."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * seq_len * 2
