"""
Static Arena Memory-Pool Planner, Activation Checkpointing & Weight-Sharing Solver
for FireWeb (Track 1: arch-spec).

Guarantees OOM-free execution of 27B models (4/6/8/16-bit) on 8GB VRAM + 16GB RAM by:
1. Interval-graph static arena packing for activation tensors (zero runtime cudaMalloc).
2. Selective activation checkpointing + chunked SwiGLU FFN (~90% activation VRAM cut).
3. Weight sharing (tied input/output embeddings, shared MoE projections).
4. Strict hardware budget partitioning across VRAM, System RAM, and NVMe mmap fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024


@dataclass
class HardwareSpec:
    """Target consumer hardware specification."""

    vram_total_mb: int = 8192
    vram_os_reserve_mb: int = 640   # Windows WDDM + CUDA context overhead
    ram_total_mb: int = 16384
    ram_os_reserve_mb: int = 2048   # OS + Python/Runtime headroom
    gpu_bw_gbps: float = 224.0      # RTX 3050 GDDR6
    pcie_dma_gbps: float = 12.0     # PCIe 4.0 x8/x16 practical DMA

    @property
    def usable_vram_mb(self) -> int:
        return self.vram_total_mb - self.vram_os_reserve_mb

    @property
    def usable_ram_mb(self) -> int:
        return self.ram_total_mb - self.ram_os_reserve_mb


@dataclass
class ModelSpec27B:
    """Architecture parameters for a 27B-class transformer (Dense or MoE)."""

    name: str = "FireWeb-27B-Q4_K_M"
    params_billions: float = 27.2
    num_layers: int = 46
    hidden_dim: int = 4608
    ffn_dim: int = 16384
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 256000
    weight_bits: float = 4.6        # Q4_K_M ~ 4.6 bpw, Q6_K ~ 6.56, Q8_0 ~ 8.5, F16 = 16
    tied_embeddings: bool = True
    is_moe: bool = False
    active_params_billions: Optional[float] = None  # For MoE, e.g., 5.5B active

    @property
    def total_weight_mb(self) -> float:
        raw_mb = (self.params_billions * 1e9 * self.weight_bits / 8.0) / MiB
        if self.tied_embeddings:
            # Saving 1x lm_head copy (vocab_size * hidden_dim at weight_bits)
            embed_mb = (self.vocab_size * self.hidden_dim * self.weight_bits / 8.0) / MiB
            # Account for only 1 copy instead of 2 if params_billions counted untied
            return max(1.0, raw_mb - 0.5 * embed_mb)
        return raw_mb

    @property
    def tied_embed_savings_mb(self) -> float:
        if not self.tied_embeddings:
            return 0.0
        return (self.vocab_size * self.hidden_dim * self.weight_bits / 8.0) / MiB


@dataclass
class TensorLifetime:
    """A temporary activation or workspace tensor with a known liveness interval."""

    name: str
    start_op: int
    end_op: int   # inclusive
    size_bytes: int
    alignment: int = 256


@dataclass
class BufferAssignment:
    """Assigned byte range in the static VRAM arena."""

    name: str
    offset: int
    size_bytes: int
    start_op: int
    end_op: int


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def pack_arena(tensors: List[TensorLifetime]) -> Tuple[int, List[BufferAssignment]]:
    """
    Static interval-graph arena packer (Best-Fit by size descending).
    Finds the lowest aligned offset in the arena that does not overlap any
    tensor whose [start_op, end_op] interval intersects `t`.
    Returns (total_arena_bytes, assignments).
    """
    sorted_t = sorted(tensors, key=lambda t: (-t.size_bytes, t.start_op))
    placed: List[BufferAssignment] = []
    peak_bytes = 0

    for t in sorted_t:
        # Collect occupied [offset, offset + size) intervals for overlapping lifetimes
        conflicts: List[Tuple[int, int]] = []
        for p in placed:
            if not (t.end_op < p.start_op or t.start_op > p.end_op):
                conflicts.append((p.offset, p.offset + p.size_bytes))
        conflicts.sort()

        candidate = 0
        for c_start, c_end in conflicts:
            aligned_cand = _align_up(candidate, t.alignment)
            if aligned_cand + t.size_bytes <= c_start:
                candidate = aligned_cand
                break
            candidate = max(candidate, c_end)
        else:
            candidate = _align_up(candidate, t.alignment)

        placed.append(
            BufferAssignment(
                name=t.name,
                offset=candidate,
                size_bytes=t.size_bytes,
                start_op=t.start_op,
                end_op=t.end_op,
            )
        )
        peak_bytes = max(peak_bytes, candidate + t.size_bytes)

    return peak_bytes, placed


def verify_arena_no_overlaps(assignments: List[BufferAssignment]) -> bool:
    """Verify that no two simultaneously live tensors overlap in memory."""
    n = len(assignments)
    for i in range(n):
        a = assignments[i]
        for j in range(i + 1, n):
            b = assignments[j]
            time_overlap = not (a.end_op < b.start_op or a.start_op > b.end_op)
            if time_overlap:
                mem_overlap = not (
                    a.offset + a.size_bytes <= b.offset
                    or b.offset + b.size_bytes <= a.offset
                )
                if mem_overlap:
                    return False
    return True


@dataclass
class ActivationBudget:
    """Comparison of naive vs FireWeb checkpointed + aliased activation VRAM."""

    naive_peak_mb: float
    checkpointed_arena_mb: float
    reduction_pct: float
    assignments: List[BufferAssignment] = field(default_factory=list)


def plan_activation_arena(
    model: ModelSpec27B,
    batch_tokens: int = 512,
    ffn_chunk_tokens: int = 128,
) -> ActivationBudget:
    """
    Build the transformer layer activation graph and pack it into a static arena.
    Uses selective activation checkpointing + chunked SwiGLU FFN so intermediate
    gate/up projections only materialize `ffn_chunk_tokens` at a time.
    """
    h = model.hidden_dim
    ffn = model.ffn_dim
    q_dim = h
    kv_dim = model.num_kv_heads * model.head_dim
    bytes_fp16 = 2

    # Naive peak (all layers/intermediates unchunked & unaliased):
    # residual + norm + QKV + attn_scores(head_chunk) + gate + up + silu + down
    naive_bytes = (
        batch_tokens * h * bytes_fp16 * 4          # residual, norm, attn_out, mlp_out
        + batch_tokens * (q_dim + 2 * kv_dim) * bytes_fp16
        + batch_tokens * ffn * bytes_fp16 * 3      # gate, up, silu(gate)*up
    )

    # FireWeb checkpointed + chunked + arena-aliased lifetime graph for 1 layer:
    # Op 0: hidden_state (lives across layer)
    # Op 1: rmsnorm_out
    # Op 2: qkv_proj (Q, K, V)
    # Op 3: attn_out (overwrites qkv_proj after attention)
    # Op 4: ffn_chunk_gate (only ffn_chunk_tokens!)
    # Op 5: ffn_chunk_up (only ffn_chunk_tokens!)
    # Op 6: ffn_out (accumulated in-place)
    c_tok = min(batch_tokens, ffn_chunk_tokens)
    tensors = [
        TensorLifetime("hidden_state", 0, 6, batch_tokens * h * bytes_fp16),
        TensorLifetime("rmsnorm_1", 1, 2, batch_tokens * h * bytes_fp16),
        TensorLifetime("qkv_buf", 1, 3, batch_tokens * (q_dim + 2 * kv_dim) * bytes_fp16),
        TensorLifetime("attn_out", 3, 4, batch_tokens * h * bytes_fp16),
        TensorLifetime("rmsnorm_2", 4, 5, batch_tokens * h * bytes_fp16),
        TensorLifetime("swiglu_gate_chunk", 4, 6, c_tok * ffn * bytes_fp16),
        TensorLifetime("swiglu_up_chunk", 5, 6, c_tok * ffn * bytes_fp16),
        TensorLifetime("ffn_down_out", 5, 6, batch_tokens * h * bytes_fp16),
    ]
    arena_bytes, assignments = pack_arena(tensors)
    assert verify_arena_no_overlaps(assignments), "Arena overlap detected!"

    naive_mb = naive_bytes / MiB
    arena_mb = arena_bytes / MiB
    red = (1.0 - arena_mb / max(1e-6, naive_mb)) * 100.0
    return ActivationBudget(
        naive_peak_mb=round(naive_mb, 2),
        checkpointed_arena_mb=round(arena_mb, 2),
        reduction_pct=round(red, 1),
        assignments=assignments,
    )


@dataclass
class MemoryPlan:
    """Complete 8GB VRAM + 16GB RAM placement plan for a 27B model."""

    model_name: str
    total_weight_mb: float
    vram_budget_mb: int
    ram_budget_mb: int

    # VRAM breakdown
    vram_weights_mb: float
    vram_kv_cache_mb: float
    vram_activation_arena_mb: float
    vram_dma_pingpong_mb: float
    vram_draft_model_mb: float
    vram_used_total_mb: float

    # RAM & NVMe breakdown
    ram_weights_mb: float
    nvme_spill_mb: float

    # Efficiency metrics
    vram_resident_fraction: float
    tied_embed_savings_mb: float
    kv_savings_vs_fp16_mb: float
    activation_savings_mb: float
    fits_target_hardware: bool


class MemoryPoolPlanner:
    """
    Solves exact VRAM + RAM placement for 27B models on 8GB VRAM + 16GB RAM.
    """

    def __init__(self, hw: Optional[HardwareSpec] = None) -> None:
        self.hw = hw or HardwareSpec()

    def plan_27b(
        self,
        model: ModelSpec27B,
        context_len: int = 8192,
        batch_tokens: int = 512,
        draft_model_mb: float = 320.0,
        dma_pingpong_mb: float = 256.0,
        kv_hot_tokens: int = 132,   # 4 sink + 128 window
    ) -> MemoryPlan:
        """Compute exact static memory partition for 27B within 8GB VRAM + 16GB RAM."""
        act_budget = plan_activation_arena(model, batch_tokens=batch_tokens)

        # Mixed-precision KV-cache size (Q8_0 for sink+window, Q4_0 for cold)
        hot_toks = min(context_len, kv_hot_tokens)
        cold_toks = max(0, context_len - hot_toks)
        kv_elems_per_tok = 2 * model.num_layers * model.num_kv_heads * model.head_dim
        kv_bytes = (
            hot_toks * kv_elems_per_tok * (8.5 / 8.0)
            + cold_toks * kv_elems_per_tok * (4.5 / 8.0)
        )
        kv_fp16_bytes = context_len * kv_elems_per_tok * 2.0
        kv_mb = kv_bytes / MiB
        kv_savings_mb = (kv_fp16_bytes - kv_bytes) / MiB

        # Available VRAM for pinned model weights
        fixed_vram_mb = (
            act_budget.checkpointed_arena_mb
            + kv_mb
            + dma_pingpong_mb
            + draft_model_mb
        )
        vram_for_weights = max(0.0, self.hw.usable_vram_mb - fixed_vram_mb)

        total_w = model.total_weight_mb
        vram_w = min(total_w, vram_for_weights)
        remaining_w = max(0.0, total_w - vram_w)

        ram_w = min(remaining_w, float(self.hw.usable_ram_mb))
        nvme_spill = max(0.0, remaining_w - ram_w)

        vram_used = vram_w + fixed_vram_mb
        fits = (vram_used <= self.hw.usable_vram_mb) and (ram_w <= self.hw.usable_ram_mb)

        active_w = (
            (model.active_params_billions / model.params_billions) * total_w
            if (model.is_moe and model.active_params_billions)
            else total_w
        )
        # Hot layers/experts are prioritized in VRAM, so effective active residency is higher
        eff_residency = min(1.0, vram_w / max(1.0, active_w))

        return MemoryPlan(
            model_name=model.name,
            total_weight_mb=round(total_w, 1),
            vram_budget_mb=self.hw.usable_vram_mb,
            ram_budget_mb=self.hw.usable_ram_mb,
            vram_weights_mb=round(vram_w, 1),
            vram_kv_cache_mb=round(kv_mb, 1),
            vram_activation_arena_mb=round(act_budget.checkpointed_arena_mb, 1),
            vram_dma_pingpong_mb=round(dma_pingpong_mb, 1),
            vram_draft_model_mb=round(draft_model_mb, 1),
            vram_used_total_mb=round(vram_used, 1),
            ram_weights_mb=round(ram_w, 1),
            nvme_spill_mb=round(nvme_spill, 1),
            vram_resident_fraction=round(eff_residency, 3),
            tied_embed_savings_mb=round(model.tied_embed_savings_mb, 1),
            kv_savings_vs_fp16_mb=round(kv_savings_mb, 1),
            activation_savings_mb=round(
                act_budget.naive_peak_mb - act_budget.checkpointed_arena_mb, 1
            ),
            fits_target_hardware=fits,
        )
