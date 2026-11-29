"""
FireWeb Track 3: High-Throughput Attention + CUDA Graph Decode Engine.

Combines:
1. Prefill: Fused RoPE + KV Quantize + Paged Scatter (1 kernel) + FlashAttention-2 / cuDNN SDPA.
2. Decode:  Fused RoPE + KV Quantize + Paged Scatter (1 kernel) + Split-K FlashDecoding
            over paged INT4/INT8/FP16 KV-cache (2 kernels).
3. CUDA Graph Capture (`CUDAGraphDecodeRunner`): Eliminates all Python and CUDA
   launch overhead across single-layer or multi-layer decode steps.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .cuda_kernels import (
    get_compiled_module,
    launch_flash_paged_gqa_decode,
    launch_fused_rope_kv_append,
)
from .paged_kv_cache import PagedQuantizedKVCache


def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    rope_theta: float = 10000.0,
    device: str | torch.device = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP16 cosine and sine tables [max_seq_len, head_dim // 2]."""
    half_d = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # [max_seq_len, half_d]
    return freqs.cos().to(torch.float16).contiguous(), freqs.sin().to(torch.float16).contiguous()


class FireWebAttention:
    """
    Memory-minimal, high-throughput GQA Attention module backed by PagedQuantizedKVCache.
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        kv_cache: PagedQuantizedKVCache,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        num_splits: int = 8,
        max_batch_size: int = 8,
    ):
        assert num_q_heads % num_kv_heads == 0, "num_q_heads must be divisible by num_kv_heads"
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.gqa_group = num_q_heads // num_kv_heads
        self.head_dim = head_dim
        self.kv_cache = kv_cache
        self.cos_cache = cos_cache
        self.sin_cache = sin_cache
        self.num_splits = num_splits
        self.inv_sqrt_d = 1.0 / math.sqrt(head_dim)

        dev = kv_cache.k_cache.device
        # Pre-allocated Split-K scratchpad (zero allocation during decode!)
        self.partial_out = torch.empty(
            (max_batch_size, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=dev
        )
        self.partial_ml = torch.empty(
            (max_batch_size, num_q_heads, num_splits, 2), dtype=torch.float32, device=dev
        )
        self.decode_out = torch.empty(
            (max_batch_size, num_q_heads, head_dim), dtype=torch.float16, device=dev
        )

        # Warm up NVRTC compilation once at init time
        get_compiled_module(
            head_dim=head_dim,
            block_size=kv_cache.cfg.block_size,
            kv_dtype=kv_cache.cfg.kv_dtype,
            gqa_group=self.gqa_group,
        )

    def prefill(
        self,
        layer_idx: int,
        q: torch.Tensor,  # [B, S, H_q, D] fp16 (modified in-place with RoPE)
        k: torch.Tensor,  # [B, S, H_kv, D] fp16
        v: torch.Tensor,  # [B, S, H_kv, D] fp16
        positions: torch.Tensor,  # [B] int32 starting pos
    ) -> torch.Tensor:
        """
        Prefill attention:
        1. Fused RoPE on Q & K + Quantize K/V + Paged Scatter into KV-cache.
        2. PyTorch FlashAttention-2 / cuDNN SDPA on FP16 Q, K_rot, V.
        """
        B, S, H_q, D = q.shape
        # Apply RoPE to K for SDPA as well, or let fused kernel do Q & scatter K_rot/V.
        # Note: fused_rope_kv_append modifies Q in-place; for SDPA we also rotate K in-place
        # via a tiny slice or apply RoPE to K before SDPA. Here we apply RoPE to K on-device
        # for SDPA so Q & K both have identical RoPE.
        pos_ids = positions.unsqueeze(1) + torch.arange(S, device=q.device, dtype=torch.int32).unsqueeze(0)
        cos = self.cos_cache[pos_ids].unsqueeze(2)  # [B, S, 1, D/2]
        sin = self.sin_cache[pos_ids].unsqueeze(2)
        k0, k1 = k[..., : D // 2], k[..., D // 2 :]
        k_rot = torch.cat((k0 * cos - k1 * sin, k1 * cos + k0 * sin), dim=-1)

        launch_fused_rope_kv_append(
            q=q,
            k=k,
            v=v,
            cos_cache=self.cos_cache,
            sin_cache=self.sin_cache,
            positions=positions,
            block_tables=self.kv_cache.block_tables[:B],
            k_cache=self.kv_cache.k_cache[layer_idx],
            v_cache=self.kv_cache.v_cache[layer_idx],
            k_scales=self.kv_cache.k_scales[layer_idx],
            v_scales=self.kv_cache.v_scales[layer_idx],
            block_size=self.kv_cache.cfg.block_size,
            kv_dtype=self.kv_cache.cfg.kv_dtype,
            gqa_group=self.gqa_group,
        )

        # Transpose to [B, H, S, D] for PyTorch FlashAttention-2 / SDPA
        q_t = q.transpose(1, 2)
        k_t = k_rot.transpose(1, 2)
        v_t = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q_t, k_t, v_t, is_causal=True, enable_gqa=(self.gqa_group > 1)
        )
        return out.transpose(1, 2).contiguous()

    def decode_step_kernels(
        self,
        layer_idx: int,
        q: torch.Tensor,  # [B, 1, H_q, D] fp16
        k: torch.Tensor,  # [B, 1, H_kv, D] fp16
        v: torch.Tensor,  # [B, 1, H_kv, D] fp16
        positions: torch.Tensor,  # [B] int32 (current token index, i.e. ctx_len - 1)
        context_lens: torch.Tensor,  # [B] int32 (total tokens including this new token)
        out: Optional[torch.Tensor] = None,  # [B, H_q, D] fp16
    ) -> torch.Tensor:
        """
        Pure GPU-kernel decode step (no host-device sync, CUDA-Graph-safe!).
        """
        B = q.shape[0]
        if out is None:
            out = self.decode_out[:B]

        launch_fused_rope_kv_append(
            q=q,
            k=k,
            v=v,
            cos_cache=self.cos_cache,
            sin_cache=self.sin_cache,
            positions=positions,
            block_tables=self.kv_cache.block_tables[:B],
            k_cache=self.kv_cache.k_cache[layer_idx],
            v_cache=self.kv_cache.v_cache[layer_idx],
            k_scales=self.kv_cache.k_scales[layer_idx],
            v_scales=self.kv_cache.v_scales[layer_idx],
            block_size=self.kv_cache.cfg.block_size,
            kv_dtype=self.kv_cache.cfg.kv_dtype,
            gqa_group=self.gqa_group,
        )

        launch_flash_paged_gqa_decode(
            q=q.view(B, self.num_q_heads, self.head_dim),
            k_cache=self.kv_cache.k_cache[layer_idx],
            v_cache=self.kv_cache.v_cache[layer_idx],
            k_scales=self.kv_cache.k_scales[layer_idx],
            v_scales=self.kv_cache.v_scales[layer_idx],
            block_tables=self.kv_cache.block_tables[:B],
            context_lens=context_lens,
            partial_out=self.partial_out[:B],
            partial_ml=self.partial_ml[:B],
            out=out,
            block_size=self.kv_cache.cfg.block_size,
            kv_dtype=self.kv_cache.cfg.kv_dtype,
            gqa_group=self.gqa_group,
            num_splits=self.num_splits,
            inv_sqrt_d=self.inv_sqrt_d,
        )
        return out


class CUDAGraphDecodeRunner:
    """
    Captures the decode attention kernel sequence (1 layer or N layers) into a
    torch.cuda.CUDAGraph so replay has near-zero Python/CPU launch overhead (~2-5 us).
    """

    def __init__(self, attn: FireWebAttention, batch_size: int, num_layers: int = 1):
        self.attn = attn
        self.batch_size = batch_size
        self.num_layers = num_layers
        dev = attn.kv_cache.k_cache.device

        # Static device buffers for graph capture & replay
        self.q_buf = torch.zeros(
            (batch_size, 1, attn.num_q_heads, attn.head_dim), dtype=torch.float16, device=dev
        )
        self.k_buf = torch.zeros(
            (batch_size, 1, attn.num_kv_heads, attn.head_dim), dtype=torch.float16, device=dev
        )
        self.v_buf = torch.zeros(
            (batch_size, 1, attn.num_kv_heads, attn.head_dim), dtype=torch.float16, device=dev
        )
        self.pos_buf = torch.zeros((batch_size,), dtype=torch.int32, device=dev)
        self.ctx_buf = torch.ones((batch_size,), dtype=torch.int32, device=dev)
        self.out_buf = torch.zeros(
            (batch_size, attn.num_q_heads, attn.head_dim), dtype=torch.float16, device=dev
        )

        # Warmup on a side stream before capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                for l_idx in range(num_layers):
                    attn.decode_step_kernels(
                        l_idx, self.q_buf, self.k_buf, self.v_buf, self.pos_buf, self.ctx_buf, self.out_buf
                    )
        torch.cuda.current_stream().wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for l_idx in range(num_layers):
                attn.decode_step_kernels(
                    l_idx, self.q_buf, self.k_buf, self.v_buf, self.pos_buf, self.ctx_buf, self.out_buf
                )

    def replay(
        self,
        q: Optional[torch.Tensor] = None,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        context_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if q is not None:
            self.q_buf.copy_(q)
        if k is not None:
            self.k_buf.copy_(k)
        if v is not None:
            self.v_buf.copy_(v)
        if positions is not None:
            self.pos_buf.copy_(positions)
        if context_lens is not None:
            self.ctx_buf.copy_(context_lens)
        self.graph.replay()
        return self.out_buf
