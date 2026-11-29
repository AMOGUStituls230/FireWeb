"""Real quantized Transformer & MoE forward pass for FireWeb `.fwb` models."""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import FireWebConfig
from .cuda_quant import cuda_quant_dequant, cuda_quant_gemv
from .master import FWBReader, TensorInfo


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    out = xf * torch.rsqrt(var + eps)
    return (out * w.float()).to(x.dtype)


def _apply_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int) -> torch.Tensor:
    """Half-rotated NeoX RoPE. x: [B, S, H, D]."""
    _b, s, _h, d = x.shape
    c = cos[start_pos : start_pos + s].unsqueeze(0).unsqueeze(2).float()
    sn = sin[start_pos : start_pos + s].unsqueeze(0).unsqueeze(2).float()
    xf = x.float()
    x0, x1 = xf[..., : d // 2], xf[..., d // 2 :]
    out = torch.cat([x0 * c - x1 * sn, x1 * c + x0 * sn], dim=-1)
    return out.to(x.dtype)


def _apply_rope_neox_indexed(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_idx: torch.Tensor
) -> torch.Tensor:
    """CUDA-Graph-safe NeoX RoPE using a 1-element GPU `pos_idx` tensor. x: [B, 1, H, D]."""
    c = cos.index_select(0, pos_idx).view(1, 1, 1, -1).float()
    sn = sin.index_select(0, pos_idx).view(1, 1, 1, -1).float()
    xf = x.float()
    d = xf.shape[-1]
    x0, x1 = xf[..., : d // 2], xf[..., d // 2 :]
    out = torch.cat([x0 * c - x1 * sn, x1 * c + x0 * sn], dim=-1)
    return out.to(x.dtype)


def _dequant_q5_0_cpu(raw_u8: np.ndarray, numel: int) -> torch.Tensor:
    """Dequantize GGML Q5_0 (32 elems/block, 22 bytes/block: f16 d + 4B qh + 16B qs)."""
    n_blk = numel // 32
    arr = raw_u8.reshape(n_blk, 22)
    d = arr[:, :2].view(np.float16).astype(np.float32)  # [n_blk, 1]
    qh = arr[:, 2:6].view(np.uint32)  # [n_blk, 1]
    qs = arr[:, 6:22]  # [n_blk, 16]
    out = np.empty((n_blk, 32), dtype=np.float32)
    for j in range(16):
        lo = (qs[:, j] & 0x0F).astype(np.int32)
        hi = (qs[:, j] >> 4).astype(np.int32)
        xh0 = ((qh[:, 0] >> j) & 1).astype(np.int32) << 4
        xh1 = ((qh[:, 0] >> (j + 16)) & 1).astype(np.int32) << 4
        out[:, j] = d[:, 0] * ((lo | xh0) - 16)
        out[:, j + 16] = d[:, 0] * ((hi | xh1) - 16)
    return torch.from_numpy(out.reshape(numel)).to(torch.float16)


def _dequant_row_cpu(raw_bytes: bytes, dtype_name: str, cols: int) -> torch.Tensor:
    """Dequantize a single row (e.g. embedding lookup) on CPU to float16."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if dtype_name == "F32":
        return torch.from_numpy(arr.view(np.float32).copy()).to(torch.float16)
    if dtype_name == "F16":
        return torch.from_numpy(arr.view(np.float16).copy())
    if dtype_name == "BF16":
        u32 = arr.view(np.uint16).astype(np.uint32) << 16
        return torch.from_numpy(u32.view(np.float32)).to(torch.float16)
    if dtype_name == "Q8_0":
        nb = cols // 32
        b = arr.reshape(nb, 34)
        d = b[:, :2].view(np.float16).astype(np.float32)
        qs = b[:, 2:34].view(np.int8).astype(np.float32)
        return torch.from_numpy((d * qs).reshape(cols)).to(torch.float16)
    if dtype_name == "Q4_K":
        nb = cols // 256
        b = arr.reshape(nb, 144)
        d = b[:, 0:2].view(np.float16).astype(np.float32)[:, 0]
        dmin = b[:, 2:4].view(np.float16).astype(np.float32)[:, 0]
        sc = b[:, 4:16]
        qs = b[:, 16:144]
        out = np.empty((nb, 256), dtype=np.float32)
        for j in range(4):
            is0, is1 = 2 * j, 2 * j + 1
            if is0 < 4:
                sc1, m1 = sc[:, is0] & 63, sc[:, is0 + 4] & 63
            else:
                sc1 = (sc[:, is0 + 4] & 0x0F) | ((sc[:, is0 - 4] >> 6) << 4)
                m1 = (sc[:, is0 + 4] >> 4) | ((sc[:, is0] >> 6) << 4)
            if is1 < 4:
                sc2, m2 = sc[:, is1] & 63, sc[:, is1 + 4] & 63
            else:
                sc2 = (sc[:, is1 + 4] & 0x0F) | ((sc[:, is1 - 4] >> 6) << 4)
                m2 = (sc[:, is1 + 4] >> 4) | ((sc[:, is1] >> 6) << 4)
            q_chunk = qs[:, j * 32 : (j + 1) * 32]
            out[:, j * 64 : j * 64 + 32] = (d * sc1)[:, None] * (q_chunk & 0x0F) - (dmin * m1)[:, None]
            out[:, j * 64 + 32 : (j + 1) * 64] = (d * sc2)[:, None] * (q_chunk >> 4) - (dmin * m2)[:, None]
        return torch.from_numpy(out.reshape(cols)).to(torch.float16)
    if dtype_name == "Q6_K":
        nb = cols // 256
        b = arr.reshape(nb, 210)
        ql = b[:, 0:128]
        qh = b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = b[:, 208:210].view(np.float16).astype(np.float32)[:, 0]
        out = np.empty((nb, 256), dtype=np.float32)
        for n in range(2):
            ql_n = ql[:, n * 64 : (n + 1) * 64]
            qh_n = qh[:, n * 32 : (n + 1) * 32]
            sc_n = sc[:, n * 8 : (n + 1) * 8]
            for l in range(32):
                is_idx = l >> 4
                q1 = ((ql_n[:, l] & 0x0F) | (((qh_n[:, l] >> 0) & 3) << 4)).astype(np.int32) - 32
                q2 = ((ql_n[:, l + 32] & 0x0F) | (((qh_n[:, l] >> 2) & 3) << 4)).astype(np.int32) - 32
                q3 = ((ql_n[:, l] >> 4) | (((qh_n[:, l] >> 4) & 3) << 4)).astype(np.int32) - 32
                q4 = ((ql_n[:, l + 32] >> 4) | (((qh_n[:, l] >> 6) & 3) << 4)).astype(np.int32) - 32
                out[:, n * 128 + l] = d * sc_n[:, is_idx + 0] * q1
                out[:, n * 128 + l + 32] = d * sc_n[:, is_idx + 2] * q2
                out[:, n * 128 + l + 64] = d * sc_n[:, is_idx + 4] * q3
                out[:, n * 128 + l + 96] = d * sc_n[:, is_idx + 6] * q4
        return torch.from_numpy(out.reshape(cols)).to(torch.float16)
    if dtype_name == "Q5_0":
        return _dequant_q5_0_cpu(arr, cols)
    raise NotImplementedError(f"Unsupported dtype for CPU row dequant: {dtype_name}")


def _row_bytes(dtype_name: str, cols: int) -> int:
    if dtype_name == "F32":
        return cols * 4
    if dtype_name in ("F16", "BF16"):
        return cols * 2
    if dtype_name == "Q8_0":
        return (cols // 32) * 34
    if dtype_name == "Q5_0":
        return (cols // 32) * 22
    if dtype_name == "Q4_K":
        return (cols // 256) * 144
    if dtype_name == "Q6_K":
        return (cols // 256) * 210
    raise NotImplementedError(f"Unsupported dtype: {dtype_name}")


class QuantizedLinear:
    """Quantized weight matrix backed by `.fwb` mmap (kept quantized in VRAM or streamed)."""

    def __init__(self, info: TensorInfo, raw_u8: torch.Tensor, device: torch.device) -> None:
        self.name = info.name
        self.dtype_name = info.dtype_name
        # GGUF shape: [in_features, out_features]
        self.in_features = int(info.shape[0])
        self.out_features = int(info.shape[1]) if len(info.shape) > 1 else 1
        self.device = device
        self.w = self._to_device_tensor(raw_u8, device)

    def _to_device_tensor(self, raw_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
        if self.dtype_name in ("Q4_K", "Q6_K", "Q8_0"):
            return raw_u8.to(device, non_blocking=True)
        if self.dtype_name == "F16":
            return raw_u8.view(torch.float16).view(self.out_features, self.in_features).to(device)
        if self.dtype_name == "F32":
            return raw_u8.view(torch.float32).view(self.out_features, self.in_features).to(torch.float16).to(device)
        if self.dtype_name == "BF16":
            return raw_u8.view(torch.bfloat16).view(self.out_features, self.in_features).to(torch.float16).to(device)
        if self.dtype_name == "Q5_0":
            deq = _dequant_q5_0_cpu(raw_u8.numpy(), self.out_features * self.in_features)
            return deq.view(self.out_features, self.in_features).to(device)
        raise NotImplementedError(f"Unsupported linear dtype {self.dtype_name} for {self.name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [M, in_features] float16 -> [M, out_features] float16."""
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        m = x2d.shape[0]
        if self.dtype_name in ("Q4_K", "Q6_K", "Q8_0") and self.device.type == "cuda":
            if m == 1:
                x_in = x2d[0].float() if self.dtype_name == "Q4_K" else x2d[0]
                y = cuda_quant_gemv(self.dtype_name, self.w, x_in, self.out_features, self.in_features)
                return y.reshape(*orig_shape[:-1], self.out_features)
            w_f16 = cuda_quant_dequant(
                self.dtype_name, self.w, self.out_features * self.in_features
            ).view(self.out_features, self.in_features)
            y = torch.matmul(x2d, w_f16.t())
            return y.reshape(*orig_shape[:-1], self.out_features)
        y = torch.matmul(x2d.to(self.w.device), self.w.t()).to(x.device)
        return y.reshape(*orig_shape[:-1], self.out_features)


class _VRAMExpertCache:
    """LRU cache of MoE expert `(gate, up, down)` QuantizedLinears on GPU."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = max(1, capacity)
        self.device = device
        self._cache: OrderedDict[tuple[int, int], tuple[QuantizedLinear, QuantizedLinear, QuantizedLinear]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get_expert(
        self,
        reader: FWBReader,
        layer_idx: int,
        expert_idx: int,
        in_dim: int,
        inter_dim: int,
    ) -> tuple[QuantizedLinear, QuantizedLinear, QuantizedLinear]:
        key = (layer_idx, expert_idx)
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.misses += 1
        if len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)

        def _slice_exp(suffix: str, inf: int, outf: int) -> QuantizedLinear:
            tname = f"blk.{layer_idx}.{suffix}"
            tinfo = reader.tensors[tname]
            view = reader.get_tensor_view(tname)
            exp_bytes = _row_bytes(tinfo.dtype_name, inf) * outf
            start = expert_idx * exp_bytes
            raw = torch.from_numpy(np.frombuffer(view[start : start + exp_bytes], dtype=np.uint8).copy())
            sub_info = TensorInfo(
                name=f"{tname}[{expert_idx}]",
                dtype=tinfo.dtype,
                dtype_name=tinfo.dtype_name,
                shape=[inf, outf],
                offset=tinfo.offset + start,
                nbytes=exp_bytes,
            )
            return QuantizedLinear(sub_info, raw, self.device)

        g = _slice_exp("ffn_gate_exps.weight", in_dim, inter_dim)
        u = _slice_exp("ffn_up_exps.weight", in_dim, inter_dim)
        d = _slice_exp("ffn_down_exps.weight", inter_dim, in_dim)
        self._cache[key] = (g, u, d)
        return g, u, d


class TorchFireWebRunner:
    """Real neural-net forward pass runner backed by `.fwb` zero-copy mmap + CUDA."""

    def __init__(
        self,
        reader: FWBReader,
        config: FireWebConfig,
        device: str = "auto",
        use_cuda_graph: bool = True,
    ) -> None:
        self.reader = reader
        self.config = config
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")

        self.n_layers = config.num_hidden_layers
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim or (self.hidden_size // max(1, self.n_heads))
        self.rms_eps = config.rms_norm_eps

        # Build RoPE cos/sin cache
        self.max_cache_seq = min(2048, max(512, config.max_position_embeddings))
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=self.device) / self.head_dim)
        )
        t = torch.arange(self.max_cache_seq, dtype=torch.float32, device=self.device)
        freqs = torch.outer(t, inv_freq)
        self.cos_cache = torch.cos(freqs)
        self.sin_cache = torch.sin(freqs)

        # Load norms & non-expert linear weights
        self._tensors_f32: dict[str, torch.Tensor] = {}
        self._linears: dict[str, QuantizedLinear] = {}
        self._load_weights()

        # MoE expert cache in VRAM
        slots = max(16, config.offload.moe_expert_cache_slots * max(1, self.n_layers // 4))
        self._expert_cache = _VRAMExpertCache(capacity=slots, device=self.device)

        # Static KV cache for CUDA Graph & zero-allocation decode
        self._kv_k: list[torch.Tensor | None] = [None] * self.n_layers
        self._kv_v: list[torch.Tensor | None] = [None] * self.n_layers
        self._ssm_states: list[torch.Tensor | None] = [None] * self.n_layers
        self._ssm_conv_buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * self.n_layers
        self._seq_pos = 0
        self._is_moe = any("_exps.weight" in n for n in self.reader.tensors)

        # CUDA Graph state (captured lazily on first single-token decode)
        self._pos_idx = torch.zeros(1, dtype=torch.long, device=self.device)
        self._k_range = torch.arange(self.max_cache_seq, dtype=torch.long, device=self.device)
        self._static_h: torch.Tensor | None = None
        self._static_logits: torch.Tensor | None = None
        self._decode_graph: Any = None

    def _load_raw_u8(self, name: str) -> torch.Tensor:
        view = self.reader.get_tensor_view(name)
        return torch.from_numpy(np.frombuffer(view, dtype=np.uint8).copy())

    def _load_f32(self, name: str) -> torch.Tensor:
        if name not in self._tensors_f32:
            view = self.reader.get_tensor_view(name)
            arr = np.frombuffer(view, dtype=np.float32).copy()
            self._tensors_f32[name] = torch.from_numpy(arr).to(self.device)
        return self._tensors_f32[name]

    def _load_weights(self) -> None:
        # Load all non-embedding, non-routed-expert tensors into VRAM (or CPU)
        for name, info in self.reader.tensors.items():
            if name == "token_embd.weight":
                continue  # Kept in zero-copy mmap for O(1) row lookup!
            if "_exps.weight" in name:
                continue  # Streamed & LRU-cached per active expert!
            if info.dtype_name == "F32" and (
                len(info.shape) != 2 or min(info.shape) <= 128
            ):
                self._load_f32(name)
            elif len(info.shape) <= 2 and info.dtype_name in ("Q4_K", "Q6_K", "Q8_0", "F16", "BF16", "F32", "Q5_0"):
                self._linears[name] = QuantizedLinear(info, self._load_raw_u8(name), self.device)

        # If output.weight is absent (tied embeddings), load token_embd.weight as QuantizedLinear for LM head
        if "output.weight" not in self._linears and "token_embd.weight" in self.reader.tensors:
            info = self.reader.tensors["token_embd.weight"]
            self._linears["output.weight"] = QuantizedLinear(info, self._load_raw_u8("token_embd.weight"), self.device)

    def reset_cache(self) -> None:
        self._ssm_states = [None] * self.n_layers
        self._ssm_conv_buf = [None] * self.n_layers
        self._seq_pos = 0

    def _ensure_kv_cache(self, l: int, dtype: torch.dtype) -> None:
        if self._kv_k[l] is None:
            shape = (1, self.n_kv_heads, self.max_cache_seq, self.head_dim)
            self._kv_k[l] = torch.zeros(shape, dtype=dtype, device=self.device)
            self._kv_v[l] = torch.zeros(shape, dtype=dtype, device=self.device)

    def _embed_tokens(self, token_ids: list[int]) -> torch.Tensor:
        info = self.reader.tensors["token_embd.weight"]
        cols = int(info.shape[0])
        rbytes = _row_bytes(info.dtype_name, cols)
        view = self.reader.get_tensor_view("token_embd.weight")
        rows = []
        for tid in token_ids:
            off = int(tid) * rbytes
            rows.append(_dequant_row_cpu(bytes(view[off : off + rbytes]), info.dtype_name, cols))
        return torch.stack(rows, dim=0).to(self.device)  # [S, H]

    def _forward_attention(
        self, l: int, h: torch.Tensor, start_pos: int, graph_mode: bool = False
    ) -> torch.Tensor:
        s = h.shape[0]
        q = self._linears[f"blk.{l}.attn_q.weight"].forward(h).view(1, s, self.n_heads, self.head_dim)
        k = self._linears[f"blk.{l}.attn_k.weight"].forward(h).view(1, s, self.n_kv_heads, self.head_dim)
        v = self._linears[f"blk.{l}.attn_v.weight"].forward(h).view(1, s, self.n_kv_heads, self.head_dim)

        qn_name = f"blk.{l}.attn_q_norm.weight"
        kn_name = f"blk.{l}.attn_k_norm.weight"
        if qn_name in self._tensors_f32:
            q = _rms_norm(q, self._tensors_f32[qn_name], self.rms_eps)
        if kn_name in self._tensors_f32:
            k = _rms_norm(k, self._tensors_f32[kn_name], self.rms_eps)

        if graph_mode:
            q = _apply_rope_neox_indexed(q, self.cos_cache, self.sin_cache, self._pos_idx)
            k = _apply_rope_neox_indexed(k, self.cos_cache, self.sin_cache, self._pos_idx)
        else:
            q = _apply_rope_neox(q, self.cos_cache, self.sin_cache, start_pos)
            k = _apply_rope_neox(k, self.cos_cache, self.sin_cache, start_pos)

        q_t = q.transpose(1, 2)  # [1, H, S, D]
        k_t = k.transpose(1, 2)  # [1, H_kv, S, D]
        v_t = v.transpose(1, 2)

        self._ensure_kv_cache(l, k_t.dtype)
        if graph_mode:
            self._kv_k[l].index_copy_(2, self._pos_idx, k_t)
            self._kv_v[l].index_copy_(2, self._pos_idx, v_t)
            k_all = self._kv_k[l]
            v_all = self._kv_v[l]
            if self.n_kv_heads != self.n_heads:
                rep = self.n_heads // self.n_kv_heads
                k_all = k_all.repeat_interleave(rep, dim=1)
                v_all = v_all.repeat_interleave(rep, dim=1)
            attn_mask = (self._k_range <= self._pos_idx).view(1, 1, 1, -1)
            attn_out = F.scaled_dot_product_attention(q_t, k_all, v_all, attn_mask=attn_mask)
        else:
            self._kv_k[l][:, :, start_pos : start_pos + s, :] = k_t
            self._kv_v[l][:, :, start_pos : start_pos + s, :] = v_t
            end_pos = start_pos + s
            k_all = self._kv_k[l][:, :, :end_pos, :]
            v_all = self._kv_v[l][:, :, :end_pos, :]
            if self.n_kv_heads != self.n_heads:
                rep = self.n_heads // self.n_kv_heads
                k_all = k_all.repeat_interleave(rep, dim=1)
                v_all = v_all.repeat_interleave(rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q_t, k_all, v_all, is_causal=(s > 1))

        attn_out = attn_out.transpose(1, 2).reshape(s, self.n_heads * self.head_dim)
        return self._linears[f"blk.{l}.attn_output.weight"].forward(attn_out)

    def _forward_ffn(self, l: int, h: torch.Tensor) -> torch.Tensor:
        if f"blk.{l}.ffn_gate.weight" in self._linears:
            g = self._linears[f"blk.{l}.ffn_gate.weight"].forward(h)
            u = self._linears[f"blk.{l}.ffn_up.weight"].forward(h)
            act = F.silu(g.float()).to(h.dtype) * u
            return self._linears[f"blk.{l}.ffn_down.weight"].forward(act)

        # MoE layer
        router_w = self._tensors_f32[f"blk.{l}.ffn_gate_inp.weight"]  # [n_exp, H] or [H, n_exp]
        if router_w.shape[0] == self.hidden_size:
            logits = torch.matmul(h.float(), router_w)
        else:
            logits = torch.matmul(h.float(), router_w.t())
        probs = F.softmax(logits, dim=-1)
        if f"blk.{l}.exp_probs_b.bias" in self._tensors_f32:
            scores = probs + self._tensors_f32[f"blk.{l}.exp_probs_b.bias"]
        else:
            scores = probs

        topk = self.config.moe.num_experts_per_tok if self.config.moe else 2
        _, top_idx = torch.topk(scores, k=topk, dim=-1)
        top_w = torch.gather(probs, -1, top_idx)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-9)

        exp_inter = (
            self.config.moe.expert_intermediate_size
            if (self.config.moe and self.config.moe.expert_intermediate_size > 0)
            else self.config.intermediate_size
        )
        out = torch.zeros_like(h)
        for tok_i in range(h.shape[0]):
            x_tok = h[tok_i : tok_i + 1]
            acc = torch.zeros_like(x_tok)
            for k_i in range(topk):
                eid = int(top_idx[tok_i, k_i].item())
                wt = top_w[tok_i, k_i].to(h.dtype)
                g_lin, u_lin, d_lin = self._expert_cache.get_expert(
                    self.reader, l, eid, self.hidden_size, exp_inter
                )
                act = F.silu(g_lin.forward(x_tok).float()).to(h.dtype) * u_lin.forward(x_tok)
                acc = acc + wt * d_lin.forward(act)
            out[tok_i] = acc[0]

        if f"blk.{l}.ffn_gate_shexp.weight" in self._linears:
            gs = self._linears[f"blk.{l}.ffn_gate_shexp.weight"].forward(h)
            us = self._linears[f"blk.{l}.ffn_up_shexp.weight"].forward(h)
            acts = F.silu(gs.float()).to(h.dtype) * us
            out = out + self._linears[f"blk.{l}.ffn_down_shexp.weight"].forward(acts)
        return out

    def _run_layers(self, h: torch.Tensor, start_pos: int, graph_mode: bool = False) -> torch.Tensor:
        for l in range(self.n_layers):
            h_norm = _rms_norm(h, self._tensors_f32[f"blk.{l}.attn_norm.weight"], self.rms_eps)
            if f"blk.{l}.attn_q.weight" in self._linears and f"blk.{l}.ssm_a" not in self._tensors_f32:
                h = h + self._forward_attention(l, h_norm, start_pos, graph_mode=graph_mode)
            ffn_norm_name = f"blk.{l}.ffn_norm.weight"
            if ffn_norm_name in self._tensors_f32:
                h_ffn = _rms_norm(h, self._tensors_f32[ffn_norm_name], self.rms_eps)
                h = h + self._forward_ffn(l, h_ffn)
        last_h = _rms_norm(h[-1:], self._tensors_f32["output_norm.weight"], self.rms_eps)
        return self._linears["output.weight"].forward(last_h)[0]

    def _capture_decode_graph(self, sample_h: torch.Tensor) -> None:
        for l in range(self.n_layers):
            if f"blk.{l}.attn_q.weight" in self._linears and f"blk.{l}.ssm_a" not in self._tensors_f32:
                self._ensure_kv_cache(l, sample_h.dtype)
        self._static_h = sample_h.clone()
        # Warmup once before capture (preserve KV at pos 0 by using a temporary pos)
        saved_pos = int(self._pos_idx.item())
        self._pos_idx.fill_(self.max_cache_seq - 1)
        _ = self._run_layers(self._static_h, 0, graph_mode=True)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._static_logits = self._run_layers(self._static_h, 0, graph_mode=True)
        self._decode_graph = g
        self._pos_idx.fill_(saved_pos)

    @torch.inference_mode()
    def forward_logits(self, token_ids: list[int]) -> torch.Tensor:
        """Run a real forward pass for `token_ids` and return logits for the last token."""
        h = self._embed_tokens(token_ids)  # [S, H]
        start_pos = self._seq_pos
        self._seq_pos += len(token_ids)

        if (
            self.use_cuda_graph
            and not self._is_moe
            and len(token_ids) == 1
            and self._seq_pos <= self.max_cache_seq
        ):
            if self._decode_graph is None:
                self._capture_decode_graph(h)
            self._static_h.copy_(h)
            self._pos_idx.fill_(start_pos)
            self._decode_graph.replay()
            return self._static_logits.float().cpu()

        logits = self._run_layers(h, start_pos, graph_mode=False)
        return logits.float().cpu()
