"""
Correctness and numerical accuracy tests for FireWeb Track 3 (kern-flash).
"""

import math
import torch
import torch.nn.functional as F

from fireweb.flash.attention import CUDAGraphDecodeRunner, FireWebAttention, build_rope_cache
from fireweb.flash.paged_kv_cache import KVCacheConfig, PagedQuantizedKVCache


def apply_rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Reference half-rotated RoPE. x: [B, S, H, D], positions: [B]."""
    B, S, H, D = x.shape
    pos_ids = positions.unsqueeze(1) + torch.arange(S, device=x.device, dtype=torch.int32).unsqueeze(0)
    c = cos[pos_ids].unsqueeze(2).float()  # [B, S, 1, D/2]
    s = sin[pos_ids].unsqueeze(2).float()
    xf = x.float()
    x0, x1 = xf[..., : D // 2], xf[..., D // 2 :]
    out = torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)
    return out.to(torch.float16)


def reference_gqa_decode(
    q: torch.Tensor,  # [B, 1, H_q, D]
    k_hist: torch.Tensor,  # [B, ctx_len, H_kv, D]
    v_hist: torch.Tensor,  # [B, ctx_len, H_kv, D]
    context_lens: list[int],
) -> torch.Tensor:
    B, _, H_q, D = q.shape
    H_kv = k_hist.shape[2]
    gqa = H_q // H_kv
    outs = []
    for b in range(B):
        cl = context_lens[b]
        qb = q[b, 0].float()  # [H_q, D]
        kb = k_hist[b, :cl].float().repeat_interleave(gqa, dim=1)  # [cl, H_q, D]
        vb = v_hist[b, :cl].float().repeat_interleave(gqa, dim=1)  # [cl, H_q, D]
        scores = torch.einsum("hd,thd->ht", qb, kb) / math.sqrt(D)
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("ht,thd->hd", probs, vb)
        outs.append(out.to(torch.float16))
    return torch.stack(outs, dim=0)


def test_prefill_and_decode_accuracy(kv_dtype: str, head_dim: int = 128):
    torch.manual_seed(42)
    B = 2
    H_q = 32
    H_kv = 8
    prompt_lens = [37, 53]  # non-multiples of block_size=16
    max_prompt = max(prompt_lens)
    decode_steps = 5

    cfg = KVCacheConfig(
        num_layers=1,
        num_kv_heads=H_kv,
        head_dim=head_dim,
        block_size=16,
        max_num_blocks=64,
        max_batch_size=B,
        max_seq_len=256,
        kv_dtype=kv_dtype,
    )
    kv_cache = PagedQuantizedKVCache(cfg)
    cos_c, sin_c = build_rope_cache(256, head_dim)
    attn = FireWebAttention(H_q, H_kv, head_dim, kv_cache, cos_c, sin_c, num_splits=8, max_batch_size=B)

    # Test with uniform prompt length first for batched prefill, then variable decode
    S = 45
    q_p = torch.randn((B, S, H_q, head_dim), dtype=torch.float16, device="cuda") * 0.5
    k_p = torch.randn((B, S, H_kv, head_dim), dtype=torch.float16, device="cuda") * 0.5
    v_p = torch.randn((B, S, H_kv, head_dim), dtype=torch.float16, device="cuda") * 0.5

    kv_cache.set_sequence_lengths([S, S])
    pos0 = torch.zeros((B,), dtype=torch.int32, device="cuda")

    q_p_ref = apply_rope_ref(q_p.clone(), cos_c, sin_c, pos0)
    k_p_ref = apply_rope_ref(k_p.clone(), cos_c, sin_c, pos0)
    v_p_ref = v_p.clone()

    out_prefill = attn.prefill(0, q_p.clone(), k_p, v_p, pos0)
    ref_prefill = F.scaled_dot_product_attention(
        q_p_ref.transpose(1, 2),
        k_p_ref.transpose(1, 2),
        v_p_ref.transpose(1, 2),
        is_causal=True,
        enable_gqa=True,
    ).transpose(1, 2)

    prefill_err = (out_prefill - ref_prefill).abs().max().item()
    assert prefill_err < 5e-3, f"Prefill max err too high: {prefill_err}"

    # Build reference KV history
    k_hist = k_p_ref
    v_hist = v_p_ref

    for step in range(decode_steps):
        cur_pos = S + step
        new_ctx = cur_pos + 1
        kv_cache.set_sequence_lengths([new_ctx, new_ctx])
        pos_t = torch.full((B,), cur_pos, dtype=torch.int32, device="cuda")
        ctx_t = torch.full((B,), new_ctx, dtype=torch.int32, device="cuda")

        q_d = torch.randn((B, 1, H_q, head_dim), dtype=torch.float16, device="cuda") * 0.5
        k_d = torch.randn((B, 1, H_kv, head_dim), dtype=torch.float16, device="cuda") * 0.5
        v_d = torch.randn((B, 1, H_kv, head_dim), dtype=torch.float16, device="cuda") * 0.5

        q_d_ref = apply_rope_ref(q_d.clone(), cos_c, sin_c, pos_t)
        k_d_ref = apply_rope_ref(k_d.clone(), cos_c, sin_c, pos_t)
        k_hist = torch.cat([k_hist, k_d_ref], dim=1)
        v_hist = torch.cat([v_hist, v_d], dim=1)

        out_dec = attn.decode_step_kernels(0, q_d.clone(), k_d, v_d, pos_t, ctx_t)
        ref_dec = reference_gqa_decode(q_d_ref, k_hist, v_hist, [new_ctx, new_ctx])

        cos_sim = F.cosine_similarity(
            out_dec.flatten().float(), ref_dec.flatten().float(), dim=0
        ).item()
        max_err = (out_dec - ref_dec).abs().max().item()

        if kv_dtype == "fp16":
            assert max_err < 5e-3 and cos_sim > 0.9999, f"fp16 err={max_err}, cos={cos_sim}"
        elif kv_dtype == "int8":
            assert cos_sim > 0.999, f"int8 cos={cos_sim}"
        else:  # int4
            assert cos_sim > 0.99, f"int4 cos={cos_sim}"

    print(f"[PASS] kv_dtype={kv_dtype:4s} head_dim={head_dim} | prefill_err={prefill_err:.5f} | last_decode_cos={cos_sim:.6f} max_err={max_err:.5f}")


def test_cuda_graph_runner():
    torch.manual_seed(7)
    B = 1
    H_q, H_kv, D = 32, 8, 128
    cfg = KVCacheConfig(
        num_layers=2, num_kv_heads=H_kv, head_dim=D, block_size=16,
        max_num_blocks=64, max_batch_size=B, max_seq_len=256, kv_dtype="int4"
    )
    kv_cache = PagedQuantizedKVCache(cfg)
    cos_c, sin_c = build_rope_cache(256, D)
    attn = FireWebAttention(H_q, H_kv, D, kv_cache, cos_c, sin_c, num_splits=8, max_batch_size=B)

    kv_cache.set_sequence_lengths([64])
    # Prefill positions 0..62 for both layers
    qp = torch.randn((B, 63, H_q, D), dtype=torch.float16, device="cuda") * 0.5
    kp = torch.randn((B, 63, H_kv, D), dtype=torch.float16, device="cuda") * 0.5
    vp = torch.randn((B, 63, H_kv, D), dtype=torch.float16, device="cuda") * 0.5
    pos0 = torch.zeros((B,), dtype=torch.int32, device="cuda")
    attn.prefill(0, qp.clone(), kp, vp, pos0)

    runner = CUDAGraphDecodeRunner(attn, batch_size=B, num_layers=1)

    q = torch.randn((B, 1, H_q, D), dtype=torch.float16, device="cuda") * 0.5
    k = torch.randn((B, 1, H_kv, D), dtype=torch.float16, device="cuda") * 0.5
    v = torch.randn((B, 1, H_kv, D), dtype=torch.float16, device="cuda") * 0.5
    pos = torch.tensor([63], dtype=torch.int32, device="cuda")
    ctx = torch.tensor([64], dtype=torch.int32, device="cuda")

    out_graph = runner.replay(q, k, v, pos, ctx).clone()
    out_eager = attn.decode_step_kernels(0, q.clone(), k, v, pos, ctx).clone()
    diff = (out_graph - out_eager).abs().max().item()
    assert diff < 1e-3, f"CUDA Graph mismatch: {diff}"
    print(f"[PASS] CUDAGraphDecodeRunner replay matches eager (max_diff={diff:.6f})")


if __name__ == "__main__":
    for dt in ("fp16", "int8", "int4"):
        test_prefill_and_decode_accuracy(dt, head_dim=128)
    test_prefill_and_decode_accuracy("int4", head_dim=64)
    test_cuda_graph_runner()
    print("ALL TESTS PASSED!")
