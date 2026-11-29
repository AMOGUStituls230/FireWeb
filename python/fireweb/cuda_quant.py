"""Fused NVRTC CUDA kernels & PyTorch dequantizers for GGUF/FWB Q4_K, Q6_K, and Q8_0."""

from __future__ import annotations

import ctypes
import glob
import os
from typing import Any

import torch

_CUDA_QUANT_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned short half_t;

__device__ __forceinline__ float fp16_bits_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return __uint_as_float(f);
}

__device__ __forceinline__ uint16_t float_to_fp16_bits(float val) {
    uint32_t f = __float_as_uint(val);
    uint16_t sign = (uint16_t)((f >> 16) & 0x8000u);
    int32_t exp = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        return sign;
    } else if (exp >= 31) {
        return sign | 0x7C00u;
    }
    return sign | (uint16_t)(exp << 10) | (uint16_t)(mant >> 13);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// 1 warp (32 threads) per output row.
// Vectorized Q4_K GEMV: each lane loads ONE coalesced u32 (4 packed bytes = 8
// weights) from the 128B qs region and two float4 activations. Requires x as
// float32 (caller passes x.float()); y stays fp16.
extern "C" __global__ void q4_k_gemv_f32x(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    half_t* __restrict__ y,
    int out_features,
    int in_features
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_features) return;

    int nb = in_features >> 8; // in_features / 256
    const uint8_t* row = W + (size_t)warp_id * (size_t)nb * 144;
    float acc = 0.0f;
    const int j = lane >> 3;  // q-group 0..3
    const int t = lane & 7;   // byte position within the 32B group

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * 144;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint16_t dmin_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        float d = fp16_bits_to_float(d_bits);
        float dmin = fp16_bits_to_float(dmin_bits);
        const uint8_t* scales = blk + 4;

        // Sub-blocks covered by this lane: sb_lo = 2j (lo nibbles), sb_hi = 2j+1.
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * j, scales, sc1, m1);
        get_scale_min_k4(2 * j + 1, scales, sc2, m2);
        const float s1 = d * (float)sc1;
        const float s2 = d * (float)sc2;
        const float mn1 = dmin * (float)m1;
        const float mn2 = dmin * (float)m2;

        // One coalesced 128B load across the warp: bytes qs[lane*4 .. lane*4+3].
        uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);

        // x elements: lo -> j*64+4t+k, hi -> j*64+32+4t+k  (k = byte index 0..3)
        const float* xb = x + ((size_t)b << 8) + j * 64 + t * 4;
        float4 xl = __ldg(reinterpret_cast<const float4*>(xb));
        float4 xh = __ldg(reinterpret_cast<const float4*>(xb + 32));
        const float* xl_f = reinterpret_cast<const float*>(&xl);
        const float* xh_f = reinterpret_cast<const float*>(&xh);

        float sx1 = 0.f, sx2 = 0.f, sm1 = 0.f, sm2 = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t byte = (packed >> (8 * k)) & 0xFFu;
            sx1 += (float)(byte & 0x0Fu) * xl_f[k];
            sx2 += (float)(byte >> 4) * xh_f[k];
            sm1 += xl_f[k];
            sm2 += xh_f[k];
        }
        acc += s1 * sx1 - mn1 * sm1 + s2 * sx2 - mn2 * sm2;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[warp_id] = float_to_fp16_bits(acc);
    }
}

extern "C" __global__ void q6_k_gemv_f16(
    const uint8_t* __restrict__ W,
    const half_t* __restrict__ x,
    half_t* __restrict__ y,
    int out_features,
    int in_features
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_features) return;

    int nb = in_features >> 8;
    const uint8_t* row = W + (size_t)warp_id * (size_t)nb * 210;
    float acc = 0.0f;
    int is = lane >> 4; // 0 or 1

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t d_bits = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
        float d = fp16_bits_to_float(d_bits);
        int x_base = b << 8;

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql_n = ql + n * 64;
            const uint8_t* qh_n = qh + n * 32;
            const int8_t* sc_n = sc + n * 8;
            int xb = x_base + n * 128;

            uint8_t ql0 = ql_n[lane];
            uint8_t ql32 = ql_n[lane + 32];
            uint8_t qh0 = qh_n[lane];

            int q1 = (int)((ql0 & 0x0F) | (((qh0 >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql32 & 0x0F) | (((qh0 >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql32 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32;

            float x1 = fp16_bits_to_float(x[xb + lane]);
            float x2 = fp16_bits_to_float(x[xb + lane + 32]);
            float x3 = fp16_bits_to_float(x[xb + lane + 64]);
            float x4 = fp16_bits_to_float(x[xb + lane + 96]);

            acc += d * (
                (float)sc_n[is + 0] * (float)q1 * x1 +
                (float)sc_n[is + 2] * (float)q2 * x2 +
                (float)sc_n[is + 4] * (float)q3 * x3 +
                (float)sc_n[is + 6] * (float)q4 * x4
            );
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[warp_id] = float_to_fp16_bits(acc);
    }
}

extern "C" __global__ void q8_0_gemv_f16(
    const uint8_t* __restrict__ W,
    const half_t* __restrict__ x,
    half_t* __restrict__ y,
    int out_features,
    int in_features
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_features) return;

    int nb = in_features >> 5; // in_features / 32
    const uint8_t* row = W + (size_t)warp_id * (size_t)nb * 34;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = fp16_bits_to_float(d_bits);
        int8_t q = (int8_t)blk[2 + lane];
        float xv = fp16_bits_to_float(x[(b << 5) + lane]);
        acc += d * (float)q * xv;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[warp_id] = float_to_fp16_bits(acc);
    }
}

// Dequantize Q4_K -> FP16 (32 threads per block of 256)
extern "C" __global__ void dequant_q4_k_f16(
    const uint8_t* __restrict__ W,
    half_t* __restrict__ out,
    int total_blocks
) {
    int blk_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (blk_id >= total_blocks) return;

    const uint8_t* blk = W + (size_t)blk_id * 144;
    uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    uint16_t dmin_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
    float d = fp16_bits_to_float(d_bits);
    float dmin = fp16_bits_to_float(dmin_bits);
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    half_t* dst = out + (size_t)blk_id * 256;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * j, scales, sc1, m1);
        get_scale_min_k4(2 * j + 1, scales, sc2, m2);
        uint8_t qbyte = qs[j * 32 + lane];
        dst[j * 64 + lane] = float_to_fp16_bits(d * (float)sc1 * (float)(qbyte & 0x0F) - dmin * (float)m1);
        dst[j * 64 + 32 + lane] = float_to_fp16_bits(d * (float)sc2 * (float)(qbyte >> 4) - dmin * (float)m2);
    }
}

extern "C" __global__ void dequant_q6_k_f16(
    const uint8_t* __restrict__ W,
    half_t* __restrict__ out,
    int total_blocks
) {
    int blk_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (blk_id >= total_blocks) return;

    const uint8_t* blk = W + (size_t)blk_id * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    uint16_t d_bits = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
    float d = fp16_bits_to_float(d_bits);
    half_t* dst = out + (size_t)blk_id * 256;
    int is = lane >> 4;

    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql_n = ql + n * 64;
        const uint8_t* qh_n = qh + n * 32;
        const int8_t* sc_n = sc + n * 8;
        half_t* dst_n = dst + n * 128;

        uint8_t ql0 = ql_n[lane];
        uint8_t ql32 = ql_n[lane + 32];
        uint8_t qh0 = qh_n[lane];

        int q1 = (int)((ql0 & 0x0F) | (((qh0 >> 0) & 3) << 4)) - 32;
        int q2 = (int)((ql32 & 0x0F) | (((qh0 >> 2) & 3) << 4)) - 32;
        int q3 = (int)((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32;
        int q4 = (int)((ql32 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32;

        dst_n[lane] = float_to_fp16_bits(d * (float)sc_n[is + 0] * (float)q1);
        dst_n[lane + 32] = float_to_fp16_bits(d * (float)sc_n[is + 2] * (float)q2);
        dst_n[lane + 64] = float_to_fp16_bits(d * (float)sc_n[is + 4] * (float)q3);
        dst_n[lane + 96] = float_to_fp16_bits(d * (float)sc_n[is + 6] * (float)q4);
    }
}

extern "C" __global__ void dequant_q8_0_f16(
    const uint8_t* __restrict__ W,
    half_t* __restrict__ out,
    int total_blocks
) {
    int blk_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (blk_id >= total_blocks) return;

    const uint8_t* blk = W + (size_t)blk_id * 34;
    uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    float d = fp16_bits_to_float(d_bits);
    int8_t q = (int8_t)blk[2 + lane];
    out[(size_t)blk_id * 32 + lane] = float_to_fp16_bits(d * (float)q);
}
"""


class _QuantKernelModule:
    def __init__(self) -> None:
        self._mod: Any = None

    def _ensure_compiled(self) -> None:
        if self._mod is not None:
            return
        from .flash.cuda_kernels import CompiledModule, get_sm_arch

        self._mod = CompiledModule(_CUDA_QUANT_SRC, get_sm_arch())

    def gemv(self, dtype_name: str, w_u8: torch.Tensor, x_f16: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
        self._ensure_compiled()
        fn_map = {
            "Q4_K": "q4_k_gemv_f32x",
            "Q6_K": "q6_k_gemv_f16",
            "Q8_0": "q8_0_gemv_f16",
        }
        y = torch.empty((out_features,), dtype=torch.float16, device=x_f16.device)
        threads = 128
        warps_per_blk = 4
        grid_x = (out_features + warps_per_blk - 1) // warps_per_blk
        args = [
            ctypes.c_uint64(w_u8.data_ptr()),
            ctypes.c_uint64(x_f16.data_ptr()),
            ctypes.c_uint64(y.data_ptr()),
            ctypes.c_int32(out_features),
            ctypes.c_int32(in_features),
        ]
        self._mod.launch(fn_map[dtype_name], (grid_x, 1, 1), (threads, 1, 1), args)
        return y

    def dequant(self, dtype_name: str, w_u8: torch.Tensor, numel: int, out: torch.Tensor | None = None) -> torch.Tensor:
        self._ensure_compiled()
        fn_map = {
            "Q4_K": ("dequant_q4_k_f16", 256),
            "Q6_K": ("dequant_q6_k_f16", 256),
            "Q8_0": ("dequant_q8_0_f16", 32),
        }
        fn_name, blk_elems = fn_map[dtype_name]
        total_blocks = numel // blk_elems
        if out is None:
            out = torch.empty((numel,), dtype=torch.float16, device=w_u8.device)
        threads = 128
        warps_per_blk = 4
        grid_x = (total_blocks + warps_per_blk - 1) // warps_per_blk
        args = [
            ctypes.c_uint64(w_u8.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int32(total_blocks),
        ]
        self._mod.launch(fn_name, (grid_x, 1, 1), (threads, 1, 1), args)
        return out


_QUANT_MOD = _QuantKernelModule()


def cuda_quant_gemv(dtype_name: str, w_u8: torch.Tensor, x_f16: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    return _QUANT_MOD.gemv(dtype_name, w_u8, x_f16, out_features, in_features)


def cuda_quant_dequant(dtype_name: str, w_u8: torch.Tensor, numel: int, out: torch.Tensor | None = None) -> torch.Tensor:
    return _QUANT_MOD.dequant(dtype_name, w_u8, numel, out=out)
