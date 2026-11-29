"""
FireWeb Track 3: Custom CUDA Kernels via NVRTC + CUDA Driver API (nvcuda.dll).

Zero external compiler (nvcc/cl.exe) required. Compiles specialized PTX/CUDA kernels
at runtime using PyTorch's bundled nvrtc64_120_0.dll and launches them directly on
PyTorch's active CUDA stream (100% compatible with torch.cuda.CUDAGraph).

Kernels implemented:
1. fused_rope_kv_append:
   Fuses Rotary Position Embedding (RoPE) on Q & K, per-token-head min/max
   reduction, asymmetric INT4/INT8 quantization (or FP16 passthrough), and
   paged scatter into the KV-cache block pool in a single kernel launch.
2. flash_paged_gqa_decode:
   Split-K FlashDecoding kernel for Grouped-Query Attention (GQA) over paged
   INT4/INT8/FP16 KV-cache. Loads compressed KV once per GQA group, dequantizes
   in registers via FMA, and computes online softmax across splits.
3. flash_decode_reduce:
   Log-sum-exp reduction across Split-K partial accumulators into final output.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from typing import Dict, Tuple

import torch

# ---------------------------------------------------------------------------
# CUDA Driver API & NVRTC bindings (Windows / Linux compatible)
# ---------------------------------------------------------------------------

def _load_cuda_libs():
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.name == "nt":
        nvrtc_path = os.path.join(torch_lib, "nvrtc64_120_0.dll")
        if not os.path.exists(nvrtc_path):
            # Fallback search
            import glob
            candidates = glob.glob(os.path.join(torch_lib, "nvrtc64_*.dll"))
            if not candidates:
                raise RuntimeError(f"Could not find nvrtc64 DLL in {torch_lib}")
            nvrtc_path = candidates[0]
        nvrtc = ctypes.WinDLL(nvrtc_path)
        nvcuda = ctypes.WinDLL("nvcuda.dll")
    else:
        import glob
        candidates = glob.glob(os.path.join(torch_lib, "libnvrtc.so*"))
        nvrtc = ctypes.CDLL(candidates[0] if candidates else "libnvrtc.so")
        nvcuda = ctypes.CDLL("libcuda.so.1")
    return nvrtc, nvcuda


_NVRTC, _NVCUDA = _load_cuda_libs()

# NVRTC prototypes
_NVRTC.nvrtcCreateProgram.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
]
_NVRTC.nvrtcCompileProgram.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
]
_NVRTC.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
_NVRTC.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_NVRTC.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
_NVRTC.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_NVRTC.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

# Driver API prototypes
_NVCUDA.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
_NVCUDA.cuModuleGetFunction.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p,
]
_NVCUDA.cuLaunchKernel.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
]


def _check_nvrtc(res: int, prog=None):
    if res != 0:
        log_msg = ""
        if prog is not None:
            log_sz = ctypes.c_size_t()
            _NVRTC.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            if log_sz.value > 1:
                buf = ctypes.create_string_buffer(log_sz.value)
                _NVRTC.nvrtcGetProgramLog(prog, buf)
                log_msg = buf.value.decode("utf-8", errors="replace")
        raise RuntimeError(f"NVRTC error {res}:\n{log_msg}")


def _check_cu(res: int, ctx: str = ""):
    if res != 0:
        raise RuntimeError(f"CUDA Driver error {res} ({ctx})")


class CompiledModule:
    """Holds a compiled CUDA module and its kernel function handles."""

    def __init__(self, source: str, arch: str):
        prog = ctypes.c_void_p()
        _check_nvrtc(
            _NVRTC.nvrtcCreateProgram(
                ctypes.byref(prog), source.encode("utf-8"), b"fireweb_kern.cu", 0, None, None
            )
        )
        opts = [
            f"--gpu-architecture={arch}".encode("utf-8"),
            b"--use_fast_math",
        ]
        opts_arr = (ctypes.c_char_p * len(opts))(*opts)
        res = _NVRTC.nvrtcCompileProgram(prog, len(opts), opts_arr)
        _check_nvrtc(res, prog)

        ptx_sz = ctypes.c_size_t()
        _check_nvrtc(_NVRTC.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz)))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        _check_nvrtc(_NVRTC.nvrtcGetPTX(prog, ptx_buf))
        _NVRTC.nvrtcDestroyProgram(ctypes.byref(prog))

        self.module = ctypes.c_void_p()
        _check_cu(_NVCUDA.cuModuleLoadData(ctypes.byref(self.module), ptx_buf), "cuModuleLoadData")
        self._funcs: Dict[str, ctypes.c_void_p] = {}

    def get_function(self, name: str) -> ctypes.c_void_p:
        if name not in self._funcs:
            fn = ctypes.c_void_p()
            _check_cu(
                _NVCUDA.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("utf-8")),
                f"cuModuleGetFunction({name})",
            )
            self._funcs[name] = fn
        return self._funcs[name]

    def launch(
        self,
        name: str,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: list,
        shared_mem: int = 0,
        stream: int | None = None,
    ):
        fn = self.get_function(name)
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        arg_ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
        _check_cu(
            _NVCUDA.cuLaunchKernel(
                fn,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                shared_mem,
                ctypes.c_void_p(stream),
                arg_ptrs,
                None,
            ),
            f"cuLaunchKernel({name})",
        )


# ---------------------------------------------------------------------------
# CUDA C++ Kernel Source Template (Header-free for instant NVRTC compilation)
# ---------------------------------------------------------------------------

_CUDA_SOURCE_TEMPLATE = r"""
#define HEAD_DIM __HEAD_DIM__
#define HALF_D (HEAD_DIM / 2)
#define BLOCK_SIZE __BLOCK_SIZE__
#define KV_MODE __KV_MODE__  // 0=fp16, 1=int8, 2=int4
#define GQA_GROUP __GQA_GROUP__

__device__ __forceinline__ float half_to_float(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short float_to_half(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// Block-wide min/max reduction for HALF_D threads (32 or 64 threads)
__device__ __forceinline__ void block_minmax(float v_min, float v_max, float& out_min, float& out_max) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v_min = fminf(v_min, __shfl_xor_sync(0xffffffff, v_min, offset));
        v_max = fmaxf(v_max, __shfl_xor_sync(0xffffffff, v_max, offset));
    }
    if (HALF_D > 32) {
        __shared__ float s_min[2];
        __shared__ float s_max[2];
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        __syncthreads();
        if (lane == 0) {
            s_min[warp] = v_min;
            s_max[warp] = v_max;
        }
        __syncthreads();
        v_min = fminf(s_min[0], s_min[1]);
        v_max = fmaxf(s_max[0], s_max[1]);
    }
    out_min = v_min;
    out_max = v_max;
}

// Block-wide sum reduction for HALF_D threads (32 or 64 threads)
__device__ __forceinline__ float block_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    if (HALF_D > 32) {
        __shared__ float s_sum[2];
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        __syncthreads();
        if (lane == 0) s_sum[warp] = val;
        __syncthreads();
        val = s_sum[0] + s_sum[1];
    }
    return val;
}

/*
 * Kernel 1: fused_rope_kv_append
 *
 * Grid: (batch_size * seq_len, num_q_heads, 1)
 * Block: (HALF_D, 1, 1)
 *
 * Shapes:
 *   q: [B, S, num_q_heads, HEAD_DIM] (fp16, modified in-place with RoPE)
 *   k: [B, S, num_kv_heads, HEAD_DIM] (fp16, read-only)
 *   v: [B, S, num_kv_heads, HEAD_DIM] (fp16, read-only)
 *   cos_cache, sin_cache: [max_seq_len, HALF_D] (fp16)
 *   positions: [B] (int32) - starting position for each batch item (token t uses positions[b] + t)
 *   block_tables: [B, max_blocks] (int32)
 *   k_cache, v_cache:
 *     KV_MODE==0 (fp16): [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_DIM] (uint16)
 *     KV_MODE==1 (int8): [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_DIM] (uint8)
 *     KV_MODE==2 (int4): [num_blocks, BLOCK_SIZE, num_kv_heads, HALF_D] (uint8)
 *   k_scales, v_scales: [num_blocks, BLOCK_SIZE, num_kv_heads, 2] (fp16: [scale, min])
 */
extern "C" __global__ void fused_rope_kv_append(
    unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const unsigned short* __restrict__ cos_cache,
    const unsigned short* __restrict__ sin_cache,
    const int* __restrict__ positions,
    const int* __restrict__ block_tables,
    unsigned char* __restrict__ k_cache,
    unsigned char* __restrict__ v_cache,
    unsigned short* __restrict__ k_scales,
    unsigned short* __restrict__ v_scales,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int max_blocks
) {
    int bt = blockIdx.x;
    int b = bt / seq_len;
    int t = bt - b * seq_len;
    int h = blockIdx.y;
    int tid = threadIdx.x;

    int pos = positions[b] + t;
    float c = half_to_float(cos_cache[pos * HALF_D + tid]);
    float s = half_to_float(sin_cache[pos * HALF_D + tid]);

    // 1. Apply RoPE to Q in-place
    size_t q_base = ((size_t)bt * num_q_heads + h) * HEAD_DIM;
    float q0 = half_to_float(q[q_base + tid]);
    float q1 = half_to_float(q[q_base + tid + HALF_D]);
    q[q_base + tid]          = float_to_half(q0 * c - q1 * s);
    q[q_base + tid + HALF_D] = float_to_half(q1 * c + q0 * s);

    // 2. If h < num_kv_heads, apply RoPE to K, quantize K & V, scatter to paged cache
    if (h < num_kv_heads) {
        size_t kv_base = ((size_t)bt * num_kv_heads + h) * HEAD_DIM;
        float k0_raw = half_to_float(k[kv_base + tid]);
        float k1_raw = half_to_float(k[kv_base + tid + HALF_D]);
        float k0 = k0_raw * c - k1_raw * s;
        float k1 = k1_raw * c + k0_raw * s;

        float v0 = half_to_float(v[kv_base + tid]);
        float v1 = half_to_float(v[kv_base + tid + HALF_D]);

        int blk_idx = pos / BLOCK_SIZE;
        int blk_off = pos - blk_idx * BLOCK_SIZE;
        int phys_blk = block_tables[b * max_blocks + blk_idx];
        size_t cache_slot = ((size_t)phys_blk * BLOCK_SIZE + blk_off) * num_kv_heads + h;

        if (KV_MODE == 0) {
            unsigned short* kc16 = reinterpret_cast<unsigned short*>(k_cache);
            unsigned short* vc16 = reinterpret_cast<unsigned short*>(v_cache);
            kc16[cache_slot * HEAD_DIM + tid]          = float_to_half(k0);
            kc16[cache_slot * HEAD_DIM + tid + HALF_D] = float_to_half(k1);
            vc16[cache_slot * HEAD_DIM + tid]          = float_to_half(v0);
            vc16[cache_slot * HEAD_DIM + tid + HALF_D] = float_to_half(v1);
        } else {
            float qmax = (KV_MODE == 2) ? 15.0f : 255.0f;
            float k_min, k_max, v_min, v_max;
            block_minmax(fminf(k0, k1), fmaxf(k0, k1), k_min, k_max);
            block_minmax(fminf(v0, v1), fmaxf(v0, v1), v_min, v_max);

            float k_scale = fmaxf(k_max - k_min, 1e-6f) / qmax;
            float v_scale = fmaxf(v_max - v_min, 1e-6f) / qmax;
            float k_inv = 1.0f / k_scale;
            float v_inv = 1.0f / v_scale;

            if (tid == 0) {
                k_scales[cache_slot * 2 + 0] = float_to_half(k_scale);
                k_scales[cache_slot * 2 + 1] = float_to_half(k_min);
                v_scales[cache_slot * 2 + 0] = float_to_half(v_scale);
                v_scales[cache_slot * 2 + 1] = float_to_half(v_min);
            }

            int qk0 = __float2int_rn(fminf(fmaxf((k0 - k_min) * k_inv, 0.0f), qmax));
            int qk1 = __float2int_rn(fminf(fmaxf((k1 - k_min) * k_inv, 0.0f), qmax));
            int qv0 = __float2int_rn(fminf(fmaxf((v0 - v_min) * v_inv, 0.0f), qmax));
            int qv1 = __float2int_rn(fminf(fmaxf((v1 - v_min) * v_inv, 0.0f), qmax));

            if (KV_MODE == 1) {
                k_cache[cache_slot * HEAD_DIM + tid]          = (unsigned char)qk0;
                k_cache[cache_slot * HEAD_DIM + tid + HALF_D] = (unsigned char)qk1;
                v_cache[cache_slot * HEAD_DIM + tid]          = (unsigned char)qv0;
                v_cache[cache_slot * HEAD_DIM + tid + HALF_D] = (unsigned char)qv1;
            } else {
                // INT4 packed: low nibble = tid, high nibble = tid + HALF_D
                k_cache[cache_slot * HALF_D + tid] = (unsigned char)((qk1 << 4) | (qk0 & 0xF));
                v_cache[cache_slot * HALF_D + tid] = (unsigned char)((qv1 << 4) | (qv0 & 0xF));
            }
        }
    }
}

/*
 * Kernel 2: flash_paged_gqa_decode
 *
 * Split-K FlashDecoding over paged INT4/INT8/FP16 KV-cache.
 * Processes all GQA_GROUP query heads per KV head simultaneously in registers.
 *
 * Grid: (batch_size, num_kv_heads, num_splits)
 * Block: (HALF_D, 1, 1)
 *
 * Shapes:
 *   q: [B, num_q_heads, HEAD_DIM] (fp16)
 *   block_tables: [B, max_blocks] (int32)
 *   context_lens: [B] (int32)
 *   partial_out: [B, num_q_heads, num_splits, HEAD_DIM] (fp32)
 *   partial_ml:  [B, num_q_heads, num_splits, 2] (fp32: [m, l])
 */
extern "C" __global__ void flash_paged_gqa_decode(
    const unsigned short* __restrict__ q,
    const unsigned char* __restrict__ k_cache,
    const unsigned char* __restrict__ v_cache,
    const unsigned short* __restrict__ k_scales,
    const unsigned short* __restrict__ v_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    int num_kv_heads,
    int max_blocks,
    int num_splits,
    float inv_sqrt_d
) {
    int b = blockIdx.x;
    int kv_h = blockIdx.y;
    int split = blockIdx.z;
    int tid = threadIdx.x;

    int ctx_len = context_lens[b];
    int tokens_per_split = (ctx_len + num_splits - 1) / num_splits;
    int t_start = split * tokens_per_split;
    int t_end = min(t_start + tokens_per_split, ctx_len);

    int num_q_heads = num_kv_heads * GQA_GROUP;
    int q_h_base = kv_h * GQA_GROUP;

    if (t_start >= t_end) {
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            int qh = q_h_base + g;
            size_t out_idx = (((size_t)b * num_q_heads + qh) * num_splits + split) * HEAD_DIM;
            partial_out[out_idx + tid] = 0.0f;
            partial_out[out_idx + tid + HALF_D] = 0.0f;
            if (tid == 0) {
                size_t ml_idx = (((size_t)b * num_q_heads + qh) * num_splits + split) * 2;
                partial_ml[ml_idx + 0] = -1e30f;
                partial_ml[ml_idx + 1] = 0.0f;
            }
        }
        return;
    }

    // Load Q for all GQA_GROUP heads into registers
    float q0[GQA_GROUP];
    float q1[GQA_GROUP];
    float acc0[GQA_GROUP];
    float acc1[GQA_GROUP];
    float m_val[GQA_GROUP];
    float l_val[GQA_GROUP];

    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        size_t q_off = ((size_t)b * num_q_heads + (q_h_base + g)) * HEAD_DIM;
        q0[g] = half_to_float(q[q_off + tid]);
        q1[g] = half_to_float(q[q_off + tid + HALF_D]);
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
        m_val[g] = -1e30f;
        l_val[g] = 0.0f;
    }

    const int* bt_row = block_tables + b * max_blocks;

    for (int t = t_start; t < t_end; ++t) {
        int blk_idx = t / BLOCK_SIZE;
        int blk_off = t - blk_idx * BLOCK_SIZE;
        int phys_blk = bt_row[blk_idx];
        size_t cache_slot = ((size_t)phys_blk * BLOCK_SIZE + blk_off) * num_kv_heads + kv_h;

        float fk0, fk1, fv0, fv1;
        if (KV_MODE == 0) {
            const unsigned short* kc16 = reinterpret_cast<const unsigned short*>(k_cache);
            const unsigned short* vc16 = reinterpret_cast<const unsigned short*>(v_cache);
            fk0 = half_to_float(kc16[cache_slot * HEAD_DIM + tid]);
            fk1 = half_to_float(kc16[cache_slot * HEAD_DIM + tid + HALF_D]);
            fv0 = half_to_float(vc16[cache_slot * HEAD_DIM + tid]);
            fv1 = half_to_float(vc16[cache_slot * HEAD_DIM + tid + HALF_D]);
        } else {
            float k_sc = half_to_float(k_scales[cache_slot * 2 + 0]);
            float k_mn = half_to_float(k_scales[cache_slot * 2 + 1]);
            float v_sc = half_to_float(v_scales[cache_slot * 2 + 0]);
            float v_mn = half_to_float(v_scales[cache_slot * 2 + 1]);

            if (KV_MODE == 1) {
                float qk0 = (float)k_cache[cache_slot * HEAD_DIM + tid];
                float qk1 = (float)k_cache[cache_slot * HEAD_DIM + tid + HALF_D];
                float qv0 = (float)v_cache[cache_slot * HEAD_DIM + tid];
                float qv1 = (float)v_cache[cache_slot * HEAD_DIM + tid + HALF_D];
                fk0 = __fmaf_rn(qk0, k_sc, k_mn);
                fk1 = __fmaf_rn(qk1, k_sc, k_mn);
                fv0 = __fmaf_rn(qv0, v_sc, v_mn);
                fv1 = __fmaf_rn(qv1, v_sc, v_mn);
            } else {
                unsigned char pk = k_cache[cache_slot * HALF_D + tid];
                unsigned char pv = v_cache[cache_slot * HALF_D + tid];
                fk0 = __fmaf_rn((float)(pk & 0x0F), k_sc, k_mn);
                fk1 = __fmaf_rn((float)(pk >> 4),   k_sc, k_mn);
                fv0 = __fmaf_rn((float)(pv & 0x0F), v_sc, v_mn);
                fv1 = __fmaf_rn((float)(pv >> 4),   v_sc, v_mn);
            }
        }

        // Compute QK^T and online softmax for all GQA heads in this group
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            float partial_dot = q0[g] * fk0 + q1[g] * fk1;
            float score = block_sum(partial_dot) * inv_sqrt_d;

            float m_new = fmaxf(m_val[g], score);
            float alpha = __expf(m_val[g] - m_new);
            float p = __expf(score - m_new);
            l_val[g] = __fmaf_rn(l_val[g], alpha, p);
            acc0[g]  = __fmaf_rn(acc0[g], alpha, p * fv0);
            acc1[g]  = __fmaf_rn(acc1[g], alpha, p * fv1);
            m_val[g] = m_new;
        }
    }

    // Write partial accumulators & (m, l)
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        int qh = q_h_base + g;
        size_t out_idx = (((size_t)b * num_q_heads + qh) * num_splits + split) * HEAD_DIM;
        partial_out[out_idx + tid]          = acc0[g];
        partial_out[out_idx + tid + HALF_D] = acc1[g];
        if (tid == 0) {
            size_t ml_idx = (((size_t)b * num_q_heads + qh) * num_splits + split) * 2;
            partial_ml[ml_idx + 0] = m_val[g];
            partial_ml[ml_idx + 1] = l_val[g];
        }
    }
}

/*
 * Kernel 3: flash_decode_reduce
 *
 * Grid: (batch_size, num_q_heads, 1)
 * Block: (HALF_D, 1, 1)
 *
 * Reduces partial_out [B, H_q, num_splits, HEAD_DIM] and partial_ml [B, H_q, num_splits, 2]
 * into out [B, H_q, HEAD_DIM] (fp16).
 */
extern "C" __global__ void flash_decode_reduce(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    unsigned short* __restrict__ out,
    int num_q_heads,
    int num_splits
) {
    int b = blockIdx.x;
    int qh = blockIdx.y;
    int tid = threadIdx.x;

    size_t head_base = (size_t)b * num_q_heads + qh;
    const float* ml_ptr = partial_ml + head_base * num_splits * 2;

    float m_global = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        m_global = fmaxf(m_global, ml_ptr[s * 2 + 0]);
    }

    float l_global = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const float* out_ptr = partial_out + head_base * num_splits * HEAD_DIM;

    for (int s = 0; s < num_splits; ++s) {
        float m_s = ml_ptr[s * 2 + 0];
        float l_s = ml_ptr[s * 2 + 1];
        if (l_s > 0.0f) {
            float w = __expf(m_s - m_global);
            l_global += l_s * w;
            acc0 += out_ptr[s * HEAD_DIM + tid] * w;
            acc1 += out_ptr[s * HEAD_DIM + tid + HALF_D] * w;
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    size_t dst_off = head_base * HEAD_DIM;
    out[dst_off + tid]          = float_to_half(acc0 * inv_l);
    out[dst_off + tid + HALF_D] = float_to_half(acc1 * inv_l);
}
"""

_MODULE_CACHE: Dict[Tuple[int, int, int, int, str], CompiledModule] = {}

KV_MODE_MAP = {
    "fp16": 0,
    "int8": 1,
    "int4": 2,
}


def get_sm_arch() -> str:
    major, minor = torch.cuda.get_device_capability(0)
    return f"compute_{major}{minor}"


def get_compiled_module(
    head_dim: int,
    block_size: int,
    kv_dtype: str,
    gqa_group: int,
) -> CompiledModule:
    if head_dim not in (64, 128):
        raise ValueError(f"Unsupported head_dim={head_dim}; expected 64 or 128")
    if kv_dtype not in KV_MODE_MAP:
        raise ValueError(f"Unsupported kv_dtype={kv_dtype}; expected {list(KV_MODE_MAP)}")
    arch = get_sm_arch()
    key = (head_dim, block_size, KV_MODE_MAP[kv_dtype], gqa_group, arch)
    if key not in _MODULE_CACHE:
        src = (
            _CUDA_SOURCE_TEMPLATE
            .replace("__HEAD_DIM__", str(head_dim))
            .replace("__BLOCK_SIZE__", str(block_size))
            .replace("__KV_MODE__", str(KV_MODE_MAP[kv_dtype]))
            .replace("__GQA_GROUP__", str(gqa_group))
        )
        _MODULE_CACHE[key] = CompiledModule(src, arch)
    return _MODULE_CACHE[key]


def launch_fused_rope_kv_append(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    block_tables: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_size: int,
    kv_dtype: str,
    gqa_group: int,
) -> None:
    """Launch fused RoPE + Quantize + Paged KV scatter kernel."""
    B, S, H_q, D = q.shape
    H_kv = k.shape[2]
    max_blocks = block_tables.shape[1]
    mod = get_compiled_module(D, block_size, kv_dtype, gqa_group)

    args = [
        ctypes.c_uint64(q.data_ptr()),
        ctypes.c_uint64(k.data_ptr()),
        ctypes.c_uint64(v.data_ptr()),
        ctypes.c_uint64(cos_cache.data_ptr()),
        ctypes.c_uint64(sin_cache.data_ptr()),
        ctypes.c_uint64(positions.data_ptr()),
        ctypes.c_uint64(block_tables.data_ptr()),
        ctypes.c_uint64(k_cache.data_ptr()),
        ctypes.c_uint64(v_cache.data_ptr()),
        ctypes.c_uint64(k_scales.data_ptr()),
        ctypes.c_uint64(v_scales.data_ptr()),
        ctypes.c_int32(S),
        ctypes.c_int32(H_q),
        ctypes.c_int32(H_kv),
        ctypes.c_int32(max_blocks),
    ]
    mod.launch(
        "fused_rope_kv_append",
        grid=(B * S, H_q, 1),
        block=(D // 2, 1, 1),
        args=args,
    )


def launch_flash_paged_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    partial_out: torch.Tensor,
    partial_ml: torch.Tensor,
    out: torch.Tensor,
    block_size: int,
    kv_dtype: str,
    gqa_group: int,
    num_splits: int,
    inv_sqrt_d: float,
) -> None:
    """Launch Split-K FlashDecoding + LSE reduction over paged quantized KV-cache."""
    B, H_q, D = q.shape
    H_kv = H_q // gqa_group
    max_blocks = block_tables.shape[1]
    mod = get_compiled_module(D, block_size, kv_dtype, gqa_group)

    args_decode = [
        ctypes.c_uint64(q.data_ptr()),
        ctypes.c_uint64(k_cache.data_ptr()),
        ctypes.c_uint64(v_cache.data_ptr()),
        ctypes.c_uint64(k_scales.data_ptr()),
        ctypes.c_uint64(v_scales.data_ptr()),
        ctypes.c_uint64(block_tables.data_ptr()),
        ctypes.c_uint64(context_lens.data_ptr()),
        ctypes.c_uint64(partial_out.data_ptr()),
        ctypes.c_uint64(partial_ml.data_ptr()),
        ctypes.c_int32(H_kv),
        ctypes.c_int32(max_blocks),
        ctypes.c_int32(num_splits),
        ctypes.c_float(inv_sqrt_d),
    ]
    mod.launch(
        "flash_paged_gqa_decode",
        grid=(B, H_kv, num_splits),
        block=(D // 2, 1, 1),
        args=args_decode,
    )

    args_reduce = [
        ctypes.c_uint64(partial_out.data_ptr()),
        ctypes.c_uint64(partial_ml.data_ptr()),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_int32(H_q),
        ctypes.c_int32(num_splits),
    ]
    mod.launch(
        "flash_decode_reduce",
        grid=(B, H_q, 1),
        block=(D // 2, 1, 1),
        args=args_reduce,
    )
