# `kern-rust-cuda` — Zero-Dependency Rust + `nvcuda.dll` + `sm_86` PTX Inference Runtime

**Track 3: Compute Kernels & Runtime (FireWeb Competition)**

## Overview

`kern-rust-cuda` is a **pure-Rust, zero-dependency** GPU inference runtime and custom CUDA PTX kernel suite built specifically for **Windows + NVIDIA RTX 3050 (Ampere `sm_86`, 8 GB VRAM, 224 GB/s GDDR6)** without requiring `nvcc`, the CUDA Toolkit, or MSVC `cl.exe`.

It dynamically loads `nvcuda.dll` via `kernel32.dll` (`LoadLibraryA` / `GetProcAddress`), JIT-compiles hand-crafted `sm_86` PTX kernels directly to SASS in **~3.7 ms** via `cuModuleLoadDataEx`, and executes a complete quantized Transformer + Mixture-of-Experts (MoE) forward pass with **CUDA Graph** capture/replay and **pinned-memory async PCIe DMA**.

---

## Files

- [`Cargo.toml`](Cargo.toml) — Zero external crate dependencies; compiles with `cargo build --release` in ~5s.
- [`src/cuda.rs`](src/cuda.rs) — Safe Rust wrapper over `nvcuda.dll` (context, non-blocking streams, CUDA events, device/pinned-host memory, PTX JIT module loader, kernel launch, CUDA Graph capture & replay).
- [`src/ptx.rs`](src/ptx.rs) — 11 hand-crafted `sm_86` PTX compute kernels.
- [`src/quant.rs`](src/quant.rs) — Pure-Rust `f16` conversion, `Q4_0`, `Q8_0`, and FireWeb `.fwb` GPU-coalesced `Q4_FWB` quantization/dequantization.
- [`src/model.rs`](src/model.rs) — Full multi-layer Transformer & MoE forward-pass engine (`TransformerEngine`) with KV-cache and CUDA Graph capture.
- [`src/main.rs`](src/main.rs) — Numerical correctness suite (GPU vs CPU FP32 reference), kernel microbenchmarks, PCIe DMA benchmark, and end-to-end tok/s benchmarks.

---

## Kernel Design & Optimizations (`src/ptx.rs`)

1. **FireWeb `.fwb` GPU-Coalesced Q4 Superblock GEMV (`quant_gemv_q4_fwb`)**
   - **Problem**: Naive GGUF `Q4_0` (18 bytes/32 weights) forces 32 warp lanes to stride by 18 bytes, causing uncoalesced cacheline splits and ~7–9% memory bandwidth utilization (~16–19 GB/s).
   - **Solution (`Q4_FWB`, 4.5 bpw)**: Repack 256 weights into a **144-byte GPU-coalesced superblock**:
     - `[0..16)`: 8 × `f16` scales (one per 32-weight sub-block), loaded by lanes `0..7` and broadcast to all 32 lanes via `shfl.sync.idx.b32`.
     - `[16..144)`: 32 × `u32` packed 4-bit nibbles (8 weights per lane), read in **one coalesced 128-byte `ld.global.u32` warp transaction**.
     - Input activations `x` are loaded via two 128-bit `ld.global.v4.f32` transactions per lane, unpacked with `bfe.u32` + `fma.rn.f32`, and reduced via `shfl.sync.bfly.b32`.
   - **Result**: Reaches **175.92 GB/s (78.5% of RTX 3050's 224 GB/s theoretical peak)** and **623.32 GFLOP/s** on `4096×4096` GEMV — **~9× faster** than naive `Q4_0`.

2. **GGUF-Compatible Quantized GEMV (`quant_gemv_q4_0`, `quant_gemv_q8_0`)**
   - 4 warps/block, 1 warp/row, hardware `cvt.f32.f16` scale decoding and `bfe.s32` sign-extension for `Q8_0`.

3. **Fused RMSNorm (`rmsnorm_f32`)**
   - Single-pass warp-shuffle (`shfl.sync.bfly.b32`) + 8-warp shared-memory reduction, avoiding deadlock on `sm_86` independent thread scheduling by keeping all 32 lanes of warp 0 active during final reduction.

4. **Rotary Position Embedding (`rope_f32`)**
   - In-place Q & K rotation across GQA heads using `sm_86` SFU `lg2.approx.f32`, `ex2.approx.f32`, `sin.approx.f32`, and `cos.approx.f32`.

5. **Flash-Style Online-Softmax GQA Attention (`gqa_attention_f32`)**
   - 1 block (256 threads) per Q head, mapping `kv_head = (q_head * n_kv_heads) / n_q_heads`.
   - Tiles keys in chunks of 64 with online running-max / `exp(m_old - m_new)` rescaling (`s_acc` in shared memory), requiring **O(1) shared memory** and **zero** global attention score matrix for any `seq_len`.

6. **Fused SwiGLU (`swiglu_f32`) & Sparse MoE Top-K Router (`moe_topk_softmax_f32`, `weighted_add_f32`)**
   - Hardware `ex2.approx.f32` + `rcp.approx.f32` SiLU fused with `up` multiplication.
   - Numerically stable softmax + Top-K expert selection and renormalized weighted accumulation, dispatching only the `top_k` active experts.

7. **CUDA Graph Capture & Replay (`cuStreamBeginCapture_v2` / `cuGraphLaunch`)**
   - Captures all kernel launches across all layers into a single GPU graph, eliminating per-kernel CPU launch overhead during token-by-token decode.

---

## Measured Benchmarks (NVIDIA GeForce RTX 3050 8GB, Windows WDDM)

Run via `cargo run --release --manifest-path arena/kern-rust-cuda/Cargo.toml`:

### 1. Kernel Numerical Verification (GPU vs CPU FP32 Reference)
| Kernel | Max Abs Error | Status |
|---|---|---|
| `rmsnorm_f32` | `1.67e-6` | PASS |
| `rope_f32` | `3.34e-6` | PASS |
| `swiglu_f32` | `4.77e-7` | PASS |
| `quant_gemv_q4_0` | `2.74e-6` | PASS |
| `quant_gemv_q4_fwb` | `3.22e-6` | PASS |
| `quant_gemv_q8_0` | `1.22e-6` | PASS |
| `gqa_attention_f32` | `2.10e-8` | PASS |
| `moe_topk_softmax_f32` | Top-2 `[1 (0.6682), 3 (0.3318)]` | PASS |

### 2. Microbenchmarks
- **`Q4_FWB` GEMV (`4096×4096`)**: **0.0538 ms** | **175.92 GB/s (78.5% peak)** | **623.32 GFLOP/s** (peak isolated run; 0.1680 ms / 56.36 GB/s under concurrent 53% desktop GPU load)
- **`Q4_0` GEMV (`4096×4096`)**: `0.4849 ms` (`19.53 GB/s`, 8.7% peak)
- **`Q8_0` GEMV (`4096×4096`)**: `0.5818 ms` (`32.50 GB/s`, 14.5% peak)
- **`GQA Attn` (`seq=1024, 32Q/8KV, hd=128`)**: `0.6439 ms` (`13.03 GB/s`)
- **Pinned H2D PCIe DMA (`64 MiB`)**: `10.4555 ms` (`6.42 GB/s`)

### 3. End-to-End Q4_FWB Transformer Decode (VRAM-resident, 50-token average)
| Model Config | Direct Stream | CUDA Graph |
|---|---|---|
| **Dense-1.5B-Q4_FWB** (24L, H=2048, I=5632, 16Q/4KV) | **87.64 tok/s** (11.41 ms/tok) | 54.80 tok/s (18.25 ms/tok) |
| **Dense-3B-Q4_FWB** (28L, H=3072, I=8192, 24Q/8KV) | **74.15 tok/s** (13.49 ms/tok) | **74.38 tok/s** (13.44 ms/tok) |
| **MoE-8x-Q4_FWB** (12L, H=2048, I=2816, 8 experts, Top-2) | **144.47 tok/s** (6.92 ms/tok) | **276.48 tok/s** (3.62 ms/tok) |
