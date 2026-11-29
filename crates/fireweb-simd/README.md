# FireWeb Track 3: `kern-simd` — Ultra-Fast AVX2+FMA+F16C Quantized CPU Kernels & Async CPU-GPU Overlap

Multi-threaded Rust + AVX2/FMA/F16C quantized `matvec` (`M=1` decode) and cache-blocked `matmul` (`M>1` prefill / batched MoE) kernels for **`.fwb` (`BlockFwbQ4X`)**, **`Q4_K`**, **`Q6_K`**, and **`Q8_0`**, with zero-copy Python 3.14 `ctypes` bindings and an asynchronous **CPU + GPU + PCIe DMA** overlap scheduler.

## 1. SIMD & Cache-Blocking Strategy

### A. On-the-Fly Activation Quantization (`f32 -> BlockQ8K` / `BlockQ8_0`)
Instead of dequantizing weights to `f32` (8x slower `vfmadd231ps`), we quantize the activation vector `x` to `i8` (`BlockQ8K` / `BlockQ8_0`) once per forward step using AVX2 (`_mm256_cvtps_epi32` + `_mm256_packs_epi32` + `_mm256_packs_epi16` + `_mm256_permutevar8x32_epi32`), precomputing 16-element `bsums: [i16; 16]` with `_mm_maddubs_epi16`.
- **32 MACs/instruction** via `_mm256_maddubs_epi16` (`vpmaddubsw`: `u8 * i8 -> i16`) + `_mm256_madd_epi16` (`vpmaddwd`: `i16 -> i32`).
- Unsigned 4-bit (`0..15`) and 6-bit (`0..63`) weights feed directly into `vpmaddubs_epi16(w_u8, x_i8)` without sign-extension overhead; the `- dmin * m` / `- 32 * sc` zero-point offset is subtracted once per sub-block using the precomputed `bsums`.

### B. 4-Row Register Blocking (MatVec, `M=1`)
In `M=1` decode, MatVec is DRAM bandwidth-bound. `dot4_fwb_q4x_q8k_avx2`, `dot4_q4k_q8k_avx2`, and `dot4_q8_0_q8_0_avx2` load each `BlockQ8K` / `BlockQ8_0` of `x` once into YMM registers and dot it against **4 weight rows simultaneously**, cutting activation loads by 4x and hiding DRAM latency with `_mm_prefetch(..., _MM_HINT_T0)` 2–4 blocks ahead.

### C. Zero-Spill 4x2 Micro-Kernel (MatMul, `M>1`)
On x86-64 AVX2 (16 YMM registers), a 4x4 accumulator tile requires 16 accumulators + operands, causing stack spills. `matmul_4x2_fwb_q4x_avx2` uses **4 rows x 2 batch columns = 8 YMM accumulators**, keeping all accumulators, `x` vectors, and unpacked nibbles in the 16 YMM registers with **zero stack spills**.

### D. Persistent Spin-Park Thread Pool (`src/pool.rs`)
A zero-dependency persistent worker pool spins for 4096 cycles before parking on a `Condvar`, giving sub-microsecond wakeup latency across consecutive transformer layers.

## 2. `.fwb` SIMD-Aligned Block Format (`BlockFwbQ4X`, 160 bytes)
Standard GGUF `Q4_K` (144 bytes) is unaligned across blocks and packs 6-bit scales across 12 bytes. `BlockFwbQ4X` (160 bytes, `#[repr(C, align(32))]`) stores:
- `d: f32`, `dmin: f32` (pre-promoted from `f16` — zero `F16C` overhead in inner loop)
- `scales: [u8; 8]`, `mins: [u8; 8]` (pre-unpacked — zero bit-twiddling branches)
- `_pad: [u8; 8]` (aligns `qs` to byte offset **32..160**)
- `qs: [u8; 128]` (32-byte aligned quantized nibbles)

## 3. Async CPU-GPU Overlap (`HybridOverlapScheduler`)
`ctypes.CDLL` automatically releases Python's GIL on every native call. `HybridOverlapScheduler` launches:
1. **CPU AVX2 offloaded layers / cold MoE experts** on a background worker thread (all 12 threads via `fireweb_simd.dll`, GIL-free)
2. **GPU VRAM-resident compute** on `torch.cuda.Stream` (`compute_stream`)
3. **Pinned-memory PCIe H2D prefetch** (`pin_memory()`, `non_blocking=True`) on `dma_stream`

## 4. Measured Benchmarks (AMD Ryzen 5 3600 + RTX 3050 8GB, Windows)

| Kernel / Workload | Shape | Latency | Throughput | Bandwidth |
|---|---|---|---|---|
| `fwb_q4x` MatVec (`M=1`, 12T) | `4096 x 4096` | **0.575 ms** | **58.33 GFLOP/s** | **18.28 GB/s** |
| `fwb_q4x` MatVec (`M=1`, 12T) | `11008 x 4096` | **1.801 ms** | **50.06 GFLOP/s** | **15.68 GB/s** |
| `q4_k` MatVec (`M=1`, 12T) | `4096 x 4096` | 0.615 ms | 54.52 GFLOP/s | 15.39 GB/s |
| `q8_0` MatVec (`M=1`, 12T) | `11008 x 4096` | 3.644 ms | 24.75 GFLOP/s | 13.16 GB/s |
| `fwb_q4x` MatMul (`M=16`, 12T) | `4096 x 4096` | **5.735 ms** | **93.61 GFLOP/s** | — |
| `q8_0` MatMul (`M=16`, 12T) | `4096 x 4096` | 7.674 ms | 69.96 GFLOP/s | — |
| **Async CPU-GPU Overlap** (GPU + 16MB H2D DMA + CPU AVX2) | Seq vs Overlapped | 12.354 ms -> **6.154 ms** | **2.01x speedup** | — |

## 5. Files & Quickstart
- [Cargo.toml](file:///c:/Users/SRV_N297/Desktop/FireWeb/arena/kern-simd/Cargo.toml) & [.cargo/config.toml](file:///c:/Users/SRV_N297/Desktop/FireWeb/arena/kern-simd/.cargo/config.toml) (`target-cpu=native`)
- [src/blocks.rs](file:///c:/Users/SRV_N297/Desktop/FireWeb/arena/kern-simd/src/blocks.rs): `BlockQ4K`, `BlockQ6K`, `BlockQ8_0`, `BlockFwbQ4X`, `BlockQ8K`, scalar references, `repack_q4k_to_fwb_q4x`
- [src/pool.rs](file:///c:/Users/SRV_N297/Desktop/FireWeb/arena/kern-simd/src/pool.rs): Persistent spin-park thread pool
- [src/simd_avx2.rs](file:///c:/Users/SRV_N297/Desktop/FireWeb/arena/kern-simd/src/simd_avx2.rs): AVX2+FMA+F16C `dot4` MatVec, `4x2` MatMul, and `Q8K`/`Q8_0` quantizers
- [src/lib.rs](file:///c:/Users/SRV_N297/Desktop/FireWeb/arena/kern-simd/src/lib.rs): Multi-threaded Rust API, C-ABI exports (`fw_*`), and 4 accuracy unit tests (`cargo test --release`: 4/4 passed)
- [python/fireweb_simd.py](file:///c:/Users/SRV_N297/Desktop/FireWeb/arena/kern-simd/python/fireweb_simd.py): Python 3.14 `ctypes` bindings + `HybridOverlapScheduler`
- [python/bench_all.py](file:///c:/Users/SRV_N297/Desktop/FireWeb/arena/kern-simd/python/bench_all.py): Full benchmark & overlap suite
