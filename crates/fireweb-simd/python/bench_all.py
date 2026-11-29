"""
Comprehensive benchmark suite for FireWeb SIMD kernels + Async CPU-GPU Overlap.
Measures GFLOP/s, effective memory bandwidth (GB/s), thread scaling, and
hybrid RTX 3050 + Ryzen 5 3600 overlap efficiency.
"""

from __future__ import annotations

import time
import numpy as np

from fireweb_simd import BLOCK_BYTES, BLOCK_ELEMS, FireWebSimd, HybridOverlapScheduler


def make_aligned_buf(n_bytes: int, align: int = 64, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=n_bytes + align, dtype=np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off : off + n_bytes]


def bench_matvec(simd: FireWebSimd, fmt: str, rows: int, cols: int, iters: int = 40, warmup: int = 8):
    be = BLOCK_ELEMS[fmt]
    bb = BLOCK_BYTES[fmt]
    n_blocks = (rows * cols) // be
    w = make_aligned_buf(n_blocks * bb, align=64, seed=42)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(cols, dtype=np.float32)
    y = np.empty(rows, dtype=np.float32)

    for _ in range(warmup):
        simd.matvec(fmt, w, x, rows, cols, y)

    t0 = time.perf_counter()
    for _ in range(iters):
        simd.matvec(fmt, w, x, rows, cols, y)
    dt = (time.perf_counter() - t0) / iters

    flops = 2.0 * rows * cols
    bytes_moved = n_blocks * bb + cols * 4 + rows * 4
    gflops = flops / dt / 1e9
    gbps = bytes_moved / dt / 1e9
    return dt * 1000.0, gflops, gbps


def bench_matmul(simd: FireWebSimd, fmt: str, m: int, n: int, k: int, iters: int = 15, warmup: int = 3):
    be = BLOCK_ELEMS[fmt]
    bb = BLOCK_BYTES[fmt]
    n_blocks = (n * k) // be
    w = make_aligned_buf(n_blocks * bb, align=64, seed=99)
    rng = np.random.default_rng(11)
    a = rng.standard_normal((m, k), dtype=np.float32)
    c = np.empty((m, n), dtype=np.float32)

    for _ in range(warmup):
        simd.matmul(fmt, w, a, m, n, k, c)

    t0 = time.perf_counter()
    for _ in range(iters):
        simd.matmul(fmt, w, a, m, n, k, c)
    dt = (time.perf_counter() - t0) / iters

    flops = 2.0 * m * n * k
    gflops = flops / dt / 1e9
    return dt * 1000.0, gflops


def bench_overlap(simd: FireWebSimd):
    import torch

    sched = HybridOverlapScheduler(simd)
    # GPU workload: 16x4096 @ 4096x4096 fp16 (~274 MFLOPs + VRAM bandwidth)
    gpu_x = torch.randn((32, 4096), dtype=torch.float16, device="cuda")
    gpu_w = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
    # Async H2D prefetch: 16 MB pinned host -> VRAM
    pinned_src = torch.empty((4096, 2048), dtype=torch.float16).pin_memory()
    gpu_dst = torch.empty((4096, 2048), dtype=torch.float16, device="cuda")

    # CPU workload: FWB_Q4X 4096x4096 matvec
    rows, cols = 4096, 4096
    w_cpu = make_aligned_buf((rows * cols // 256) * 160, align=64, seed=55)
    x_cpu = np.random.default_rng(3).standard_normal(cols, dtype=np.float32)
    y_cpu = np.empty(rows, dtype=np.float32)

    # Warmup
    for _ in range(5):
        sched.run_overlapped_step(gpu_w, gpu_x, pinned_src, gpu_dst, "fwb_q4x", w_cpu, x_cpu, rows, cols, y_cpu)

    iters = 30
    # Sequential baseline
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = torch.matmul(gpu_x, gpu_w)
        gpu_dst.copy_(pinned_src, non_blocking=False)
        torch.cuda.synchronize()
        simd.matvec("fwb_q4x", w_cpu, x_cpu, rows, cols, y_cpu)
    seq_ms = (time.perf_counter() - t0) / iters * 1000.0

    # Overlapped
    t0 = time.perf_counter()
    for _ in range(iters):
        sched.run_overlapped_step(gpu_w, gpu_x, pinned_src, gpu_dst, "fwb_q4x", w_cpu, x_cpu, rows, cols, y_cpu)
    ov_ms = (time.perf_counter() - t0) / iters * 1000.0

    sched.close()
    return seq_ms, ov_ms


def main():
    simd = FireWebSimd()
    print(f"FireWeb SIMD loaded. Default threads: {simd.get_num_threads()}")

    print("\n=== 1. Thread Scaling (FWB_Q4X MatVec 11008 x 4096) ===")
    for nt in (1, 2, 4, 6, 12):
        simd.set_num_threads(nt)
        ms, gf, gbps = bench_matvec(simd, "fwb_q4x", 11008, 4096, iters=30)
        print(f"  threads={nt:2d} | {ms:6.3f} ms | {gf:6.2f} GFLOP/s | {gbps:5.2f} GB/s")

    # Best thread count (12 SMT threads hide DRAM latency on Zen 2)
    simd.set_num_threads(12)
    print("\n=== 2. MatVec (M=1 Decode, 12 threads) ===")
    for fmt in ("fwb_q4x", "q4_k", "q6_k", "q8_0"):
        for rows, cols in ((4096, 4096), (11008, 4096)):
            ms, gf, gbps = bench_matvec(simd, fmt, rows, cols, iters=30)
            print(f"  {fmt:8s} {rows:5d}x{cols:4d} | {ms:6.3f} ms | {gf:6.2f} GFLOP/s | {gbps:5.2f} GB/s")

    simd.set_num_threads(12)
    print("\n=== 3. Cache-Blocked MatMul (Prefill / Batched MoE, 12 threads) ===")
    for fmt in ("fwb_q4x", "q4_k", "q8_0"):
        for m in (4, 16, 32):
            ms, gf = bench_matmul(simd, fmt, m, 4096, 4096, iters=12)
            print(f"  {fmt:8s} M={m:2d} 4096x4096 | {ms:6.3f} ms | {gf:7.2f} GFLOP/s")

    simd.set_num_threads(12)
    print("\n=== 4. Async CPU-GPU Overlap (RTX 3050 + Ryzen 5 3600) ===")
    seq_ms, ov_ms = bench_overlap(simd)
    speedup = seq_ms / ov_ms
    print(f"  Sequential (GPU + 16MB H2D DMA + CPU AVX2): {seq_ms:.3f} ms")
    print(f"  Overlapped (Concurrent Streams + GIL-free): {ov_ms:.3f} ms")
    print(f"  Overlap Speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()
