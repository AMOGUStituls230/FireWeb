"""
FireWeb SIMD Python Bindings & Async CPU-GPU Overlap Engine.

Wraps `fireweb_simd.dll` via `ctypes.CDLL` (which releases the Python GIL on
every native call, enabling true concurrent execution alongside PyTorch CUDA
streams and non-blocking PCIe DMA transfers).
"""

from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

_DEFAULT_DLL = Path(__file__).resolve().parent.parent / "target" / "release" / "fireweb_simd.dll"

BLOCK_BYTES = {
    "q4_k": 144,
    "fwb_q4x": 160,
    "q6_k": 210,
    "q8_0": 34,
}
BLOCK_ELEMS = {
    "q4_k": 256,
    "fwb_q4x": 256,
    "q6_k": 256,
    "q8_0": 32,
}


class FireWebSimd:
    def __init__(self, dll_path: Optional[os.PathLike | str] = None):
        path = Path(dll_path) if dll_path else _DEFAULT_DLL
        if not path.exists():
            raise FileNotFoundError(f"fireweb_simd.dll not found at {path}. Run `cargo build --release`.")
        self._lib = ctypes.CDLL(str(path))
        self._setup_signatures()

    def _setup_signatures(self) -> None:
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_sz = ctypes.c_size_t

        self._lib.fw_set_num_threads.argtypes = [c_sz]
        self._lib.fw_set_num_threads.restype = None

        self._lib.fw_get_num_threads.argtypes = []
        self._lib.fw_get_num_threads.restype = c_sz

        self._lib.fw_repack_q4k_to_fwb_q4x.argtypes = [c_u8_p, c_u8_p, c_sz]
        self._lib.fw_repack_q4k_to_fwb_q4x.restype = None

        for fn in ("fw_matvec_q4k", "fw_matvec_fwb_q4x", "fw_matvec_q6k", "fw_matvec_q8_0"):
            f = getattr(self._lib, fn)
            f.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_sz, c_sz]
            f.restype = None

        for fn in ("fw_matmul_fwb_q4x", "fw_matmul_q4k", "fw_matmul_q6k", "fw_matmul_q8_0"):
            f = getattr(self._lib, fn)
            f.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_sz, c_sz, c_sz]
            f.restype = None

    def set_num_threads(self, n: int) -> None:
        self._lib.fw_set_num_threads(n)

    def get_num_threads(self) -> int:
        return int(self._lib.fw_get_num_threads())

    @staticmethod
    def _u8_ptr(arr: np.ndarray):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    @staticmethod
    def _f32_ptr(arr: np.ndarray):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def repack_q4k_to_fwb_q4x(self, src_q4k: np.ndarray) -> np.ndarray:
        """Repack raw GGUF Q4_K bytes into 32-byte aligned `.fwb` FWB_Q4X buffer."""
        assert src_q4k.dtype == np.uint8 and src_q4k.flags["C_CONTIGUOUS"]
        n_blocks = src_q4k.size // 144
        assert n_blocks * 144 == src_q4k.size
        # Allocate 64-byte aligned output buffer via extra padding slice
        raw = np.empty(n_blocks * 160 + 64, dtype=np.uint8)
        offset = (-raw.ctypes.data) % 64
        dst = raw[offset : offset + n_blocks * 160]
        self._lib.fw_repack_q4k_to_fwb_q4x(self._u8_ptr(src_q4k), self._u8_ptr(dst), n_blocks)
        return dst

    _FMT_SYM = {
        "q4_k": "q4k",
        "fwb_q4x": "fwb_q4x",
        "q6_k": "q6k",
        "q8_0": "q8_0",
    }

    def matvec(
        self,
        fmt: str,
        w_bytes: np.ndarray,
        x: np.ndarray,
        rows: int,
        cols: int,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute y[rows] = W[rows, cols] * x[cols] for fmt in {'q4_k','fwb_q4x','q6_k','q8_0'}."""
        if out is None:
            out = np.empty(rows, dtype=np.float32)
        fn = getattr(self._lib, f"fw_matvec_{self._FMT_SYM[fmt]}")
        fn(self._u8_ptr(w_bytes), self._f32_ptr(x), self._f32_ptr(out), rows, cols)
        return out

    def matmul(
        self,
        fmt: str,
        w_bytes: np.ndarray,
        a: np.ndarray,
        m: int,
        n: int,
        k: int,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute C[m, n] = A[m, k] * W[n, k]^T."""
        if out is None:
            out = np.empty((m, n), dtype=np.float32)
        fn = getattr(self._lib, f"fw_matmul_{self._FMT_SYM[fmt]}")
        fn(self._u8_ptr(w_bytes), self._f32_ptr(a), self._f32_ptr(out), m, n, k)
        return out


class HybridOverlapScheduler:
    """
    Asynchronous CPU-GPU overlap engine for hybrid VRAM+RAM inference.

    Overlaps:
      1. GPU compute stream (`compute_stream`) executing VRAM-resident layers
      2. PCIe DMA stream (`dma_stream`) streaming pinned-memory weights/activations
      3. Multi-threaded Rust AVX2 CPU execution (GIL-free via ctypes) on RAM-resident
         layers / cold MoE experts.
    """

    def __init__(self, simd: FireWebSimd):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for HybridOverlapScheduler")
        self.torch = torch
        self.simd = simd
        self.compute_stream = torch.cuda.Stream()
        self.dma_stream = torch.cuda.Stream()
        self._cpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fw-cpu-offload")

    def run_overlapped_step(
        self,
        gpu_w: "torch.Tensor",
        gpu_x: "torch.Tensor",
        pinned_prefetch_src: "torch.Tensor",
        gpu_prefetch_dst: "torch.Tensor",
        cpu_fmt: str,
        cpu_w: np.ndarray,
        cpu_x: np.ndarray,
        cpu_rows: int,
        cpu_cols: int,
        cpu_out: np.ndarray,
    ) -> tuple["torch.Tensor", np.ndarray]:
        """Launch GPU matmul + async H2D DMA + CPU AVX2 quantized matvec concurrently."""
        torch = self.torch

        # 1. Submit CPU AVX2 kernel on worker thread (releases GIL inside ctypes!)
        cpu_fut = self._cpu_exec.submit(
            self.simd.matvec, cpu_fmt, cpu_w, cpu_x, cpu_rows, cpu_cols, cpu_out
        )

        # 2. Submit GPU compute on compute_stream
        with torch.cuda.stream(self.compute_stream):
            gpu_y = torch.matmul(gpu_x, gpu_w)

        # 3. Submit async PCIe H2D prefetch on dma_stream
        with torch.cuda.stream(self.dma_stream):
            gpu_prefetch_dst.copy_(pinned_prefetch_src, non_blocking=True)

        # 4. Synchronize all three engines
        cpu_res = cpu_fut.result()
        torch.cuda.synchronize()
        return gpu_y, cpu_res

    def close(self) -> None:
        self._cpu_exec.shutdown(wait=True)
