# FireWeb — Detailed Handoff for Next Agent

## 1. Hardware & Environment
- **OS:** Windows (`c:\Users\SRV_N297\Desktop\FireWeb`)
- **GPU:** NVIDIA GeForce RTX 3050 (8192 MiB VRAM, CC 8.6 `sm_86`, 20 SMs, 224.0 GB/s peak VRAM bandwidth, PCIe Gen 3 x8 ~6.48 GB/s)
- **RAM:** 16 GB DDR4 (~40 GB/s CPU bandwidth — **6.1x faster than PCIe Gen 3 x8**)
- **Toolchain:** Rust/Cargo, Python 3.14.5, `torch 2.12.0+cu126` (`cuda: True`), `uv`, `cmake`, `git`, `ollama 0.40.16` (no `nvcc`/`cl` preinstalled — GPU kernels use runtime NVRTC or PTX via `nvcuda.dll`).

---

## 2. Repository Layout (Integrated Root)
- **`Cargo.toml` + `crates/`**:
  - `crates/fireweb-master`: Streaming GGUF v2/v3 -> `.fwb` (`FWB1`) converter & inspector (`target/release/fireweb-master.exe`). **Compact mode is now the DEFAULT** (Q6_K -> Q4_K 4.5-bit repacking with `f16` subnormal support; `--no-compact` for bit-exact passthrough). Parallel payload streaming across up to 4 worker threads (auto; `--threads N` to override — >6 regresses on consumer NVMe due to seek/queue contention), 8 MiB per-worker buffers, execution-order tensor reordering, MoE grouping, hardware-accelerated CRC32 (`crc32fast`/PCLMULQDQ), 4096B default alignment.
  - `crates/fireweb-repack`: 128B-aligned SoA superblock repacker (`FWB_Q4K_SB`, `FWB_Q6K_SB`, `FWB_Q8_0_SB`) & 4 KiB MoE tensor slicing (`FWBM`).
  - `crates/fireweb-hybrid`: Hybrid VRAM+RAM split scheduler (`CpuInPlace` for B=1 cold layers + `2x128 MiB` async DMA ring for B>=K).
  - `crates/fireweb-mmap`: Cross-platform OS zero-copy `mmap` (`CreateFileMappingW`/`MapViewOfFile`) & paged KV-cache.
  - `crates/fireweb-simd`: AVX2+FMA+F16C CPU SIMD backend (`rlib` + `cdylib` `fireweb_simd.dll`).
  - `crates/fireweb-cuda` (standalone `Cargo.toml`, deps: `fireweb_master` path): Pure-Rust `nvcuda.dll` + `sm_86` PTX + `CudaGraphExec` runtime (`target/release/kern-rust-cuda.exe`). **Loads real `.fwb` models with embedded FWC3 GPU slab** (`src/run.rs` + `src/loader.rs`): single-file `.fwb` (`FWB_FLAG_HAS_SLAB`) holds pre-packed Q4_FWB warp-packed weights + fused wqkv/wgu + f32 norms + SlabHeader/TOC — load = one device alloc + pinned-ring stream, **0.8-2s**. Cache miss → parallel Q4_K/Q6_K→f32→Q4_FWB convert (~3-7s) → `upgrade_fwb_with_slab` rewrites `.fwb` atomically, sidecars deleted. **MoE + hybrid (KDA/MLA) supported**: Ling-3.0-tiny runs at ~220-228 tok/s. **FP16 KV cache** default (Q8 opt-in via `FIREWEB_KV_Q8=1`, ~-270MiB VRAM). Decode: N-step unrolled ping-pong CUDA graphs (batch 8, cached across serve requests), GPU embed (`embed_q4_k`/`embed_q4_fwb`), GPU argmax. CLI: `kern-rust-cuda.exe run model.fwb --ids ... --tokens N [--seq N] [--threads N]`. Python bridge: `fireweb run model.fwb --engine rust -p "..."` (`python/fireweb/rust_backend.py`). Greedy-only; sampling (temp/top-p) not yet.
- **`python/`** (installed editable via `pip install -e python --no-build-isolation --no-deps`):
  - `python/fireweb/`: `transformers`-compatible API (`AutoModelForCausalLM`, `AutoTokenizer` with `enable_thinking=False` default, `FireWebMaster`, `TextIteratorStreamer`, `pipeline`, OpenAI SSE server).
  - `python/fireweb/runtime_torch.py`: `TorchFireWebRunner` — real `.fwb` forward pass with static KV-cache `[1, n_kv_heads, max_cache_seq, head_dim]` + `torch.cuda.CUDAGraph` decode (`use_cuda_graph=True` default).
  - `python/fireweb/cuda_quant.py`: NVRTC runtime-compiled CUDA kernels (`q4_k_gemv_f16`, `q6_k_gemv_f16`, `q8_0_gemv_f16`, `dequant_*_f16`).
  - `python/fireweb/flash/`: NVRTC Paged INT4/INT8/FP16 FlashDecoding + `CUDAGraphDecodeRunner`.
  - `python/fireweb/spec/`: `PagedQuantizedKVCache`, speculative decoding, 27B memory planner.
  - `python/fireweb/quality/`: `fwb_parity.py` & 24-prompt evaluation suite.
  - `python/fireweb_cli/`: `fireweb` CLI (`info`, `convert`, `run`, `bench`; `run --engine rust` for the native Rust runtime).
- **`models/`** (single-file `.fwb` with embedded GPU slab — no sidecars, disk 28.4→14.0GB):
  - `models/Qwen3-4B-Q4_K_M.compact.fwb` (2486.9 MB, embedded slab)
  - `models/Qwen3-4B-Q4_K_M.fwb` (2587.1 MB, embedded slab, Q6_K preserved)
  - `models/Ling-3.0-tiny-Q4_K_M.compact.fwb` (4471.8 MB, embedded slab)
  - `models/Ling-3.0-tiny-Q4_K_M.fwb` (4823.1 MB, raw — embeds on first `run`)
- **`arena/`**: All 20-agent competition prototypes & judges' verdicts (`arena/judge-arch/VERDICT.md`, `arena/judge-perf/VERDICT.md`).

---

## 3. Verified Benchmarks & Test Results
- **Rust tests:** `cargo test --workspace --release` -> **16/16 PASS** (incl. new CRC32 vector test).
- **Python tests:** `PYTHONUTF8=1 python -m unittest discover -s python/tests -p "test_*.py" -v` -> **24/24 PASS** (PYTHONUTF8=1 needed on cp1251 consoles for the CLI banner test).
- **FlashDecoding tests:** `python python/tests/test_kern_flash.py` -> **5/5 PASS**.
- **Conversion speed (`Qwen3-4B-Q4_K_M.gguf`, RTX 3050 host, --crc32):**
  - Old single-threaded compact: **10.91s** (198 MiB/s). New parallel default-compact: **~4.0s** (545 MiB/s) — **~2.7x faster**; `--no-compact` ~3.1-5.7s depending on disk cache state. Ling-3.0-tiny compact: **7.85s**.
  - Note: disk cache/thermal variance is high (observed 4.0-9.3s); `--threads 4` is the sweet spot, 8+ regresses.
- **Speed comparison on `Qwen3-4B-Q4_K_M` (decode tok/s, CUDA Graph, RTX 3050 8GB):**
  - **Native Rust PTX (`target/release/kern-rust-cuda.exe`):** Direct **68.26 tok/s**, CUDA Graph **68.89 tok/s** (14.52 ms/tok; `Q4_FWB` GEMV = `183.31 GB/s`, 81.8% peak).
  - **Ollama 0.40.16 (`llama.cpp`):** **64.95 tok/s** decode, 886.06 tok/s prefill, VRAM `839 -> 3675 MiB`.
  - **Python `TorchFireWebRunner` plain `.fwb`:** `use_cuda_graph=True` **16.61 tok/s** (was 11.09 — new vectorized `q4_k_gemv_f32x` kernel, fp32-x + u32/float4 loads, ~94.6 GB/s on the 152k×2560 LM-head GEMV).
  - **Python `TorchFireWebRunner` `.compact.fwb`:** `use_cuda_graph=True` **18.28-19.56 tok/s** (was 2.69 — same kernel fix; compact is now also the smaller default output).
  - **Real `.fwb` via `kern-rust-cuda serve` / `fireweb run --engine rust` (wave-7):** **~80 tok/s** stable decode on Qwen3-4B compact short-ctx (peaks ~83; ~63 tok/s @ctx~4k), load ~1.2-2.1s via embedded FWC3 slab v4; **~220-228 tok/s** on Ling-3.0-tiny MoE (~227 @ctx~3.3k). FP16 KV default (Q8 opt-in `FIREWEB_KV_Q8`). Same-GPU A/B vs llama.cpp b12833: Qwen 59.3/51.0@4k, Ling 129.9; vs Ollama: 56.8/127. MoE/hybrid (KDA+MLA) path works. Wave-7 kernel work: 128-bit `ld.global.cs.v4.u32` GEMV loads (LDG 4→1, lane-major repack), warp-pair attention score split + f16 smem staging, adaptive attention splits, ping-pong double-buffered CUDA graphs + persistent GraphCache, SwiGLU→wdown fusion (bit-exact), KDA attn-norm fusion on Ling, depth-3 prefetch. verify_kernels 42/42 PASS. VRAM peak 3315 MiB on Qwen (UVA host-mapped embd).

---

## 4. Exact Next Steps for the Next Agent (Priority Order)
1. **DONE — real `.fwb` inference incl. MoE/hybrid + single-file slab:** see §2/§3. Decode is unrolled CUDA graph + GPU embed + GPU argmax; load is embedded FWC3 slab (~1-2s). **MoE `.fwb` support DONE** (`moe_topk_bailing`, expert GEMVs, KDA/MLA hybrid layers). Wave-7 landed: attention `gqa_attn_gqa_f16` rewrite (warp-pair score split + f16 smem + adaptive splits), GEMV v4 128-bit loads + depth-3 prefetch, SwiGLU/KDA-norm fusions, ping-pong graphs + GraphCache. Remaining upside: dp4a path (opt-in, not bit-exact), mega-kernel (`cuLaunchCooperativeKernel`), batched-prefill TTFT, sampling beyond greedy.
2. **Fix MoE `.fwb` loading in `python/fireweb/runtime_torch.py`:**
   - `Ling-3.0-tiny-Q4_K_M.fwb` (`bailingmoe3`, 128 experts, 8 active) has `ssm_conv1d_*.weight` 3D tensors `[4, 1, 2048]` and `ssm_a` `[1, 16]` (hybrid linear/SSM + attention layers). `runtime_torch.py` was partially updated for 3D `F32` tensors, but needs full verification on `Ling-3.0-tiny-Q4_K_M.fwb` `AutoModelForCausalLM.from_pretrained(...)`.
3. **DONE — `q4_k_gemv` optimized:** `cuda_quant.py` now has `q4_k_gemv_f32x` (warp/row, one coalesced u32 weight load + two float4 activation loads per lane, fp32 `x`). `QuantizedLinear.forward` passes `x.float()` for `Q4_K`. Remaining: apply the same vectorization to `q6_k_gemv_f16`/`q8_0_gemv_f16` (only matters for `--no-compact` files; compact output is ~all Q4_K).
4. **Optional size lever (rejected for now):** lossless payload compression is a dead end — zstd-19 on Q4_K payload gives only ~1.02-1.03x and breaks zero-copy mmap. Real further compression requires heavier requant (Q3_K/IQ3 territory, ~3.0-3.4 bpw) with visible quality loss — user declined.
5. **Clean up `arena/`** once all features are migrated to `crates/` and `python/`.
