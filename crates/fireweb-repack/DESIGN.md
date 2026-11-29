# FireWebMaster (`conv-repack`): Bit-Exact SoA Superblock Repacking & MoE Expert Index

## 1. Why Naive GGUF Hurts Bandwidth & Why 1–3 Bit Quantization Is Unnecessary

Running 27B–70B models on an **8 GB VRAM RTX 3050 + 16 GB RAM** at **50+ tok/s** is fundamentally **memory-bandwidth bound**, not compute bound. Aggressive 1–3 bit quantization destroys reasoning and code quality, whereas standard GGUF 4/6/8-bit formats (`Q4_K_M`, `Q6_K`, `Q8_0`) suffer from severe **Array-of-Structures (AoS) layout penalties** on modern GPUs and CPUs:

| GGUF Type | Weights/Block | Raw Block Size | Alignment Problem |
| :--- | :--- | :--- | :--- |
| `Q4_K` | 256 | **144 B** | Not a power of 2; 7 of 8 blocks straddle 128B GPU cache lines; 12-byte `scales` interleaved between `dmin` and `qs`. |
| `Q6_K` | 256 | **210 B** | Not even **4-byte aligned** (`210 % 4 = 2`). Every odd block breaks 32-bit/128-bit coalesced loads. |
| `Q8_0` | 32 | **34 B** | Every block crosses 32B AVX2 / 128B warp boundaries; `d: f16` sits at 34B stride. |

## 2. Our Solution: Bit-Exact Structure-of-Arrays (SoA) `.fwb` Superblocks

`FireWebMaster` (`arena/conv-repack`) **never re-quantizes or drops bits**. Every quantized weight, scale, min, and `f16` super-scale is preserved **bit-for-bit identically** (`0.0` RMSE, `0` ULPs difference). Instead, we transpose AoS GGUF blocks into **128-byte cache-line-aligned SoA Superblocks**:

### A. `FWB_Q4K_SB` (8 `Q4_K` blocks = 2,048 weights = 1,152 bytes = 9 × 128B, **0% padding**)
- `[0..1024]` (`8 × 128B`): `qs[0..8]` — 32-thread CUDA warps issue **coalesced 128B transactions** (`uint4` / `ldg.u128`) with zero stride.
- `[1024..1120]` (`8 × 12B`): `scales[0..8]` — each block's 12B scale table is **4-byte aligned** (loaded as `3 × u32`, zero unaligned byte reads).
- `[1120..1152]` (`8 × 4B`): `d_dmin[0..8]` — packed `(d: f16, dmin: f16)` as `u32` for single-instruction `ldg.u32` + `cvt.f32.f16`.

### B. `FWB_Q6K_SB` (4 `Q6_K` blocks = 1,024 weights = 896 bytes = 7 × 128B, 6.6% pad)
- `[0..512]` (`4 × 128B`): `ql` (128B aligned)
- `[512..768]` (`4 × 64B`): `qh` (128B aligned)
- `[768..832]` (`4 × 16B`): `scales` (128B aligned)
- `[832..840]` (`4 × 2B`): `d` + `56B` zero pad

### C. `FWB_Q8_0_SB` (64 `Q8_0` blocks = 2,048 weights = 2,176 bytes = 17 × 128B, **0% padding**)
- `[0..2048]` (`16 × 128B`): `qs` (128B aligned for `int8x4` DP4A / AVX2 `vpmaddubsw`)
- `[2048..2176]` (`1 × 128B`): `d` (128B aligned)

## 3. MoE Expert Index Table (`FWB_MOE_INDEX`) & 4KB Page Isolation

For Mixture-of-Experts models (Mixtral, Qwen-MoE, DeepSeek-MoE), GGUF packs all experts into monolithic 3D tensors (`blk.L.ffn_{gate,up,down}_exps.weight`). During inference on 8GB VRAM, only `top_k` (e.g. 2/8 or 8/64) experts are active per token.

Our `.fwb` format splits 3D MoE tensors into **4,096-byte OS-page-aligned expert slices** and writes a compact `FWBM` index table (`FwbMoeEntry`, 48 bytes each) mapping `(layer_id, expert_id, role) -> (file_offset, byte_len, quant_type, n_superblocks, crc32)`:
- **Zero false sharing**: `mmap` / DirectStorage / `io_uring` fetches *only* the active expert pages without pulling neighboring cold experts into RAM/VRAM.
- **Shared expert pinning**: `SharedGate` / `SharedUp` / `SharedDown` entries are explicitly tagged (`expert_id = u32::MAX`) so the runtime pins them permanently in VRAM.
- **Constant-memory streaming**: `gguf_to_fwb` streams in ~256 KB buffers, converting 27B+ GGUF files on a 16GB RAM machine without OOM.
