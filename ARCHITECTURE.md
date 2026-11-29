# FireWeb Architecture & Memory Math

## 1. The Core Hardware Bottleneck (RTX 3050 8 GB + 16 GB DDR4)

On consumer hardware (Ryzen 5 3600 + RTX 3050 8 GB), the fundamental bottleneck for models larger than 8 GB is **PCIe Gen 3 x8 bandwidth (~6.5 GB/s)** versus **Dual-Channel DDR4 RAM bandwidth (~40 GB/s)** — CPU RAM is **6.1x faster** than streaming weights over PCIe per token.

- **Naive PCIe Streaming (`27B Q4_K_M`, ~14.6 GiB)**: Streaming 10+ GiB over PCIe at 6.5 GB/s hits a hard **~0.56 tok/s** wall.
- **FireWeb Hybrid `CpuInPlace` + Async DMA**:
  - For **`B = 1` decode**, cold RAM layers/experts execute **in-place on CPU AVX2+FMA+F16C** (`crates/fireweb-simd`, ~41 GB/s), transferring only the **4–9 KB activation vector** over PCIe.
  - For **`B >= K` (prefill & speculative verification)**, weight bandwidth amortizes across `B` tokens, so FireWeb switches to its **`2 x 128 MiB` double-buffered async PCIe DMA ring** (`crates/fireweb-hybrid`).

## 2. `.fwb` Binary Format (`FWB1`)

`crates/fireweb-master` converts GGUF v2/v3 to `.fwb` in bounded RAM (~8 MiB per worker, up to 4 parallel payload workers):
1. **128-byte `FwbHeader`** (2x 64B cache lines, CRC32-protected): `FWB1`, version, flags (`HAS_MOE`, `HAS_TOKENIZER`, `CRC32_ENABLED`), alignment (4096B default), `arch_id`, layer/expert counts, and section offsets.
2. **Compact-by-default requantization**: tensors `>= 4 KiB` stored as `Q6_K` are re-packed to `Q4_K` (4.5 bpw, `-31%` on those tensors, ~`-7..-9%` total file size); `--no-compact` keeps bit-exact GGUF payloads. Per-tensor CRC32 uses `crc32fast` (PCLMULQDQ).
3. **Dedicated Tokenizer Section**: Fast-load vocabulary, scores, merges, and chat template without scanning general metadata.
4. **`FwbLayerEntry` Table (64B/entry)**: Precomputed per-layer `hot_bytes`, `dense_ffn_bytes`, and `moe_routed_bytes` for instant VRAM/RAM offload planning.
5. **`FwbTensorEntry` Table (96B/entry) + UTF-8 Name Pool**: Execution-order sorted tensors (`Global Hot -> Layer 0..N-1 [Attn -> Router/Shared -> Contiguous Experts]`), 4096B page-aligned for zero-copy OS `mmap`.
6. **SoA Superblock Repacking (`crates/fireweb-repack`)**: Optional bit-exact (`0` ULP) 128B-aligned SoA layout (`FWB_Q4K_SB`, `FWB_Q6K_SB`, `FWB_Q8_0_SB`) for coalesced GPU warp memory transactions.

## 3. MoE + Dense Execution & KV-Cache Compression

- **MoE (`Ling-3.0-tiny-Q4_K_M`, 7.89B total / 1.38B active, 128 experts, 8 active + 1 shared)**:
  - Attention, norms, router gates, and shared experts are **pinned in VRAM** (~596 MiB hot).
  - Routed experts use **Pin-Aware LRU VRAM Caching** + **VRAM-affinity tie-breaking** + **cross-layer lookahead prefetching**.
- **Quantized Paged KV-Cache (`fireweb.spec` & `fireweb.flash`)**:
  - `block_size=16` paged pool with `INT8`/`Q8_0` for attention sinks & sliding window and `INT4`/`Q4_0` for cold middle context (**3.51x–3.76x VRAM reduction**).
- **Quality & Thinking-Mode Guard (`fireweb.quality`)**:
  - `FireWebTokenizer.apply_chat_template()` defaults `enable_thinking=False` to prevent bounded-token truncation inside `<think>` blocks on reasoning-capable models like `Qwen3-4B` and `Ling-3.0-tiny`.

## 4. Native Rust CUDA Runtime (`crates/fireweb-cuda`)

`kern-rust-cuda.exe` is a zero-dependency Rust inference runtime (`nvcuda.dll` driver API + runtime-compiled `sm_86` PTX, no `nvcc`):

- **Weight path**: `.fwb` index -> parallel CPU dequant (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`/`F16`/`F32`/`BF16` -> `f32`) -> requantize to the GPU-coalesced `Q4_FWB` 144B/256-weight superblock -> single H2D upload. `token_embd.weight` is kept twice: raw payload for O(1) CPU row dequant (embedding lookup) and `Q4_FWB` for the tied LM-head GEMV.
- **Decode step** (per token, all weights VRAM-resident): RMSNorm -> QKV `quant_gemv_q4_fwb` -> per-head `qk_rmsnorm_f32` (Qwen3 `attn_q/k_norm`) -> NeoX RoPE (`rope.freq_base` from metadata, Qwen3 = 1e6) -> KV-cache write -> online-softmax GQA attention -> output GEMV + residual -> SwiGLU FFN -> final RMSNorm -> LM-head GEMV -> logits download + CPU argmax (greedy).
- **Verified**: token-identical greedy output vs `TorchFireWebRunner` on `Qwen3-4B-Q4_K_M*.fwb`; **~45-53 tok/s** real decode on RTX 3050 (vs ~19.6 tok/s Python path). Dense models only; MoE `.fwb` rejected explicitly.
- **Entry points**: `kern-rust-cuda.exe run model.fwb --ids ... --tokens N`, or `fireweb run model.fwb --engine rust -p "..."` (`python/fireweb/rust_backend.py` marshals tokenizer ids).
