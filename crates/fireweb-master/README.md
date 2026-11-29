# FireWebMaster (`fireweb_master`)

**Track 2 — Streaming Rust GGUF v3 → `.fwb` Converter** (`arena/conv-rust/`)

`FireWebMaster` is a zero-dependency, pure-Rust (`std`-only) streaming converter and library that transforms quantized GGUF v2/v3 models (`Q4_K_M`/`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `Q4_0`, `IQ*`, etc.) into FireWeb's page-aligned, zero-copy `mmap`- and DMA-ready `.fwb` (`FWB1`) binary format using **constant RAM (~16–32 MiB)** regardless of model size (7B, 27B, or 70B+ MoE).

---

## Why This Design Wins

1. **True Constant-Memory Streaming**:
   - `GgufFile::parse` reads only the GGUF header, metadata KV pairs, and tensor descriptors.
   - `convert_gguf_to_fwb` streams tensor payloads through a single reusable buffer (`--buf-mb 8`, default 8 MiB + 8 MiB `BufWriter`), never loading the model into RAM.
   - Works comfortably on 16 GB RAM even for 27B–70B+ models.
2. **Execution-Order Tensor Reordering**:
   - During streaming conversion, tensors are reordered from arbitrary GGUF order into optimal inference order:
     - **Global hot tensors** (`layer_id = -1`): `token_embd`, `output_norm`, `lm_head`
     - **Layer `0 .. N-1`** sequentially:
       1. `AttnNorm`, `AttnQkv`, `AttnOutput`, `FfnNorm` (hot, pinned/prefetched first)
       2. `MoeRouter` + `MoeSharedExpert` (always active) or `FfnDense`
       3. `MoeExpertGate`, `MoeExpertUp`, `MoeExpertDown` grouped contiguously by `expert_id` (`0 .. E-1`) so cold-expert streaming reads a single contiguous range per expert.
3. **Zero-Copy `mmap` & Page-Aligned PCIe DMA**:
   - Every tensor payload is aligned to `header.alignment` (default **4096 bytes**, OS page & GPU DMA friendly).
   - Fixed-size C-layout index records (`FwbHeader` = 128B, `FwbLayerEntry` = 64B, `FwbTensorEntry` = 96B) allow direct zero-copy casting/reading.
4. **Full MoE & Tokenizer First-Class Support**:
   - Extracts and indexes `expert_count`, `expert_used_count`, `expert_shared_count`, `expert_feed_forward_length`, and per-layer `hot_bytes` vs `dense_ffn_bytes` vs `moe_routed_bytes`.
   - Splits `tokenizer.*` metadata into a dedicated fast-load binary section (`tokenizer_offset`), so the runtime never scans general metadata to initialize the tokenizer.
5. **Preserves Exact Quantization Quality**:
   - Zero re-quantization loss: preserves `Q4_K` (`Q4_K_M`), `Q6_K`, `Q8_0`, `F16`, `BF16`, etc. bit-for-bit, with optional per-tensor CRC32 (`--crc32`) and `--verify` round-trip check.

---

## `.fwb` (`FWB1`) Binary Layout

```text
+-------------------------------------------------------------------+
| 0x0000 .. 0x0080  FwbHeader (128 bytes, 2x 64B cache lines)       |
|   magic="FWB1", version=1, flags, alignment=4096, arch_id,        |
|   n_layers, n_experts, n_experts_used, n_shared_experts,          |
|   vocab_size, header_crc32, tensor_count, section offsets/sizes   |
+-------------------------------------------------------------------+
| metadata_offset   Metadata KV Section (non-tokenizer GGUF KVs)    |
+-------------------------------------------------------------------+
| tokenizer_offset  Tokenizer Section (vocab, scores, merges, etc.) |
+-------------------------------------------------------------------+
| layer_index_offset Layer Execution Plan Table (64B * (n_layers+1))|
|   layer_id, first_tensor_idx, tensor_count, flags,                |
|   data_offset_start..end, hot_bytes, dense_ffn_bytes, moe_bytes   |
+-------------------------------------------------------------------+
| tensor_index_offset Tensor Descriptor Table (96B * tensor_count)  |
|   + UTF-8 Name Pool                                               |
|   Each entry: name_offset/len, ggml_type, dims[4], layer_id,      |
|   expert_id, role, flags, crc32, data_offset, byte_size,          |
|   quant_block_elems, quant_block_bytes                            |
+-------------------------------------------------------------------+
| data_offset (4096-byte aligned)                                   |
|   Tensor payloads in execution order, each padded to `alignment`  |
+-------------------------------------------------------------------+
```

---

## CLI Usage

```powershell
cd arena/conv-rust
cargo build --release

# Convert GGUF v3 -> .fwb with 4096B page alignment, 8 MiB stream buffer, and verification
cargo run --release -- convert model.gguf model.fwb --align 4096 --buf-mb 8 --verify

# Inspect .fwb or .gguf (architecture, MoE stats, quant breakdown, layer memory plan)
cargo run --release -- inspect model.fwb

# Verify byte-exact tensor payloads and alignment
cargo run --release -- verify model.gguf model.fwb

# Run built-in synthetic MoE benchmark (Q4_K, Q6_K, Q8_0, F16 + tokenizer)
cargo run --release -- bench --size-mb 256 --buf-mb 8
```
