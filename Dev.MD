# FireWeb Developer & Architecture Guide (`Dev.MD`)

This document explains how the **FireWeb** inference engine, desktop app, and Python bindings are structured so contributors can navigate, profile, and modify the codebase safely.

---

## 1. Workspace & Repository Layout

| Component | Path | Purpose |
|---|---|---|
| **CUDA Engine** (`kern-rust-cuda`) | [`crates/fireweb-cuda/`](crates/fireweb-cuda/) | Pure-Rust CUDA driver (`nvcuda.dll` / `libcuda.so`) + hand-written PTX kernels, Ping-Pong CUDA graphs, prefill, CLI & `serve` daemon |
| **Desktop App** (`fireweb-app`) | [`crates/fireweb-app/`](crates/fireweb-app/) | Native `eframe`/`egui` desktop UI with live `SREQ` streaming, parameter sliders, sessions, and `.md` export |
| **Hybrid Planner** (`fireweb-hybrid`) | [`crates/fireweb-hybrid/`](crates/fireweb-hybrid/) | Hardware probing, `.fwb` metadata, and CPU+GPU offload scheduling for oversized / MoE models |
| **SIMD CPU Kernels** (`fireweb-simd`) | [`crates/fireweb-simd/`](crates/fireweb-simd/) | AVX2/FMA CPU kernels & thread pool for hybrid RAM+VRAM execution |
| **Mmap & Repack** | [`crates/fireweb-mmap/`](crates/fireweb-mmap/), [`crates/fireweb-repack/`](crates/fireweb-repack/) | Zero-copy `.fwb` memory mapping and weight repacking |
| **Python Package** | [`python/fireweb/`](python/fireweb/) | `FireWebTokenizer`, `RustEngineSession` (`SREQ` streaming & `REQ`), CLI |
| **Benchmarks** | [`bench/decode_bench.py`](bench/decode_bench.py) | Throughput & quality regression harness |

---

## 2. Core CUDA Engine (`crates/fireweb-cuda/src/`)

### 2.1 Driver & PTX (`cuda.rs`, `ptx.rs`)
- **`cuda.rs`**: Direct FFI bindings to the CUDA Driver API (`cuInit`, `cuCtxCreate`, `cuModuleLoadDataEx`, `cuLaunchKernel`, `cuStreamBeginCapture`, `cuGraphInstantiate`, `cuGraphLaunch`, `cuFuncSetAttribute` including `set_preferred_smem_carveout(100)`). No `nvcc` or `cudart` runtime dependency is required at run time.
- **`ptx.rs`**: Hand-written PTX kernels compiled once at startup via `ctx.load_ptx(&ptx::all_ptx())`:
  - **GEMV**: `gemv_q4_fwb_mrp` / `gemv_q4_fwb_mr` / `gemv_q4_fwb_mrp_dp4a` / `gemv_q4_fwb_mrp_d1_persist`
  - **Attention**: `gqa_attn_gqa_merged_f16` (split-K + online softmax merge in one kernel), `gqa_attn_gqa_f16`, `gqa_attn_gqa_q8` (optional Q8 KV), `mla_attn_f16_sp` / `mla_attn_f16_spw` (MLA)
  - **RoPE & KV**: `qk_rope_kv_f16`, `qk_rope_kv_batch_f16` (batched prefill)
  - **Sampling**: `argmax` with optional repetition penalty (`counts_dev`) and n-gram ban list (`ban_dev`), plus `tok_step_epilogue` (writes token to `ring_dev`, updates `tok_dev`, increments `iop` position/seq_len on-device).

### 2.2 Model Execution (`model.rs`)
- **`forward_token_impl`**: Executes one decode step across all layers:
  - Hoists per-token flags (`group_attn`, `attn_splits`, `mla_splits`, `persist_rms`) out of the layer loop.
  - Supports **Standard GQA**, **MLA** (`DeepSeek`-style), **KDA** (linear/hybrid attention), and **MoE** (`n_experts > 0`, `top_k` routing).
  - **`attention_splits(max_seq)`**:
    - `<= 640` → `4` splits
    - `641..=2560` → `5` splits
    - `> 2560` → `16` (`ATTENTION_SPLITS_MAX`)
    - Overridable via `FIREWEB_ATTN_SPLITS`.
- **KV Cache**: Uncompressed **FP16** by default; optional Q8 KV compression (`kv_is_q8`) is kept separate as an opt-in path.

### 2.3 Runner, GraphCache & Ping-Pong CUDA Graphs (`run.rs`)
- **`Runner<'a>`** owns the `CudaStream`, `ev_a`/`ev_b` events, `GraphCache` (`RefCell<GraphCache<'a>>`), and device/pinned staging buffers (`tok_dev`, `tok_pin`, `ban_dev`, `ban_pin`, `counts_dev`).
- **Double-Buffered Ping-Pong CUDA Graphs (`DecodeGraphSet`, `PingSlot`)**:
  - `slots[0]` and `slots[1]` each hold their own `ring_dev`/`ring_pin` (`graph_batch * 4` bytes, default `graph_batch = 8`) and a `Vec<(u32, CudaGraphExec)>` keyed by `splits_bucket`.
  - Removing host `set_iop` from inside the captured graph (updating `iop` on-device via `tok_step_epilogue`) lets `slot 0` and `slot 1` execute back-to-back on the GPU stream with zero WDDM inter-batch bubble while the CPU reads & streams finished tokens from the completed slot.
  - On the very first batch (`out.is_empty()`), only `slot 0` is launched so short replies (`<= 8` tokens) do not waste a speculative `slot 1` batch; multi-batch replies immediately fill both slots.
- **`Runner::warmup_graphs(&self, kernels)`**:
  - Called in `cmd_run` and `cmd_serve` before `READY`.
  - Pre-allocates `tok_out`, `ring_dev`/`ring_pin`, `toks_dev`/`toks_pin` and pre-captures `slots[0]` & `slots[1]` for `rep_penalty = 1.0` and `1.06` across all reachable `attention_splits` buckets (`4`, `5`, `16`), plus `ChunkGraph` (`m=8`, `m=4`) for batched prefill.
  - Eliminates first-request capture latency and mid-generation stalls when crossing `seq = 640` or `seq = 2560` in long-context decode.

### 2.4 VRAM-Only vs CPU+GPU Hybrid
- **Dense models fitting in VRAM** (e.g., `Qwen3-4B-Q4_K_M`, `~3.64–3.8 GiB` with `4096` FP16 KV): weights & KV stay 100% in VRAM (`224 GB/s` GDDR6 on RTX 3050). CPU runs concurrently for `.fwb` loading/repacking, tokenization, and live `SREQ` token streaming while GPU executes Ping-Pong graphs.
- **Oversized / MoE models**: `embd_host_dev` (UVA) and `fireweb-hybrid` + `fireweb-simd` (AVX2) offload cold/excess layers to system RAM.

---

## 3. Daemon Protocol (`cmd_serve` in `main.rs`)

`kern-rust-cuda serve <model.fwb> [--seq N] [--threads N]`
1. Prints diagnostics, warms up CUDA graphs (`warmup_graphs`), then prints `READY`.
2. Accepts line commands on `stdin`:
   - `REQ <max_tokens> <rep_penalty> <no_repeat_ngram> <id0,id1,...>` → returns `OK <n> <tps> <out0,out1,...>`
   - `SREQ <max_tokens> <rep_penalty> <no_repeat_ngram> <id0,id1,...>` → streams `TOK <tid>` per token, ending with `OK <n> <tps>`
   - `QUIT` → clean shutdown
3. **Prefix KV Reuse**: Non-hybrid models track `kv_valid` across turns and pass `skip` to `generate_prefixed_stream` so shared conversation prefixes are not re-prefilled.

---

## 4. Desktop App (`crates/fireweb-app/src/`)

- [`config.rs`](crates/fireweb-app/src/config.rs): Persistent JSON config (`rep_penalty`, `no_repeat_ngram`, `max_seq`, `threads`, `system_prompt`, `max_tokens`, `agent_steps`) with backwards-compatible field merging.
- [`gen.rs`](crates/fireweb-app/src/gen.rs): Manages `ServeProcess` (`spawn_with_threads`, `request_stream_opts` over `SREQ`).
- [`main.rs`](crates/fireweb-app/src/main.rs): `eframe` UI with `Msg::ChatDelta` live streaming, collapsible top `Params ▼/▲` slider bar (`Max tokens`, `Context`, `Rep penalty`, `N-gram`), `Clear`, `Export .md`, and full `Settings` tab.

---

## 5. Building & Testing

```powershell
# Release build
cargo build --release --workspace

# All Rust unit & integration tests
cargo test --workspace --release

# Kernel verification suite (42 checks)
.\target\release\kern-rust-cuda.exe verify_kernels

# Python unit tests
python -m unittest discover -s python/tests -p "test_*.py"

# Quality & throughput benchmark
python bench/decode_bench.py quality --model qwen --preset short --reps 1
```
