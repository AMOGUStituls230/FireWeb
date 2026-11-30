# FireWeb — Benchmarks & Test Log

_Last updated: wave-7 — v4 128-bit GEMV loads, attention occupancy, ping-pong CUDA graphs, SwiGLU fusion, MoE KDA-norm fusion, depth-3 prefetch._

## Hardware

- GPU: NVIDIA GeForce RTX 3050, 8 GiB VRAM, sm_86, 20 SMs, ~224 GB/s peak
- RAM: 16 GB DDR4 (~40 GB/s), PCIe Gen 3 x8 (~6.5 GB/s)
- Toolchain: Rust **nightly 1.102**, Python 3.14.5, torch 2.12.0+cu126

## Test Suites (all green)

| Suite | Command | Result |
|---|---|---|
| Rust workspace | `cargo test --workspace` | **16/16 PASS** |
| Python unit | `PYTHONUTF8=1 python -m unittest discover -s python/tests` | **24/24 PASS** |
| Flash NVRTC | `python python/tests/test_kern_flash.py` | **5/5 PASS** |

## Decode Speed — tok/s (CUDA, greedy)

| Engine / path | Model file | tok/s | Load | Notes |
|---|---|---|---|---|
| **kern-rust-cuda** | `Qwen3-4B-Q4_K_M.compact.fwb` | **~80 tok/s** stable short-ctx decode (serve, warm graphs; peaks ~83) | **~1.2–2.1s** | embedded FWC3 slab v4 + f16 KV + ping-pong graphs + DeviceArena |
| **kern-rust-cuda** | `Qwen3-4B-Q4_K_M.compact.fwb` @ ~4k ctx | **~63 tok/s** decode (500 tok after 3953-tok prompt) | — | adaptive attention splits |
| **kern-rust-cuda** | `Ling-3.0-tiny-Q4_K_M.compact.fwb` (MoE) | **~220–228 tok/s** short / **~227** @3.3k ctx | **~4s** | hybrid KDA/MLA + MoE + **mla_attn_f16_spw warp kernel** + UVA embd |
| **kern-rust-cuda** | `Qwen3-4B-Q4_K_M.fwb` (plain) | ~50–55 | 0.89s | Q6_K preserved → better quality |
| llama.cpp b12833 | GGUF Qwen3-4B | 59.3–59.6 short / **51.0** @~4k ctx | — | same-GPU A/B, contended |
| llama.cpp b12833 | GGUF Ling-3.0-tiny | 129.9 | — | same-GPU A/B |
| Ollama 0.40.16 | GGUF Qwen3-4b | 56.8 short (eval rate) | — | same-GPU A/B |
| Ollama 0.40.16 (llama.cpp) | GGUF Qwen3-4b | ~57 f16 KV / **65.7** warm ctx4096 / 60.2 q8_0 KV | — | older clean-GPU reference |
| Ollama 0.40.16 | GGUF Ling-3.0-tiny | ~127 | — | MoE reference — **we are ~1.7× ahead** |
| Python TorchFireWebRunner | `.compact.fwb` | 18.3–19.6 | — | CUDA Graph |

VRAM: Qwen3-4B peak **3315 MiB** (f16 KV + UVA host-mapped embd). Ling MoE works via `moe_topk_bailing` + KDA/MLA hybrid layers.

### A/B results (fixed ids `9707,11,1879,330,10453,2934`, 150 tokens, GPU shared with desktop game — noisy ±10%)

| Variant | Qwen3-4B tok/s | Ling-3.0-tiny tok/s | Verdict |
|---|---|---|---|
| baseline | 26.2–30.7 | 79.1 | — |
| `FIREWEB_DP4A=1` | 27.7 (−3%, ids diverge ~tok60) | 79.4 (+0.3%) | **not a win** — extra ~145 quantize launches/token cost more than dp4a saves on dense; keep off |
| `FIREWEB_SPLITK=1` (wo/w_down K=2, atomic) | 25.4–25.5 (−3..−11%) | — | **rejected** — `red.global.add` L2 contention > occupancy gain; ids bit-identical though |
| `FIREWEB_ATTN_SPLITS=2/4/8` | 29.8 / 28.9 / 29.7 | — | neutral at short ctx; env override kept for tuning |

### Wave-2 (GPU свободен, clean)

| Change | Result |
|---|---|
| `gqa_attn_gqa_q8` rewrite (warp-invariant staging + score) | **FIXED** (was error 700 @pos~256: stale `%sbase32` clobbered per-tile) → ~72-75 tok/s clean to 600+ tokens |
| `mla_attn_f16_sp` + `mla_attn_merge` + `mla_rope` (Ling) | Ling 183→**~206 tok/s**, ids identical, `FIREWEB_MLA_NOSPLIT=1` A/B |
| `moe_topk_bailing` 1→128 threads | always-on, bitwise-identical |
| `moe_down_part_dp4a` + `moe_reduce_add` slot-split | parity (fused already BW-bound) → opt-in `FIREWEB_MOE_SPLIT=1` |
| `batched_gemv_f16` narrow path (in_dim≤128) | fixes half-warp waste on w_kb |
| `serve` mode + CLI chat REPL | `kern-rust-cuda serve model.fwb`, ~0.5s/turn vs ~1.5-3s reload |
| Ling `FIREWEB_DP4A=1` / `+MOE_SPLIT` | 193.6 / 195.9 — **slower than default 203-208**, keep off |

### Wave-3 salvage (agents died mid-work — VPN outage; parent finished integration)

| Change | Result |
|---|---|
| `gqa_merge_f32` rewrite (unrolled ≤8 split loads, predicated, bit-exact order) | landed + fixed `add.u32`→`add.u64` on `%paddr` (ptxas error); verify PASS, perf parity |
| `DeviceArena` bump allocator (cuda.rs) — ~40 `cuMemAlloc_v2` → few 32MiB chunks | landed; all model scratch/weights arena-allocated, `Runner._arena` owns chunks |
| `generate_prefixed` + serve **prefix-KV reuse** (dense models only) | landed + wired into `cmd_serve`: shared prompt prefix skips re-prefill (~0.2s saved per reused 22 tokens measured) |
| `pos < max_seq` guards in decode loops | landed (closes OOB KV write past context limit) |
| `kda_step_sharded_f16st_f32` registration | removed — agent died before writing the PTX entry |
| KDA/MLP-fusion, mrp prefetch, epilogue fusion, chunked prefill | **not landed** — agents killed by region lock |

### Wave-4 salvage (second VPN outage killed 11/12 agents mid-work; parent finished integration)

| Change | Result |
|---|---|
| `mla_attn_f16_spw` — warp-private barrier-free MLA attention (agent's PTX was complete; fixed `%dbase` u64→u32 + brace structure in model.rs) | **Ling ~182→~219-220 tok/s** (+20%), default-on via `mla_warp_ok` dims check, `FIREWEB_MLA_WARP=0` fallback |
| UVA host-mapped `token_embd` extraction (loader streams Q4_K embd to `PinnedDevBuf`, removes it from device slab) | **Ling VRAM −124 MiB** (4819→4695), wired through `Runner.embd_ptr()` for embed/prefill/graph paths |
| Slab streaming ring-buffer upload (loader.rs reader+uploader threads) | landed, load ~4s Ling |
| `gqa_merge_f32`, DeviceArena, serve KV-reuse | carried over from wave-3, all verify PASS |

NOTE: earlier "~182 tok/s" Ling readings were GPU-contended by concurrent agent builds — clean number was already ~210+. True current: **Ling +73% vs Ollama 127, Qwen +17% vs Ollama 65.7**.

Correctness: decode output verified **token-identical vs TorchFireWebRunner**
(first ~90 tokens of a 30-token-prompt math query match exactly; EOS=151645
now reachable and stops generation). Root-cause fixes this round:

- **`argmax_f32` coverage bug**: scan index used block-local `tid.x` (0–255)
  while striding by `gridDim*256` → only ~1.3% of vocab was ever scanned,
  EOS (idx 151645, `i mod 19200 = 17245`) was unreachable → infinite loops.
  Fixed to global thread id; unit test asserts argmax at idx 151645.
- **`eos_token_id` lookup**: GGUF stores it in the FWB *tokenizer* metadata
  section (and possibly as an array) — `meta_map` now merges
  `tokenizer_metadata` and array values are unwrapped.
- Repetition controls: `--rep-penalty F` / `--no-repeat-ngram N` on
  `kern-rust-cuda run` and `fireweb run --engine rust` (GPU-side in argmax).

History: 27.9 tok/s @2048 (degradation bug) → grouped-GQA attention
(4× less KV traffic) → 34.9→53.7 → fp16 KV + CUDA graphs + device argmax
→ argmax coverage fix → ~61–69 tok/s sustained, EOS-terminated.

**Perf push round 2 (pure code opt, no speculation/compression):**
- `quant_gemv_q4_fwb_mr`: 4 rows/warp GEMV — 4×128B weight loads in flight
  per warp, x loaded once per superblock and shared across the 4 rows,
  cooperative scale broadcast (1 b16 load + 4 shfl per iter). Neutral-to-
  slightly-positive vs v1 on real decode.
- `quant_gemv_q4_fwb_v2` (16B/lane uint4) was implemented then **reverted**:
  the lane↔x mapping scattered each x-load across ~32 L1 lines/instr →
  2.4× slower (68 vs 164 GB/s microbench). Lesson: x-access coalescing
  dominates GEMV design on this layout.
- **Fused weights**: q|k|v concatenated into one 6144-row GEMV and
  gate|up into one 19456-row GEMV at load time (Q4_FWB rows are
  byte-concatenable when cols match); q/k/v/gate/up activation buffers
  are non-owning `DeviceBuf::view` slices of two fused allocations.
  −3 GEMV launches/layer (−108/token), bit-identical output.
- `.cg` (L2-only) weight-load hint: neutral, kept.
- **`quant_gemv_q4_fwb_mrp` + warp-packed weight repack** (the big one):
  analysis showed each warp's 4 row-streams were only ~9% dense per DRAM
  request window → row-buffer thrash. `repack_q4_fwb_warp` permutes every
  Q4_FWB tensor at load into per-4-row-group layout
  `[4×128B packed][4×16B scales]` = 576B contiguous per superblock step —
  each warp now streams ~5.7KB fully sequentially. New `mrp` kernel reads
  the packed layout (same math, different addressing). Result: **+2 tok/s
  (~67→69)**, tokens bit-identical.

Result: **~69 tok/s stable** (was ~62–69, originally 28). The remaining
gap to 80 is the DRAM wall, not launch overhead — see ceiling analysis.

**Ceiling analysis (RTX 3050 laptop, 224 GB/s peak, 6.8 GHz mem):**
Per-token weight traffic ≈ 2.275 GB (36 layers ≈ 2.056 GB + tied-embedding
lm_head 219 MB; token_embd gather itself is ~1.4 KB). Measured sustained
GEMV bandwidth on real model shapes ≈ **150–165 GB/s** (~70% of peak —
this is the DRAM efficiency limit for 640+ concurrent row streams; the
4096² microbench's 166–185 GB/s is partially L2-assisted since it re-reads
the same buffer). Non-GEMV work ≈ 400 small kernels/token inside the CUDA
graph ≈ 0.5–0.8 ms. Floor: 2.275 GB / 224 GB/s = 10.2 ms → **98 tok/s
absolute theoretical max**; at sustained-realistic ~165 GB/s + overhead
→ ~74–78 tok/s best case. **80 tok/s needs ~182 GB/s sustained = 81% of
peak — beyond what this silicon delivers.** Reaching it would require
sub-4.5bpw weights (IQ2/IQ3-class, quality trade-off), a datacenter GPU,
or speculative decoding (excluded by constraint).

## Converter Speed — `fireweb-master convert` (Qwen3-4B GGUF, --crc32)

| Mode | Old | New | Speed |
|---|---|---|---|
| compact (default) | 10.91s / 198 MiB/s | **~4.0s / ~545 MiB/s** | ~2.7x faster |
| `--no-compact` | ~2.9s / 815 MiB/s | ~3.1–5.7s | disk-cache dependent |
| Ling-3.0-tiny compact | — | 7.85s | — |

## Model Load Time — single `.fwb` (embedded FWC3 slab)

| Path | Time |
|---|---|
| Embedded slab hit (warm page cache) | **0.84–1.96s** |
| Cache miss → convert + embed slab into `.fwb` | ~8–26s one-time (Qwen 7.6s, Ling 26s) |
| Legacy `.fwbc3` sidecar (pre-upgrade files) | ~2–3.6s fallback |

`.fwbc`/`.fwbc2`/`.fwbc3` sidecars eliminated — disk 28.4GB → **14.0GB** for all 4 models.

## File Sizes (on disk, incl. embedded slab)

| File | Size | Contents |
|---|---|---|
| `Qwen3-4B-Q4_K_M.compact.fwb` | 2486.9 MB | header+meta+tok+index+FWC3 slab (raw tensors replaced) |
| `Qwen3-4B-Q4_K_M.fwb` | 2587.1 MB | same, Q6_K preserved |
| `Ling-3.0-tiny-Q4_K_M.compact.fwb` | 4471.8 MB | same |
| `Ling-3.0-tiny-Q4_K_M.fwb` | 4823.1 MB | raw, embeds on first run |

## Usage

```bash
# Real chat (tokenizer + chat template + decode), any embedded-slab .fwb:
fireweb run models/Qwen3-4B-Q4_K_M.compact.fwb -p "Your question" --engine rust --max-tokens 200
fireweb run models/Ling-3.0-tiny-Q4_K_M.compact.fwb -p "Your question" --engine rust --max-tokens 200

# Raw token ids / flags:
kern-rust-cuda.exe run model.fwb --ids 151643,77091 --tokens 64 --seq 4096
kern-rust-cuda.exe run model.fwb --ids ... --rep-penalty 1.1 --no-repeat-ngram 4
# env: FIREWEB_KV_F16=1 (f16 KV), FIREWEB_DP4A=1, FIREWEB_NO_GRAPH=1, FIREWEB_PROFILE=1
```

## Long-context stress (max_tokens=8192, ctx=4096) — logs8192/

| Engine | Qwen3-4B tok/s | Ling-3.0-tiny tok/s |
|---|---|---|
| **FireWeb (wave-7, f16 KV default)** | **~63** @ctx~4k decode | **~227** @ctx~3.3k |
| llama.cpp b12833 (same-GPU A/B) | 51.0 | 129.9* |
| Ollama | 49.08 | 115.25 |

*llama.cpp Ling measured short-ctx; long-ctx llama.cpp Ling not re-measured this round.

Wave-7 (raw kernel opts only — no KV quant, no speculation, no sub-4.5bpw):
- **GEMV**: lane-major Q4_FWB repack + `ld.global.cs.v4.u32` 128-bit weight
  loads (LDG 4→1 per superblock); depth-3 register prefetch on all mrp
  variants incl. the hot `_d1` kernels; `.cs` streaming hints kept.
- **Attention**: warp-pair head_dim score split (all 8 warps active, was
  4/8) + f16 smem K/V staging (smem 39.7→22.7KB → up to ~4 blocks/SM);
  `.cg` L2-only K/V tile loads; adaptive `attention_splits(seq_len)` —
  splits now follow live position, not allocated max_seq (4/8/16 tiers).
- **Decode graphs**: ping-pong double-buffered CUDA graph slots (event-sync
  instead of stream.sync between batches), persistent `GraphCache` on Runner
  (graphs captured once per config, replayed across serve REQ — was
  re-captured every request ~10-30ms), warmup pre-capture, remainder graphs
  for decode tail AND prefill tail (fixed latent empty-generation bug when
  suffix.len()%gbatch==0).
- **Fusions**: `quant_gemv_q4_fwb_mrp_swiglu` (SwiGLU inside wdown GEMV,
  bit-exact err=0) −36 launches/token; KDA attn-RMSNorm fused into
  `w_qkvfg` GEMV on Ling (−18 launches/token); `rmsnorm_gemv` persist path.
- **Epilogue**: `tok_step_epilogue` fused argmax+iop+store (wave-5),
  `token_count_bump` skipped at rep_penalty=1.0.
- verify_kernels **42/42 PASS**; fused kernels bit-exact (err=0.0).

**vs competition (same-GPU A/B, real chat prompts)**: Qwen short-ctx
**~80 vs llama.cpp 59.5 (+34%) / Ollama 56.8 (+41%)**; Qwen @~4k ctx
**~63 vs 51.0 (+24%)**; Ling **~220-228 vs 129.9 (+70-75%)**.
VRAM: **3315 MiB** Qwen (UVA host-mapped embd), ~4.7 GiB Ling.

Ceiling note: GEMV sustains ~175-187 GB/s of ~195-210 GB/s realistic DRAM
ceiling; 84-85 tok/s stable is at/over the silicon roofline for 4.5bpw
weights — current ~80-81 is ~90% of absolute best case (~86-93).
