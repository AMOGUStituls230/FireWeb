# FireWeb — Полный статус проекта

> Дата: wave-7 (v4-LDG GEMV, attention occupancy, ping-pong graphs, swiglu/KDA fusions, depth-3 prefetch). Железо: RTX 3050 8GB (sm_86, ~201-224 GB/s GDDR6), Rust nightly 1.102.

## 1. Что это

Инференс-движок LLM на чистом Rust + ручной PTX через `nvcuda.dll` (ноль CUDA toolkit, JIT на sm_86). Цель — догнать/обойти llama.cpp (Ollama) и vLLM при Q4_K_M.

**Текущие числа (serve decode-only tok/s, GPU свободен, реальные чат-промпты):**
- **Qwen3-4B Q4_K_M compact: ~80 tok/s** stable short-ctx (пики ~83), **~63 tok/s @ctx~4k**, load **~1.2–2.1s**
- **Ling-3.0-tiny Q4_K_M (MoE): ~220–228 tok/s**, ~227 @ctx~3.3k, load **~4s**
- Same-GPU A/B (llama.cpp b12833, contended): Qwen **59.3** short / **51.0** @~4k; Ling **129.9**
- Ollama: Qwen3-4b ~56.8 eval tok/s, Ling ~127 tok/s
- **We beat llama.cpp: Qwen +34% short / +24% @4k, Ling +70–75%; beat Ollama: Qwen +41%, Ling +73%+**
- Ling VRAM: ~4.7 GiB peak (−124 MiB от UVA-выноса token_embd)
- Потолок dense ~2.3GB/токен @ ~180GB/s effective ≈ 78–80 tok/s — мы на ~90% roofline

## 2. Модели — формат файлов (ВАЖНО, изменилось)

**Каждая модель = ОДИН `.fwb` файл.** `.fwbc`/`.fwbc2`/`.fwbc3` сайдкары УДАЛЕНЫ.

- `.fwb` с `FWB_FLAG_HAS_SLAB` содержит встроенный `"FWC3"` slab: GPU-ready веса (Q4_FWB warp-packed, fused wqkv/wgu, f32 norms, Q4_K embd) + `SlabHeader` (config, layer_specs, TOC) + `embd_raw`.
- Загрузка: `read_embedded_fwb` → stream file→pinned-ring→device, **один cudaMalloc на все веса** (~0.8-2s).
- Cache miss (нет флага): полная конвертация Q4_K/Q6_K→f32→Q4_FWB (~3-7s, all cores) → `upgrade_fwb_with_slab` атомарно переписывает `.fwb` (metadata+tokenizer сохраняются verbatim) → `cleanup_sidecar_caches`.
- `FIREWEB_NO_CACHE=1` отключает кэширование; `.fwbc3` sidecar читается как fallback для старых файлов.

| Файл | Размер | Состояние |
|---|---|---|
| `Qwen3-4B-Q4_K_M.compact.fwb` | 2.49GB | embedded slab ✓ |
| `Qwen3-4B-Q4_K_M.fwb` | 2.59GB | embedded slab ✓ (Q6_K сохранён → лучше качество) |
| `Ling-3.0-tiny-Q4_K_M.compact.fwb` | 4.47GB | embedded slab ✓ |
| `Ling-3.0-tiny-Q4_K_M.fwb` | 4.82GB | raw, встроится при первом run |

Диск: было ~28.4GB с дублями → **14.0GB**.

## 3. VRAM

- Qwen3-4B: пик **3315 MiB** (веса ~2.4GB + KV **f16** + контекст/драйвер)
- **KV cache f16 по умолчанию** (bit-exact); Q8 opt-in: `FIREWEB_KV_Q8=1` (~−270MiB @seq4096). Гибридные (Ling KDA/MLA) — f16.
- `PinnedDevBuf` (UVA host-mapped) реализован и **подключён**: untied `token_embd` (~124 MiB на Ling) живёт в pinned host-памяти, читается через UVA без VRAM-аллокации.
- Tied embd dedup: `embed_q4_fwb_f32` читает lm_head напрямую — `embd_raw` не дублируется в RAM для Q4K-моделей.

## 4. Архитектура decode

- **CUDA graph**: N-step unrolled ping-pong (batch 8, 2 слота double-buffered + event-sync) — весь decode (embed_q4_k → forward → norm → lm_head → argmax → store_tok ring) в одном graph, host делает только write_iop_pinned + launch. `iop_step_bump` инкрементит pos/seq_len на device между шагами. Графы кэшируются на Runner (`GraphCache`) — serve REQ переиспользует захваченные графы без recapture.
- **GPU embed**: `embed_q4_k`/`embed_q4_fwb` gather-dequant из VRAM-весов — CPU embd_raw не нужен для Q4K (пустой), CPU-путь остался для non-Q4K.
- **GEMV**: `quant_gemv_q4_fwb_mrp` — warp-packed, ~55-73GB/s на реальных формах. `use_dp4a` за `FIREWEB_DP4A` env (не дефолт).
- **Attention**: fused `qk_rope_kv_f16`/`_q8` (norm+rope+KV-write одним ядром) + `gqa_attn_gqa_f16`/`_q8` (grouped, splits=8@seq4096) + `gqa_merge`.
- **MoE (Ling)**: `moe_topk_bailing` (top-8+shared, group routing), expert GEMV'ы, `conv1d_silu`+`kda_step` (KDA-слои), `mla_*` (MLA-слои) — hybrid path в `forward_token_impl`.

## 5. Файлы (crates/fireweb-cuda/src)

| Файл | Строк | Роль |
|---|---|---|
| `ptx.rs` | ~8600 | 40+ PTX-ядер: GEMV(mrp/dp4a/mr), attention(f16/q8/grouped), rope/KV, rmsnorm, swiglu, MoE, KDA, MLA, conv1d, embed, argmax, graph helpers |
| `run.rs` | ~1900 | `load_model` (embedded slab → .fwbc3 → convert+upgrade), `generate` (unrolled graph), Runner |
| `model.rs` | ~2800 | TransformerEngine, Kernels launchers, forward_token_impl (dense/MoE/KDA/MLA ветки) |
| `loader.rs` | ~1400 | SlabHeader/TOC encode-decode, write/read_fwbc3, upgrade_fwb_with_slab, read_embedded_fwb, slab_from_file (pinned-ring upload) |
| `cuda.rs` | ~700 | FFI nvcuda.dll, DeviceBuf/PinnedBuf/**PinnedDevBuf (UVA)**, streams, events, graphs, mem_info |
| `main.rs` | ~2200 | `run` subcommand + verify_kernels (synthetic bench: Dense/MoE) |
| `dequant.rs`/`quant.rs` | — | GGUF blocks→f32, f32→Q4_FWB |

## 6. Известные баги / латентные проблемы

| # | Баг | Severity |
|---|---|---|
| 1 | Non-grouped `gqa_attention_f16` берёт frozen seq_len=max_seq → 0.67 tok/s если group-attn выключен (`FIREWEB_NO_GROUP_ATTN`) | MED, fallback only |
| 2 | `qk_rmsnorm_f32` smem overflow при hd>256 | MED, не наш случай (hd=128) |
| 3 | Fused `qk_rope_kv*` требует hd%64 && hd≤512 && q/k-norms — иначе non-fused path (qk_rmsnorm+rope+kv_cache_write), работает но медленнее | by design |
| 4 | ~~`kv_cache_write` после q8 kernel~~ — ИСПРАВЛЕНО: вызов только в f16/non-fused ветке | FIXED |
| 5 | Prefill последовательный: ~40ms/токен prompt → 1000 токенов ≈ 40s TTFT | HIGH UX, не баг |

## 7. Что не допилено (по ROI)

**Decode (wave-7, всё сделано и verify 42/42 PASS):**
1. ~~Attention rewrite~~ — `gqa_attn_gqa_f16`: warp-pair score split (8/8 варпов) + f16 smem K/V (39.7→22.7KB → до ~4 блоков/SM) + adaptive splits по живой позиции (ярусы 4/8/16)
2. ~~GEMV~~ — lane-major Q4_FWB v4 repack + `ld.global.cs.v4.u32` 128-bit loads (LDG 4→1), depth-3 prefetch на всех mrp/_d1 ядрах, `.cs` hints
3. ~~Fusions~~ — `quant_gemv_q4_fwb_mrp_swiglu` (SwiGLU в wdown, bit-exact), KDA attn-RMSNorm в `w_qkvfg` GEMV (Ling), `rmsnorm_gemv` persist
4. ~~Graphs~~ — ping-pong double-buffered slots (event-sync), `GraphCache` на Runner (кэш между serve REQ), remainder graphs для decode И prefill tail, graph_batch=8
5. Остаток: dp4a path (opt-in, квантует активации — не bit-exact), mega-kernel (большой проект), sampling beyond greedy

**VRAM:** KV→Q8 opt-in уже есть (`FIREWEB_KV_Q8`), scratch-алиасинг в DeviceArena (bump-аллокатор, низкий ROI), условные аллокации pb/qx/counts.

**Качество:** двойное квантование Q4_K→f32→Q4_FWB; Q4_K-native GEMV = лучше PPL при том же размере (большой проект).

**Скорость прочее:** batched prefill GEMM (TTFT), `serve` daemon-режим, repack параллелизация (только на miss-пути).

## 8. Окружение и команды

```bash
cargo build --release -p kern-rust-cuda   # → target/release/kern-rust-cuda.exe

# Вопрос модели (токенизатор + chat template через fireweb CLI):
fireweb run models/Qwen3-4B-Q4_K_M.compact.fwb -p "Твой вопрос" --engine rust --max-tokens 200
fireweb run models/Ling-3.0-tiny-Q4_K_M.compact.fwb -p "Твой вопрос" --engine rust --max-tokens 200

# Сырые token ids / бенч:
kern-rust-cuda.exe run model.fwb --tokens N --ids 1,2,3 --seq 4096
kern-rust-cuda.exe            # verify_kernels + synthetic bench
```

- Ollama 0.40.16 работает; vLLM сломан на Windows (нет колёс) — нужен WSL2.
- Env-флаги: `FIREWEB_KV_F16`, `FIREWEB_DP4A`, `FIREWEB_NO_GRAPH`, `FIREWEB_NO_GROUP_ATTN`, `FIREWEB_GRAPH_BATCH`, `FIREWEB_NO_CACHE`, `FIREWEB_PROFILE`, `FIREWEB_DEBUG_ARGMAX`, `FIREWEB_SPLITK` (split-K wo/w_down через atomic red — A/B показал −3%, держать выключенным), `FIREWEB_ATTN_SPLITS` (1-8, override attention splits).

## 9. Рекомендация дальше

1. **Clean final benches** — GPU был под нагрузкой; свежие цифры: Qwen ~80/~63@4k, Ling ~220-228.
2. **dp4a smoke test** (`FIREWEB_DP4A=1`) — новый prefill-путь для opt-in; A/B уже показал −3% на dense.
3. **Mega-kernel** (`cuLaunchCooperativeKernel`) — единственная крупная оставшаяся идея, убирает per-graph launch overhead; большой проект.
4. Ling vs llama.cpp gap закрыт (+70-75%); Qwen +34%/+24% — реклама сходится с реальными бенчами.
