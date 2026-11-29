# FireWeb — Полный статус проекта

> Дата: после интеграции MoE + single-`.fwb` slab + Q8 KV. Железо: RTX 3050 8GB (sm_86, ~201-224 GB/s GDDR6), Rust nightly 1.102.

## 1. Что это

Инференс-движок LLM на чистом Rust + ручной PTX через `nvcuda.dll` (ноль CUDA toolkit, JIT на sm_86). Цель — догнать/обойти llama.cpp (Ollama) и vLLM при Q4_K_M.

**Текущие числа (GPU свободен, 200-400 tok decode):**
- **Qwen3-4B Q4_K_M compact: ~76–77 tok/s** decode, load **~1.2–2.1s** (Q8 KV path)
- **Ling-3.0-tiny Q4_K_M (MoE): ~219–220 tok/s**, load **~4s**
- Ollama: Qwen3-4b ~65.7 tok/s (ctx4096, 100% GPU), Ling ~127 tok/s
- **We beat Ollama: Ling +73%, Qwen +17%**
- Ling VRAM: 4695 MiB peak (−124 MiB от UVA-выноса token_embd)
- Теоретический потолок dense ~2.3GB/токен @ ~180GB/s effective ≈ 78 tok/s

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

- Qwen3-4B: пик **3643 MiB** (веса ~2.4GB + KV **Q8_0 ~300MB** + контекст/драйвер)
- **Q8 KV cache**: `kv_is_q8=true` по умолчанию для dense grouped-attn моделей (hd%64, q/k-norms на всех слоях). ~34B/32 elems vs 64B f16 → −270MiB @seq4096. Отключение: `FIREWEB_KV_F16=1`. Гибридные (Ling KDA/MLA) — f16.
- `PinnedDevBuf` (UVA host-mapped) реализован и протестирован — для untied `token_embd` (~130MB на Ling), **ещё не подключён** (`embd_host_dev`/`embd_is_tied` — поля-заготовки).
- Tied embd dedup: `embed_q4_fwb_f32` читает lm_head напрямую — `embd_raw` не дублируется в RAM для Q4K-моделей.

## 4. Архитектура decode

- **CUDA graph**: N-step unrolled (batch 16/8) — весь decode (embed_q4_k → forward → norm → lm_head → argmax → store_tok ring) в одном graph, host делает только write_iop_pinned + launch + sync. `iop_step_bump` инкрементит pos/seq_len на device между шагами.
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

**Decode:**
1. Attention `gqa_attn_gqa_*` — bank conflicts hd=128 V-phase, warp-split dots, f16 smem (~0.2ms/токен, +1.5-2 tok/s)
2. GEMV mrp running-pointer (−regs → occupancy), split-K для wo/w_down
3. gqa_merge stride/v4 loads, argmax penalty fast-path

**VRAM:** `embd_host_dev` PinnedDevBuf для untied embd (−130MB Ling), KV→int8-per-channel (−270MB, <0.5% потерь, отложено), арена мелких аллокаций.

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

1. **Attention rewrite** — самый большой оставшийся decode-резерв.
2. **embd_host_dev** — маленький, −130MB VRAM на untied-моделях.
3. **Batched prefill** — если важен TTFT на длинных промптах.
4. Ling vs Ollama gap (69 vs 127) — профилировать MoE expert path.
