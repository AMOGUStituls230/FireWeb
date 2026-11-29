# VRAM + tok/s raw comparison — 2026-11-29, RTX 3050 8GB, GPU free

Prompt: "Explain the difference between TCP and UDP in two sentences."
Decode tokens: 256 (llama.cpp/FireWeb); Ollama Ling stopped at 155 (EOS).
All numbers from raw logs in `logs/`; nvidia-smi sampled ~150ms during runs.

| Engine | Model | Decode tok/s | VRAM peak MiB | VRAM base MiB |
|---|---|---|---|---|
| llama.cpp b12833 (llama-cli, -ngl 99, default ctx) | Qwen3-4B-Q4_K_M.gguf | 65.5 | 6735 | 503 |
| llama.cpp b12833 (llama-cli, -ngl 99, default ctx) | Ling-3.0-tiny-Q4_K_M.gguf | 139.0 | 6161 | 493 |
| Ollama 0.40.16 (ctx=4096) | qwen3:4b | 62.99 | 3366 | ~500 |
| Ollama 0.40.16 (ctx=4096) | ling3-tiny | 123.44 | 5215 | ~490 |
| **FireWeb kern-rust-cuda** | Qwen3-4B compact .fwb | **74.45** | **2945** | 479 |
| **FireWeb kern-rust-cuda** | Ling-3.0-tiny compact .fwb | **214.17** | **4821** | 523 |

## Caveats (raw facts)

- llama-cli entered interactive chat mode; "Generation: X t/s" is its own decode metric. Its VRAM peak is inflated by default context size (no --ctx-size flag passed) — f16 KV at large default ctx.
- Ollama Ling hit EOS at 155 tokens; tok/s is eval_count/eval_duration from /api/generate.
- FireWeb tok/s = binary's own "Generated N tokens in Xs" (includes ~4-token prefill, negligible).
- Ollama models unloaded (`ollama stop`) before each subsequent run; VRAM base ~470-520 MiB = desktop.
- llama.cpp GGUF files: arena/api-bench/models/Qwen3-4B-Q4_K_M.gguf, ~/.lmstudio Ling Q4_K_M.gguf.

## Round 2 — max_tokens=8192, ctx=4096 everywhere (logs8192/)

Raw logs: `logs8192/`. FireWeb now stops cleanly at the KV boundary
(`pos < max_seq` guard in all decode loops — previously it ran past ctx
and degenerated into repetition loops).

| Engine | Model | Decode tok/s | Tokens | VRAM peak |
|---|---|---|---|---|
| llama.cpp b12833 | Qwen3-4B | 59.5 | ~4.1k (ctx full) | 3833 MiB |
| llama.cpp b12833 | Ling-3.0-tiny | 118.4 | ~4.1k | 5341 MiB |
| Ollama | qwen3:4b | 49.08 | 5858 eval | 3519 MiB |
| Ollama | ling3-tiny | 115.25 | 4054 eval | 5415 MiB |
| **FireWeb** | Qwen3-4B | **49.28** | 4070 (ctx full) | ~3.0 GB |
| **FireWeb** | Ling-3.0-tiny | **214.07** | 4071 (ctx full) | ~4.9 GB |

Notes:
- At full 4k context Qwen dense is attention-bound: FireWeb ≈ Ollama
  (49.3 vs 49.1), llama.cpp leads at 59.5. `FIREWEB_ATTN_SPLITS=8` does
  not help (49.10 — neutral).
- Ling MoE: FireWeb **+86% vs Ollama**, **+81% vs llama.cpp** at long ctx.
- Short-ctx decode (typical chat, <1k ctx) remains: Qwen ~74 vs ~63-66,
  Ling ~214-220 vs ~123-139.
