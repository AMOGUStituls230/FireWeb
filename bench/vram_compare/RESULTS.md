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
