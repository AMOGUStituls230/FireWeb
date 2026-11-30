# FireWeb — Local AI. Raw Speed. Zero Cloud.

[![FireWeb Demo](promo.gif)](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_en.mp4)

> **Video with Voiceover:** 🇺🇸 [English](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_en.mp4) · 🇷🇺 [Русский](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_ru.mp4) · 🇨🇳 [中文](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_zh.mp4)

FireWeb is a **hand-tuned CUDA inference engine** for local LLMs. No cloud. No subscriptions. Your GPU, your model, your speed.

## The numbers (RTX 3050 8GB, Q4_K_M, ctx=4096, FP16 KV, real chat)

![Decode speed](assets/speed.png)

| Model | FireWeb | Ollama | llama.cpp | vs Ollama |
|---|---|---|---|---|
| **Qwen3-4B** | **80.0 tok/s** | 63.0 | 65.5 | **+27%** |
| **Ling-3.0-tiny (MoE)** | **220.0 tok/s** | 123.4 | 139.0 | **+78%** |

![VRAM footprint](assets/vram.png)

FireWeb uses **less VRAM than Ollama** on the same model (3.3 GB vs 3.6 GB on Qwen3-4B) — single-file `.fwb` format with embedded GPU-ready weights, FP16 KV cache, and UVA streaming for embeddings.

## What makes it fast (kernel-level, not config tricks)

- **Hand-written PTX kernels** for every hot path: Q4 GEMV, grouped attention, MLA, KDA, MoE routing
- **Warp-private attention** — no block barriers, zero shared-memory staging stalls
- **Fused kernels**: QK-norm + RoPE + Q8 KV write in one launch
- **Single `.fwb` file** — weights, slabs and metadata in one container, ~1s load
- **`.gguf` auto-conversion** — point the GUI at any GGUF and it becomes `.fwb`

## The app

Minimalist desktop GUI (Ollama-style, but faster underneath):

- **Chat mode** — streaming replies, model picker, conversation history
- **Agent mode** — tool use, working-folder selection, **strict** (approve every risky action) or **full access** modes
- **MCP support** — plug in any MCP server, tools appear automatically
- **Web search** — DuckDuckGo built in
- **Customizable** — themes, accent colors, background images, generation settings
- **Auto-deps** — missing Python packages install themselves on first launch

## Try it

```bash
pip install -e python
fireweb run models/Qwen3-4B-Q4_K_M.compact.fwb -p "Your question" --engine rust --max-tokens 200
```

Or grab the one-click `.exe` from **Releases** — it bundles the engine and GUI.

---

*Slogan: Local AI. Raw speed. Zero cloud.*
