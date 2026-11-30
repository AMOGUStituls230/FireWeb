# FireWeb

**High-speed 4/6/8/16-bit MoE & Dense LLM Inference Engine (`.fwb`) for Consumer GPUs (8 GB VRAM + 16 GB RAM)**

[![FireWeb Promo Preview](marketing/promo.gif)](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_en.mp4)

> **Watch with Voiceover & Audio (1-click direct playback):**  
> 🇺🇸 [English (`promo_en.mp4`)](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_en.mp4) ·
> 🇷🇺 [Русский (`promo_ru.mp4`)](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_ru.mp4) ·
> 🇨🇳 [中文 (`promo_zh.mp4`)](https://raw.githubusercontent.com/AMOGUStituls230/FireWeb/main/marketing/promo_zh.mp4)  
> *(Tip for inline GitHub MP4 player with sound: drag `marketing/promo_*.mp4` into any GitHub Issue/PR draft and paste the generated `https://github.com/user-attachments/assets/...` URL on its own line below.)*
>
> **Architecture & Contributor Guide:** [Dev.MD](Dev.MD)

FireWeb is a unified Rust + CUDA/PTX + AVX2 SIMD + Python (`transformers`-compatible) inference engine designed to run large Dense (up to 27B) and Mixture-of-Experts (MoE, 30B+) models on consumer hardware like an **NVIDIA RTX 3050 8 GB + 16 GB DDR4 RAM** without quality-destroying 1–3 bit quantization.

---

## Key Features

- **`FireWebMaster` (`4bit.gguf -> FireWebMaster -> 4bit.fwb`)**: Streaming Rust GGUF v2/v3 converter (`crates/fireweb-master`) with **compact mode ON by default** (Q6_K -> Q4_K 4.5-bit repack, `-7..-9%` size; `--no-compact` for bit-exact), parallel payload streaming (~4 workers, ~2.7x faster), hardware CRC32 (`crc32fast`), execution-order tensor reordering, 4096-byte page alignment for zero-copy `mmap`, MoE expert grouping, and a dedicated tokenizer section.
- **Bit-Exact SoA Superblock Repacking (`crates/fireweb-repack`)**: 128-byte-aligned Structure-of-Arrays (`FWB_Q4K_SB`, `FWB_Q6K_SB`, `FWB_Q8_0_SB`) and 4 KiB MoE tensor slicing (`FWBM`) for coalesced GPU warp loads (`0` ULP error).
- **Hybrid VRAM+RAM Split Execution (`crates/fireweb-hybrid`, `crates/fireweb-mmap`)**:
  - Measures real PCIe Gen 3 x8 (~6.5 GB/s) vs Dual-Channel DDR4 (~40 GB/s, **6.1x faster than PCIe**).
  - Uses `CpuInPlace` AVX2/FMA/F16C SIMD execution (`crates/fireweb-simd`) for `B=1` cold weights (transferring only 4–9 KB activations instead of gigabytes over PCIe), plus a `2 x 128 MiB` double-buffered async DMA ring for `B >= K` prefill & speculative verification.
- **Pure-Rust `nvcuda.dll` + `sm_86` PTX Runtime (`crates/fireweb-cuda`)**: Zero `nvcc` dependency; runtime PTX JIT + double-buffered Ping-Pong CUDA Graph capture/replay (`SREQ` live token streaming). Loads `.fwb` files end-to-end (~2.1s) and decodes `Qwen3-4B` (FP16 KV) at **~80 tok/s** stable in real chat (~63 tok/s at 4k context) and `Ling-3.0-tiny` (MoE) at **~220–228 tok/s** on an RTX 3050 — **+27–78% over Ollama, +22–58% over llama.cpp** on the same GPU.
- **Native Desktop App (`crates/fireweb-app`)**: Minimalist `egui` desktop GUI with live token streaming, `Params` sliders (Max tokens, Context length, Repeat penalty, No-repeat n-gram, CPU threads, Agent steps, System prompt), persistent `serve` prefix-KV reuse, Agent mode, and MCP server support.
- **Fused Paged & Quantized FlashDecoding (`python/fireweb/flash/`)**: Runtime NVRTC INT4/INT8/FP16 paged KV-cache + CUDA Graph decode (up to **3.76x KV VRAM savings**).
- **`transformers`-Compatible Python API & Rich CLI (`python/fireweb/`, `python/fireweb_cli/`)**:
  - Drop-in `AutoModelForCausalLM`, `AutoTokenizer` (with `enable_thinking=False` default), `TextIteratorStreamer`, `pipeline()`, and OpenAI-compatible SSE server.
  - Live free-VRAM auto-offload planner (`fireweb info`, `fireweb convert`, `fireweb run`, `fireweb bench`).

---

## Project Structure

```text
FireWeb/
├── Cargo.toml                  # Unified Rust workspace
├── crates/
│   ├── fireweb-master/         # Streaming GGUF v2/v3 -> .fwb converter & inspector
│   ├── fireweb-repack/         # Bit-exact SoA superblock repacker & FWBM MoE slicer
│   ├── fireweb-hybrid/         # Hybrid VRAM+RAM split scheduler & async DMA ring
│   ├── fireweb-mmap/           # Cross-platform OS zero-copy mmap & paged KV-cache
│   ├── fireweb-simd/           # AVX2+FMA+F16C CPU SIMD backend (rlib + cdylib)
│   └── fireweb-cuda/           # Pure-Rust nvcuda.dll + sm_86 PTX + CUDA Graph runtime
├── python/
│   ├── pyproject.toml          # `fireweb` & `fireweb_cli` Python package
│   ├── fireweb/                # `transformers`-compatible API, master, flash, spec, quality
│   ├── fireweb_cli/            # Rich CLI (`fireweb info|convert|run|bench`)
│   └── tests/                  # Unified Python test suite
├── ARCHITECTURE.md             # Deep architectural & memory-math specification
└── README.md                   # This file
```

---

## Quick Start

### 1. Build & Test Rust Workspace
```powershell
cargo build --workspace --release
cargo test --workspace --release
```

### 2. Install Python Package & Run Tests
```powershell
python -m pip install -e python --no-build-isolation --no-deps
python -m unittest discover -s python/tests -p "test_*.py" -v
```

### 3. Convert GGUF -> `.fwb` via `FireWebMaster`
```powershell
# Using the Rust FireWebMaster binary directly (compact Q6_K->Q4_K is the default):
.\target\release\fireweb-master.exe convert model-Q4_K_M.gguf model-Q4_K_M.fwb --crc32 --verify
# Bit-exact passthrough instead: add --no-compact

# Or via the unified FireWeb CLI:
fireweb convert model-Q4_K_M.gguf model-Q4_K_M.fwb
fireweb info model-Q4_K_M.fwb
```

### 4. Python API (`transformers`-compatible)
```python
from fireweb import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

model_path = "model-Q4_K_M.gguf"  # Auto-converts to .fwb via FireWebMaster
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Explain FireWeb's .fwb format in 2 sentences."}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer(prompt, return_tensors="np")
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
