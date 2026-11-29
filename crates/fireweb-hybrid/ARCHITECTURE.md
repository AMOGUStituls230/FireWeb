# FireWeb Hybrid VRAM + RAM Split-Execution Engine (`arch-hybrid`)

## 1. The Hardware Reality (RTX 3050 8GB + 16GB RAM)

Measured directly on this workstation:
- **GPU**: NVIDIA GeForce RTX 3050 — **8,192 MiB GDDR6** @ **224 GB/s** peak (~190 GB/s sustained), **18.2 TFLOPS FP16**.
- **PCIe Bus**: **PCIe Gen 3 x8** — **~6.5 GB/s** sustained pinned H2D DMA.
- **CPU + RAM**: AMD Ryzen 5 3600 (6C/12T AVX2, ~450 GFLOPS) + **16 GiB DDR4-3200** (~13 GiB usable after OS) @ **~40 GB/s** sustained.

### Why Naive PCIe Offloading Fails
A naive engine pins ~7 GB in VRAM and streams the remaining weights over PCIe to the GPU on every token:
- **Dense 27B (Q4_K_M, ~15.8 GiB)**: Streaming ~9 GiB over PCIe Gen 3 x8 at 6.5 GB/s takes **1.38 s/token (0.72 tok/s)**.
- **MoE 30B-A3B**: Streaming even 2 cold experts per layer over PCIe stalls the GPU by ~30+ ms/token.

**Core Insight**: On PCIe Gen 3 x8, **DDR4 RAM (40 GB/s) is 6.1x faster than PCIe (6.5 GB/s)**.
Therefore, for `batch = 1` decoding, **never stream cold weights over PCIe to the GPU**. Instead, execute cold weights *in-place* on the CPU (AVX2) and transfer only the tiny FP16 activation vector (`hidden_dim * 2B` ≈ **4–9 KB**, taking **~6–8 µs**).

---

## 2. Architecture Overview

```mermaid
flowchart LR
    FWB[".fwb File (4KB/64B aligned, mmap)"] --> PLAN["Hybrid Cost-Model Planner"]
    PLAN -->|Hot: Attn, KV, Norms, Gates, Shared + LFU Experts| VRAM["8 GiB VRAM (190 GB/s)"]
    PLAN -->|Cold: Rare Experts, Dense FFN, Embed Row Lookup| RAM["13 GiB Usable RAM (40 GB/s)"]
    VRAM --> GPU["GPU Compute Stream"]
    RAM -->|B=1: Compute-in-Place (4-9 KB act xfer)| CPU["CPU AVX2 Pool"]
    RAM -->|B>=K: Async PCIe DMA Ring (2x128 MiB)| DMA["Copy Stream (6.5 GB/s)"]
    DMA --> GPU
    CPU <-->|FP16 Activations| GPU
```

### Four Key Mechanisms
1. **`.fwb` Zero-Copy Tiered Layout (`src/fwb.rs`)**:
   - 4096-byte page-aligned header + 64-byte cache-line-aligned tensors (`F16`, `Q8_0`, `Q6K`, `Q4KM`).
   - Preserves **4/6/8/16-bit quality** (no destructive 1–3 bit quantization).
   - **Smart Embedding Placement**: `embed_tokens.weight` is an `O(1)` single-row lookup (`~4–9 KB/token`), so it is kept in RAM (`RamPinned`), freeing **300 MiB – 1.2 GiB of VRAM** for hot MoE experts and attention layers.
2. **Hot-Set VRAM Pinning (`src/scheduler.rs`)**:
   - Strictly respects `8,192 MiB` VRAM (reserving `768 MiB` for CUDA context, activations, and the 2x128 MiB DMA ring) and `13,312 MiB` usable RAM.
   - Pins **FP8/Q8_0 Paged KV Cache**, **Norms**, **Router Gates**, **Attention QKV+O**, **Shared Experts**, **LM Head**, and **LFU-promoted Hot Routed Experts** in VRAM.
3. **Zero-PCIe-Waste Hybrid GPU+CPU Execution (`src/hardware.rs`)**:
   - Dynamic per-tensor cost model compares `CpuInPlace` (40 GB/s DDR4 + 2x activation sync) vs `DmaToGpu` (6.5 GB/s PCIe + GPU compute).
   - For `B=1`, `CpuInPlace` wins by ~6x. In MoE layers, CPU cold-expert execution overlaps with GPU attention/shared-expert execution.
4. **Double-Buffered Async PCIe DMA Ring (`src/dma_ring.rs`)**:
   - When `batch_tokens >= crossover` (prefill or speculative verification `B=4..8`), the Copy Stream asynchronously prefetches RAM tensors into a `2 x 128 MiB` GPU staging ring, hiding PCIe transfer latency behind GPU compute.

---

## 3. Running & Verifying

```powershell
cd arena/arch-hybrid
cargo test
cargo run --release
```
