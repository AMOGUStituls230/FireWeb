//! Hardware profile & exact memory/bandwidth/latency cost model.
//!
//! Calibrated to the target workstation:
//! - GPU: NVIDIA GeForce RTX 3050 (8192 MiB GDDR6, 224 GB/s)
//! - Bus: PCIe Gen 3 x8 (~6.5 GB/s sustained pinned H2D DMA)
//! - CPU: AMD Ryzen 5 3600 (6C/12T AVX2, ~40 GB/s dual-channel DDR4-3200)
//! - RAM: 16 GiB total (~13 GiB usable after OS)

#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub vram_total_bytes: u64,
    pub vram_reserve_bytes: u64,
    pub ram_usable_bytes: u64,
    /// Practical sustained GDDR6 bandwidth (bytes/sec).
    pub vram_bw_bps: f64,
    /// Practical sustained DDR4 bandwidth for AVX2 GEMV (bytes/sec).
    pub ram_bw_bps: f64,
    /// Practical sustained pinned PCIe DMA H2D bandwidth (bytes/sec).
    pub pcie_bw_bps: f64,
    /// Effective GPU compute throughput for dequant+GEMM (FLOP/s).
    pub gpu_flops: f64,
    /// Effective CPU AVX2 compute throughput (FLOP/s).
    pub cpu_flops: f64,
    /// Fixed per-transfer PCIe/CUDA stream launch & sync overhead (seconds).
    pub pcie_launch_overhead_s: f64,
}

impl HardwareProfile {
    pub fn rtx3050_ryzen3600() -> Self {
        const MIB: u64 = 1024 * 1024;
        Self {
            vram_total_bytes: 8192 * MIB,
            // Reserve for CUDA context, cuBLAS workspace, activations, and DMA staging ring.
            vram_reserve_bytes: 768 * MIB,
            ram_usable_bytes: 13_312 * MIB, // ~13 GiB usable out of 16 GiB
            vram_bw_bps: 224.0e9 * 0.85,    // ~190.4 GB/s effective
            ram_bw_bps: 40.0e9,             // ~40.0 GB/s effective dual-channel DDR4
            pcie_bw_bps: 6.5e9,             // ~6.5 GB/s on PCIe Gen 3 x8
            gpu_flops: 18.2e12 * 0.65,      // ~11.8 TFLOPS effective FP16/dequant
            cpu_flops: 450.0e9,             // ~450 GFLOPS AVX2 on Ryzen 5 3600
            pcie_launch_overhead_s: 6.0e-6, // 6 µs stream event / activation sync
        }
    }

    pub fn available_vram_for_weights_and_kv(&self) -> u64 {
        self.vram_total_bytes.saturating_sub(self.vram_reserve_bytes)
    }

    /// Estimate time (seconds) to execute a weight tensor of `weight_bytes` and `flops`
    /// for `batch_tokens` tokens under three execution strategies:
    /// 1. `VramPinned`: already resident in VRAM
    /// 2. `CpuInPlace`: compute directly on CPU over DDR4, transfer only activations
    /// 3. `DmaToGpu`: stream weights over PCIe to GPU staging buffer, then GPU compute
    pub fn estimate_tensor_latency(
        &self,
        weight_bytes: u64,
        hidden_dim: u32,
        batch_tokens: u32,
        strategy: ExecStrategy,
    ) -> f64 {
        // Approximate MACs = weight_elements * batch_tokens * 2 FLOPs; for 4-bit (~0.6B/elem)
        let approx_elems = (weight_bytes as f64) / 0.61;
        let flops = 2.0 * approx_elems * (batch_tokens as f64);
        let act_bytes = (hidden_dim as f64) * 2.0 * (batch_tokens as f64); // FP16 activations

        match strategy {
            ExecStrategy::VramPinned => {
                let mem_t = (weight_bytes as f64) / self.vram_bw_bps;
                let cmp_t = flops / self.gpu_flops;
                mem_t.max(cmp_t)
            }
            ExecStrategy::CpuInPlace => {
                // Transfer input activation (GPU->CPU) + output activation (CPU->GPU)
                let act_xfer = 2.0 * (act_bytes / self.pcie_bw_bps + self.pcie_launch_overhead_s);
                let mem_t = (weight_bytes as f64) / self.ram_bw_bps;
                let cmp_t = flops / self.cpu_flops;
                act_xfer + mem_t.max(cmp_t)
            }
            ExecStrategy::DmaToGpu => {
                let dma_t = (weight_bytes as f64) / self.pcie_bw_bps + self.pcie_launch_overhead_s;
                let gpu_t = ((weight_bytes as f64) / self.vram_bw_bps).max(flops / self.gpu_flops);
                dma_t + gpu_t
            }
        }
    }

    /// Choose the optimal non-VRAM strategy for a RAM-resident tensor given `batch_tokens`.
    /// For B=1, CpuInPlace beats DmaToGpu by ~6x on PCIe Gen 3 x8!
    /// For large speculative/prefill batches (e.g., B >= 16), DmaToGpu wins when GPU compute dominates.
    pub fn best_ram_strategy(&self, weight_bytes: u64, hidden_dim: u32, batch_tokens: u32) -> ExecStrategy {
        let cpu_t = self.estimate_tensor_latency(weight_bytes, hidden_dim, batch_tokens, ExecStrategy::CpuInPlace);
        let dma_t = self.estimate_tensor_latency(weight_bytes, hidden_dim, batch_tokens, ExecStrategy::DmaToGpu);
        if cpu_t <= dma_t {
            ExecStrategy::CpuInPlace
        } else {
            ExecStrategy::DmaToGpu
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecStrategy {
    /// Weight is pinned in VRAM (224 GB/s).
    VramPinned,
    /// Weight stays in RAM; CPU executes AVX2 GEMV/GEMM (40 GB/s) and returns FP16 activations.
    CpuInPlace,
    /// Weight is prefetched via async PCIe DMA (6.5 GB/s) into a GPU ring buffer and executed on GPU.
    DmaToGpu,
}
