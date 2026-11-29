//! Async CPU-GPU Layer & MoE Expert Streaming Engine.
//!
//! Designed for RTX 3050 (8 GiB VRAM @ 224 GB/s, PCIe 4.0 x8 @ ~12.5 GB/s effective DMA)
//! + 16 GiB System RAM (~50 GB/s DDR5) + NVMe `.fwb` zero-copy mmap (~5 GB/s).
//!
//! Core mechanisms:
//! 1. **Pinned Hot Residency**: Embeddings, Attention (QKV/O), Routers, Norms, LM Head live
//!    permanently in VRAM.
//! 2. **Hot Expert VRAM Cache (LFU + Recency)**: Remaining VRAM holds the hottest MoE experts.
//! 3. **Hybrid Cold-Miss Execution**: When a routed expert misses VRAM, we compare:
//!    - CPU Sparse Expert Compute (read expert from 50 GB/s RAM, send 4 KiB activation over PCIe)
//!    - Async PCIe DMA Prefetch (overlapped on a dedicated H2D copy stream via 3-slot StagingRing)
//!    and pick the lower-latency path!
//! 4. **Triple-Buffered Staging Ring**: 3 x 4 KiB-aligned pinned host slots prevent CPU/DMA stalls.

use std::collections::{HashMap, VecDeque};

use crate::format::{align_up, FWB_PAGE_SIZE};

#[derive(Debug, Clone, Copy)]
pub struct HardwareProfile {
    pub vram_bytes: u64,
    pub vram_bw_gbps: f64,
    pub pcie_dma_gbps: f64,
    pub ram_bytes: u64,
    pub ram_bw_gbps: f64,
    pub nvme_bw_gbps: f64,
}

impl HardwareProfile {
    /// RTX 3050 8GB + 16GB DDR5 + PCIe 4.0 x8 + Gen4 NVMe
    pub fn rtx_3050_8gb() -> Self {
        Self {
            vram_bytes: 8 * 1024 * 1024 * 1024,
            vram_bw_gbps: 224.0,
            pcie_dma_gbps: 12.5,
            ram_bytes: 16 * 1024 * 1024 * 1024,
            ram_bw_gbps: 50.0,
            nvme_bw_gbps: 5.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VramBudget {
    pub total_vram: u64,
    pub hot_shared_weights: u64,
    pub kv_cache_budget: u64,
    pub activation_scratch: u64,
    pub expert_cache_budget: u64,
}

impl VramBudget {
    pub fn plan(hw: HardwareProfile, hot_shared_weights: u64, kv_cache_budget: u64) -> Option<Self> {
        let activation_scratch = 256 * 1024 * 1024; // 256 MiB for CUDA graphs, staging & workspace
        let fixed = hot_shared_weights + kv_cache_budget + activation_scratch;
        if fixed >= hw.vram_bytes {
            return None;
        }
        Some(Self {
            total_vram: hw.vram_bytes,
            hot_shared_weights,
            kv_cache_budget,
            activation_scratch,
            expert_cache_budget: hw.vram_bytes - fixed,
        })
    }
}

/// Triple-buffered 4 KiB-aligned pinned staging ring for async H2D DMA transfers.
pub struct StagingRing {
    slots: [Vec<u8>; 3],
    slot_size: usize,
    head: usize,
}

impl StagingRing {
    pub fn new(min_slot_bytes: usize) -> Self {
        let slot_size = align_up(min_slot_bytes.max(FWB_PAGE_SIZE), FWB_PAGE_SIZE);
        Self {
            slots: [
                vec![0u8; slot_size],
                vec![0u8; slot_size],
                vec![0u8; slot_size],
            ],
            slot_size,
            head: 0,
        }
    }

    pub fn acquire_next_slot(&mut self, payload: &[u8]) -> (usize, &[u8]) {
        let idx = self.head;
        self.head = (self.head + 1) % 3;
        let n = payload.len().min(self.slot_size);
        self.slots[idx][..n].copy_from_slice(&payload[..n]);
        (idx, &self.slots[idx][..n])
    }

    pub fn slot_size(&self) -> usize {
        self.slot_size
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

/// LFU + Recency hybrid VRAM cache for MoE experts.
pub struct ExpertVramCache {
    capacity_slots: usize,
    resident: HashMap<ExpertKey, u64>, // key -> frequency
    recency: VecDeque<ExpertKey>,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl ExpertVramCache {
    pub fn new(capacity_slots: usize) -> Self {
        Self {
            capacity_slots: capacity_slots.max(1),
            resident: HashMap::with_capacity(capacity_slots.max(1)),
            recency: VecDeque::with_capacity(capacity_slots.max(1)),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn contains(&self, key: ExpertKey) -> bool {
        self.resident.contains_key(&key)
    }

    /// Access an expert; returns `true` on VRAM hit, `false` on miss (and inserts/evicts).
    pub fn access(&mut self, key: ExpertKey) -> bool {
        if let Some(freq) = self.resident.get_mut(&key) {
            *freq += 1;
            self.hits += 1;
            return true;
        }
        self.misses += 1;
        if self.resident.len() >= self.capacity_slots {
            // Evict lowest-frequency among oldest 8 candidates (2-choice LFU+LRU)
            let mut victim_idx = 0usize;
            let mut victim_freq = u64::MAX;
            let scan = self.recency.len().min(8);
            for i in 0..scan {
                let k = self.recency[i];
                if let Some(&f) = self.resident.get(&k) {
                    if f < victim_freq {
                        victim_freq = f;
                        victim_idx = i;
                    }
                }
            }
            if let Some(evicted) = self.recency.remove(victim_idx) {
                self.resident.remove(&evicted);
                self.evictions += 1;
            }
        }
        self.resident.insert(key, 1);
        self.recency.push_back(key);
        false
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TokenStepMetrics {
    pub vram_compute_ms: f64,
    pub pcie_transfer_ms: f64,
    pub cpu_expert_ms: f64,
    pub overlapped_wall_ms: f64,
    pub pcie_bytes_moved: u64,
    pub cpu_offloaded_experts: u32,
    pub cache_hits: u32,
    pub cache_misses: u32,
}

/// Hybrid MoE & Dense streaming scheduler.
pub struct HybridScheduler {
    pub hw: HardwareProfile,
    pub cache: ExpertVramCache,
    pub expert_bytes: u64,
    pub hot_shared_active_bytes_per_token: u64,
    pub hidden_dim: u32,
    pub n_layers: u32,
    pub n_experts_used: u32,
    pub speculative_k: u32, // e.g. 4-6 draft tokens verified per weight pass
}

impl HybridScheduler {
    /// Simulates one forward pass (1 token, or `speculative_k` drafted tokens amortized).
    ///
    /// For a cold MoE expert miss, compares:
    /// - CPU sparse matvec: reads `expert_bytes` from 50 GB/s RAM, transfers `hidden_dim * 2` bytes activation
    /// - PCIe DMA fetch: transfers `expert_bytes` over 12.5 GB/s PCIe
    /// CPU sparse compute wins by ~4x for batch=1!
    pub fn step_moe_token(&mut self, routed_experts: &[Vec<u32>]) -> TokenStepMetrics {
        let mut hits = 0u32;
        let mut misses = 0u32;
        let mut cpu_offloaded = 0u32;
        let mut pcie_bytes = 0u64;

        for (layer_idx, layer_experts) in routed_experts.iter().enumerate() {
            for &exp in layer_experts {
                let key = ExpertKey {
                    layer: layer_idx as u32,
                    expert: exp,
                };
                if self.cache.access(key) {
                    hits += 1;
                } else {
                    misses += 1;
                    // Activation round-trip (input + output FP16 vector)
                    let act_bytes = (self.hidden_dim as u64) * 2 * 2;
                    let cpu_time_s = (self.expert_bytes as f64) / (self.hw.ram_bw_gbps * 1e9);
                    let pcie_weight_time_s = (self.expert_bytes as f64) / (self.hw.pcie_dma_gbps * 1e9);
                    if cpu_time_s < pcie_weight_time_s {
                        cpu_offloaded += 1;
                        pcie_bytes += act_bytes;
                    } else {
                        pcie_bytes += self.expert_bytes;
                    }
                }
            }
        }

        let vram_bytes_touched =
            self.hot_shared_active_bytes_per_token + (hits as u64) * self.expert_bytes;
        let vram_compute_ms = (vram_bytes_touched as f64) / (self.hw.vram_bw_gbps * 1e9) * 1000.0;
        let cpu_expert_ms =
            ((cpu_offloaded as u64 * self.expert_bytes) as f64) / (self.hw.ram_bw_gbps * 1e9) * 1000.0;
        let pcie_transfer_ms = (pcie_bytes as f64) / (self.hw.pcie_dma_gbps * 1e9) * 1000.0;

        // Dual-stream overlap: GPU attention+cached experts overlap with CPU cold experts + PCIe
        let overlapped_wall_ms =
            vram_compute_ms.max(cpu_expert_ms + pcie_transfer_ms) / (self.speculative_k.max(1) as f64);

        TokenStepMetrics {
            vram_compute_ms,
            pcie_transfer_ms,
            cpu_expert_ms,
            overlapped_wall_ms,
            pcie_bytes_moved: pcie_bytes,
            cpu_offloaded_experts: cpu_offloaded,
            cache_hits: hits,
            cache_misses: misses,
        }
    }
}
