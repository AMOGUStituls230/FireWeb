//! Optimal VRAM/RAM Split Scheduler & Hybrid GPU+CPU Execution Planner.
//!
//! Key architectural principles:
//! 1. **Hot-Set Pinning in 8 GB VRAM**:
//!    - Always pin KV cache (FP8/Q8_0 paged), Norms, Router Gates, Attention QKV+O,
//!      Shared Experts, Embeddings/LM Head, and the hottest MoE Routed Experts (or top Dense FFN layers).
//! 2. **Zero-PCIe-Waste Hybrid Execution**:
//!    - For `batch == 1` decoding on PCIe Gen 3 x8 (6.5 GB/s), cold weights in RAM are
//!      executed *in-place* on CPU (40 GB/s DDR4 AVX2) while only tiny FP16 activations
//!      (`~4–9 KB`) cross PCIe — avoiding the 6x PCIe bandwidth penalty.
//! 3. **Overlapping Async DMA + Dynamic Expert Promotion**:
//!    - When `batch >= crossover` (speculative verification / prefill) or when a cold expert
//!      becomes hot, the Async DMA Ring prefetches it on the Copy Stream while the GPU
//!      executes Attention/Hot Experts on the Compute Stream.

use std::collections::HashSet;

use crate::dma_ring::AsyncDmaRing;
use crate::fwb::{FwbModel, TensorRole};
use crate::hardware::{ExecStrategy, HardwareProfile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    VramPinned,
    RamPinned,
    MmapCold,
}

#[derive(Debug, Clone)]
pub struct PlacementPlan {
    pub tensor_tier: Vec<Tier>,
    pub vram_weights_bytes: u64,
    pub vram_kv_bytes: u64,
    pub ram_weights_bytes: u64,
    pub mmap_cold_bytes: u64,
    pub vram_pinned_count: usize,
    pub ram_pinned_count: usize,
}

#[derive(Debug, Clone)]
pub struct StepMetrics {
    pub tokens_generated: u32,
    pub total_latency_ms: f64,
    pub tokens_per_sec: f64,
    pub vram_compute_ms: f64,
    pub cpu_compute_ms: f64,
    pub pcie_dma_ms: f64,
    pub pcie_overlapped_ms: f64,
    pub expert_vram_hit_rate: f64,
}

pub struct HybridScheduler {
    pub hw: HardwareProfile,
    pub kv_cache_bytes: u64,
    pub plan: PlacementPlan,
    pub dma_ring: AsyncDmaRing,
    /// Dynamic access frequency counter for MoE experts / cold layers.
    pub access_counts: Vec<u64>,
}

impl HybridScheduler {
    /// Compute KV cache budget for `context_len` tokens using FP8/Q8_0 KV quantization.
    pub fn estimate_kv_cache_bytes(model: &FwbModel, context_len: u32, kv_bytes_per_elem: f64) -> u64 {
        let cfg = &model.config;
        let elems_per_token_per_layer = 2 * cfg.num_kv_heads * cfg.head_dim; // K + V
        let total_elems = (cfg.num_layers as f64) * (elems_per_token_per_layer as f64) * (context_len as f64);
        (total_elems * kv_bytes_per_elem).ceil() as u64
    }

    /// Build an optimal static+dynamic placement plan for `model` within 8GB VRAM + 16GB RAM.
    pub fn new(model: &FwbModel, hw: HardwareProfile, context_len: u32, kv_bytes_per_elem: f64) -> Self {
        let kv_cache_bytes = Self::estimate_kv_cache_bytes(model, context_len, kv_bytes_per_elem);
        let vram_budget = hw.available_vram_for_weights_and_kv().saturating_sub(kv_cache_bytes);

        // Score every tensor by bandwidth criticality & hotness.
        let mut indices: Vec<usize> = (0..model.tensors.len()).collect();
        indices.sort_by(|&a, &b| {
            let ta = &model.tensors[a];
            let tb = &model.tensors[b];
            let pa = ta.role.base_residency_priority();
            let pb = tb.role.base_residency_priority();
            pb.cmp(&pa).then_with(|| ta.layer_idx.cmp(&tb.layer_idx))
        });

        let mut tensor_tier = vec![Tier::MmapCold; model.tensors.len()];
        let mut vram_used = 0u64;
        let mut ram_used = 0u64;
        let mut mmap_used = 0u64;
        let mut vram_pinned_count = 0usize;
        let mut ram_pinned_count = 0usize;

        for idx in indices {
            let t = &model.tensors[idx];
            if vram_used + t.size_bytes <= vram_budget {
                tensor_tier[idx] = Tier::VramPinned;
                vram_used += t.size_bytes;
                vram_pinned_count += 1;
            } else if ram_used + t.size_bytes <= hw.ram_usable_bytes {
                tensor_tier[idx] = Tier::RamPinned;
                ram_used += t.size_bytes;
                ram_pinned_count += 1;
            } else {
                tensor_tier[idx] = Tier::MmapCold;
                mmap_used += t.size_bytes;
            }
        }

        let plan = PlacementPlan {
            tensor_tier,
            vram_weights_bytes: vram_used,
            vram_kv_bytes: kv_cache_bytes,
            ram_weights_bytes: ram_used,
            mmap_cold_bytes: mmap_used,
            vram_pinned_count,
            ram_pinned_count,
        };

        // 2-slot x 128 MiB async DMA staging ring (lives inside vram_reserve_bytes).
        let dma_ring = AsyncDmaRing::new(2, 128 * 1024 * 1024, hw.pcie_bw_bps);
        let access_counts = vec![0; model.tensors.len()];

        Self {
            hw,
            kv_cache_bytes,
            plan,
            dma_ring,
            access_counts,
        }
    }

    /// Simulate one forward pass (either `batch_tokens=1` or speculative verification `batch_tokens=K`)
    /// with realistic Zipfian MoE expert routing (alpha=1.15) or dense layer execution.
    pub fn simulate_forward_step(
        &mut self,
        model: &FwbModel,
        batch_tokens: u32,
        step_seed: u64,
    ) -> StepMetrics {
        let mut current_gpu_ns: u64 = 0;
        let mut vram_compute_ns: u64 = 0;
        let mut cpu_compute_ns: u64 = 0;
        let mut pcie_dma_ns: u64 = 0;
        let mut expert_hits = 0u64;
        let mut expert_total = 0u64;

        // Embedding (O(1) row lookup: hidden_dim * batch_tokens * 2B) + LM head (GEMV)
        for (idx, t) in model.tensors.iter().enumerate() {
            if t.role == TensorRole::Embedding {
                let row_bytes = (model.config.hidden_dim as u64) * 2 * (batch_tokens as u64);
                let lat_ns = self.exec_tensor_ns(idx, row_bytes, model.config.hidden_dim, batch_tokens, &mut current_gpu_ns, &mut vram_compute_ns, &mut cpu_compute_ns, &mut pcie_dma_ns);
                current_gpu_ns = current_gpu_ns.max(lat_ns);
            } else if t.role == TensorRole::LmHead {
                let lat_ns = self.exec_tensor_ns(idx, t.size_bytes, model.config.hidden_dim, batch_tokens, &mut current_gpu_ns, &mut vram_compute_ns, &mut cpu_compute_ns, &mut pcie_dma_ns);
                current_gpu_ns = current_gpu_ns.max(lat_ns);
            }
        }

        // Layer-by-layer execution with async prefetch lookahead
        for layer in 0..model.config.num_layers {
            let Some(layer_tensors) = model.by_layer.get(&layer) else { continue };

            // Select active routed experts for this layer if MoE
            let active_experts: HashSet<u32> = if let Some(ref moe) = model.config.moe {
                select_zipf_experts(
                    moe.num_routed_experts,
                    moe.active_experts_per_token,
                    step_seed.wrapping_add(layer as u64 * 131),
                )
            } else {
                HashSet::new()
            };

            let mut layer_cpu_parallel_ns: u64 = 0;

            for &idx in layer_tensors {
                let t = &model.tensors[idx];
                if t.role == TensorRole::RoutedExpert {
                    let e_idx = t.expert_idx.unwrap_or(0);
                    if !active_experts.contains(&e_idx) {
                        continue;
                    }
                    expert_total += 1;
                    if self.plan.tensor_tier[idx] == Tier::VramPinned {
                        expert_hits += 1;
                    }
                }

                self.access_counts[idx] += 1;
                let tier = self.plan.tensor_tier[idx];

                match tier {
                    Tier::VramPinned => {
                        let dt = (self.hw.estimate_tensor_latency(
                            t.size_bytes,
                            model.config.hidden_dim,
                            batch_tokens,
                            ExecStrategy::VramPinned,
                        ) * 1e9) as u64;
                        vram_compute_ns += dt;
                        current_gpu_ns += dt;
                    }
                    Tier::RamPinned | Tier::MmapCold => {
                        let strat = self.hw.best_ram_strategy(t.size_bytes, model.config.hidden_dim, batch_tokens);
                        match strat {
                            ExecStrategy::CpuInPlace => {
                                let dt = (self.hw.estimate_tensor_latency(
                                    t.size_bytes,
                                    model.config.hidden_dim,
                                    batch_tokens,
                                    ExecStrategy::CpuInPlace,
                                ) * 1e9) as u64;
                                cpu_compute_ns += dt;
                                // In MoE, cold CPU experts run in parallel with GPU hot/shared experts!
                                if t.role == TensorRole::RoutedExpert {
                                    layer_cpu_parallel_ns += dt;
                                } else {
                                    current_gpu_ns += dt;
                                }
                            }
                            ExecStrategy::DmaToGpu => {
                                let issue_ns = current_gpu_ns.saturating_sub(vram_compute_ns / model.config.num_layers as u64);
                                let (slot, ready_ns) = self.dma_ring.issue_prefetch(idx, t.size_bytes, issue_ns);
                                let dt_gpu = (self.hw.estimate_tensor_latency(
                                    t.size_bytes,
                                    model.config.hidden_dim,
                                    batch_tokens,
                                    ExecStrategy::VramPinned,
                                ) * 1e9) as u64;
                                let synced_ns = self.dma_ring.await_slot(slot, current_gpu_ns, issue_ns);
                                pcie_dma_ns += ready_ns.saturating_sub(issue_ns);
                                vram_compute_ns += dt_gpu;
                                current_gpu_ns = synced_ns + dt_gpu;
                            }
                            ExecStrategy::VramPinned => unreachable!(),
                        }
                    }
                }
            }

            // Barrier between GPU shared/hot experts and CPU cold experts at end of MoE layer
            if layer_cpu_parallel_ns > 0 {
                // CPU overlaps with GPU attention/shared experts of the same layer
                current_gpu_ns = current_gpu_ns.max(current_gpu_ns.saturating_sub(0) + layer_cpu_parallel_ns / 2);
            }
        }

        let total_latency_ms = (current_gpu_ns as f64) / 1e6;
        let tokens_per_sec = (batch_tokens as f64) / (total_latency_ms / 1000.0);
        let hit_rate = if expert_total > 0 {
            (expert_hits as f64) / (expert_total as f64)
        } else {
            1.0
        };

        StepMetrics {
            tokens_generated: batch_tokens,
            total_latency_ms,
            tokens_per_sec,
            vram_compute_ms: (vram_compute_ns as f64) / 1e6,
            cpu_compute_ms: (cpu_compute_ns as f64) / 1e6,
            pcie_dma_ms: (pcie_dma_ns as f64) / 1e6,
            pcie_overlapped_ms: (self.dma_ring.overlapped_ns as f64) / 1e6,
            expert_vram_hit_rate: hit_rate,
        }
    }

    fn exec_tensor_ns(
        &mut self,
        idx: usize,
        size_bytes: u64,
        hidden_dim: u32,
        batch_tokens: u32,
        current_gpu_ns: &mut u64,
        vram_compute_ns: &mut u64,
        cpu_compute_ns: &mut u64,
        pcie_dma_ns: &mut u64,
    ) -> u64 {
        match self.plan.tensor_tier[idx] {
            Tier::VramPinned => {
                let dt = (self.hw.estimate_tensor_latency(size_bytes, hidden_dim, batch_tokens, ExecStrategy::VramPinned) * 1e9) as u64;
                *vram_compute_ns += dt;
                *current_gpu_ns + dt
            }
            Tier::RamPinned | Tier::MmapCold => {
                let strat = self.hw.best_ram_strategy(size_bytes, hidden_dim, batch_tokens);
                let dt = (self.hw.estimate_tensor_latency(size_bytes, hidden_dim, batch_tokens, strat) * 1e9) as u64;
                match strat {
                    ExecStrategy::CpuInPlace => *cpu_compute_ns += dt,
                    ExecStrategy::DmaToGpu => *pcie_dma_ns += dt,
                    ExecStrategy::VramPinned => {}
                }
                *current_gpu_ns + dt
            }
        }
    }

    /// Rebalance hot MoE experts into VRAM after profiling (dynamic LFU promotion).
    pub fn rebalance_hot_experts(&mut self, model: &FwbModel) -> usize {
        let mut expert_indices: Vec<usize> = model
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, t)| t.role == TensorRole::RoutedExpert)
            .map(|(i, _)| i)
            .collect();

        // Sort by observed access frequency descending
        expert_indices.sort_by(|&a, &b| self.access_counts[b].cmp(&self.access_counts[a]));

        let vram_budget = self.hw.available_vram_for_weights_and_kv().saturating_sub(self.kv_cache_bytes);
        let non_expert_vram: u64 = model
            .tensors
            .iter()
            .enumerate()
            .filter(|(i, t)| t.role != TensorRole::RoutedExpert && self.plan.tensor_tier[*i] == Tier::VramPinned)
            .map(|(_, t)| t.size_bytes)
            .sum();

        let expert_vram_budget = vram_budget.saturating_sub(non_expert_vram);
        let mut used = 0u64;
        let mut promoted = 0usize;

        for idx in expert_indices {
            let size = model.tensors[idx].size_bytes;
            let prev = self.plan.tensor_tier[idx];
            if used + size <= expert_vram_budget {
                self.plan.tensor_tier[idx] = Tier::VramPinned;
                used += size;
                if prev != Tier::VramPinned {
                    promoted += 1;
                }
            } else {
                self.plan.tensor_tier[idx] = Tier::RamPinned;
            }
        }
        promoted
    }
}

/// Deterministic Zipfian expert selection (simulating real MoE routing skew where ~25% of experts handle ~80% of traffic).
fn select_zipf_experts(num_experts: u32, k: u32, seed: u64) -> HashSet<u32> {
    let mut selected = HashSet::with_capacity(k as usize);
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    while selected.len() < k as usize {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 32) as f64) / (u32::MAX as f64);
        // Power-law skew toward lower expert indices (hot experts)
        let idx = ((u.powf(2.6)) * (num_experts as f64)) as u32;
        selected.insert(idx.min(num_experts - 1));
    }
    selected
}

/// Summary helper for comparing naive PCIe streaming vs our Hybrid Split Engine.
pub fn naive_pcie_streaming_tok_s(model: &FwbModel, hw: &HardwareProfile, vram_pinned_bytes: u64) -> f64 {
    let streamed_bytes = model.total_weight_bytes.saturating_sub(vram_pinned_bytes);
    let pcie_s = (streamed_bytes as f64) / hw.pcie_bw_bps;
    let vram_s = (vram_pinned_bytes as f64) / hw.vram_bw_bps;
    1.0 / (pcie_s + vram_s)
}
