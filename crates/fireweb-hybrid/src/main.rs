//! FireWeb Hybrid VRAM+RAM Split-Execution Engine (Prototype & Benchmark Runner)

pub mod dma_ring;
pub mod fwb;
pub mod hardware;
pub mod scheduler;

use fwb::{FwbModel, QuantFormat};
use hardware::HardwareProfile;
use scheduler::{naive_pcie_streaming_tok_s, HybridScheduler};

fn gib(bytes: u64) -> f64 {
    (bytes as f64) / (1024.0 * 1024.0 * 1024.0)
}

fn main() {
    let hw = HardwareProfile::rtx3050_ryzen3600();
    println!("=== FireWeb Hybrid VRAM+RAM Split-Execution Engine ===");
    println!(
        "Hardware: RTX 3050 (8 GiB VRAM @ {:.1} GB/s) + Ryzen 5 3600 (13 GiB usable RAM @ {:.1} GB/s) + PCIe Gen3 x8 ({:.1} GB/s)",
        hw.vram_bw_bps / 1e9,
        hw.ram_bw_bps / 1e9,
        hw.pcie_bw_bps / 1e9
    );

    // 1. 30B-A3B MoE (Q4_K_M experts, Q8_0 attention/shared)
    let moe = FwbModel::synthetic_moe_30b_a3b(QuantFormat::Q4KM, QuantFormat::Q8_0);
    let mut moe_sched = HybridScheduler::new(&moe, hw.clone(), 4096, 1.0);
    // Warmup 20 steps so LFU profiler learns hot Zipfian experts, then rebalance
    for s in 0..20 {
        moe_sched.simulate_forward_step(&moe, 1, s);
    }
    let promoted = moe_sched.rebalance_hot_experts(&moe);
    let moe_b1 = moe_sched.simulate_forward_step(&moe, 1, 999);
    let moe_b4 = moe_sched.simulate_forward_step(&moe, 4, 999);

    println!("\n[1] {} (Total: {:.2} GiB, Tensors: {})", moe.config.name, gib(moe.total_weight_bytes), moe.tensors.len());
    println!(
        "    Placement: VRAM Weights={:.2} GiB + KV={:.2} GiB | RAM={:.2} GiB | Cold={:.2} GiB | LFU Promoted={}",
        gib(moe_sched.plan.vram_weights_bytes),
        gib(moe_sched.plan.vram_kv_bytes),
        gib(moe_sched.plan.ram_weights_bytes),
        gib(moe_sched.plan.mmap_cold_bytes),
        promoted
    );
    println!(
        "    B=1 Decode:  {:.1} tok/s ({:.2} ms/tok) | Expert VRAM Hit={:.1}% | CPU Cold={:.2} ms",
        moe_b1.tokens_per_sec,
        moe_b1.total_latency_ms,
        moe_b1.expert_vram_hit_rate * 100.0,
        moe_b1.cpu_compute_ms
    );
    println!(
        "    B=4 Spec:    {:.1} tok/s ({:.2} ms/step)",
        moe_b4.tokens_per_sec, moe_b4.total_latency_ms
    );

    // 2. 27B Dense (Q4_K_M FFN, Q6_K Attention)
    let dense = FwbModel::synthetic_dense_27b(QuantFormat::Q4KM, QuantFormat::Q6K);
    let mut dense_sched = HybridScheduler::new(&dense, hw.clone(), 4096, 1.0);
    let dense_b1 = dense_sched.simulate_forward_step(&dense, 1, 42);
    let dense_b8 = dense_sched.simulate_forward_step(&dense, 8, 42);
    let naive_tok = naive_pcie_streaming_tok_s(&dense, &hw, dense_sched.plan.vram_weights_bytes);

    println!("\n[2] {} (Total: {:.2} GiB, Tensors: {})", dense.config.name, gib(dense.total_weight_bytes), dense.tensors.len());
    println!(
        "    Placement: VRAM Weights={:.2} GiB + KV={:.2} GiB | RAM={:.2} GiB | Cold={:.2} GiB",
        gib(dense_sched.plan.vram_weights_bytes),
        gib(dense_sched.plan.vram_kv_bytes),
        gib(dense_sched.plan.ram_weights_bytes),
        gib(dense_sched.plan.mmap_cold_bytes)
    );
    println!("    Naive PCIe Streaming B=1: {:.2} tok/s", naive_tok);
    println!(
        "    Hybrid CPU+GPU B=1:       {:.2} tok/s ({:.1}x faster than naive PCIe)",
        dense_b1.tokens_per_sec,
        dense_b1.tokens_per_sec / naive_tok
    );
    println!(
        "    Hybrid + Speculative B=8: {:.1} tok/s ({:.2} ms/step, PCIe overlapped={:.2} ms)",
        dense_b8.tokens_per_sec, dense_b8.total_latency_ms, dense_b8.pcie_overlapped_ms
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fwb_header_alignment_and_magic() {
        let model = FwbModel::synthetic_moe_30b_a3b(QuantFormat::Q4KM, QuantFormat::Q8_0);
        let hdr = model.encode_header();
        assert_eq!(&hdr[0..4], b"FWB1");
        assert_eq!(hdr.len() % 4096, 0);
    }

    #[test]
    fn test_vram_and_ram_budgets_respected() {
        let hw = HardwareProfile::rtx3050_ryzen3600();
        let moe = FwbModel::synthetic_moe_30b_a3b(QuantFormat::Q4KM, QuantFormat::Q8_0);
        let sched = HybridScheduler::new(&moe, hw.clone(), 4096, 1.0);
        assert!(
            sched.plan.vram_weights_bytes + sched.plan.vram_kv_bytes <= hw.available_vram_for_weights_and_kv()
        );
        assert!(sched.plan.ram_weights_bytes <= hw.ram_usable_bytes);
    }

    #[test]
    fn test_moe_hits_50_plus_tok_per_sec() {
        let hw = HardwareProfile::rtx3050_ryzen3600();
        let moe = FwbModel::synthetic_moe_30b_a3b(QuantFormat::Q4KM, QuantFormat::Q8_0);
        let mut sched = HybridScheduler::new(&moe, hw, 4096, 1.0);
        for s in 0..20 {
            sched.simulate_forward_step(&moe, 1, s);
        }
        sched.rebalance_hot_experts(&moe);
        let m = sched.simulate_forward_step(&moe, 1, 100);
        assert!(m.tokens_per_sec >= 50.0, "Expected >=50 tok/s, got {:.2}", m.tokens_per_sec);
    }

    #[test]
    fn test_hybrid_beats_naive_pcie_for_dense_27b() {
        let hw = HardwareProfile::rtx3050_ryzen3600();
        let dense = FwbModel::synthetic_dense_27b(QuantFormat::Q4KM, QuantFormat::Q6K);
        let mut sched = HybridScheduler::new(&dense, hw.clone(), 4096, 1.0);
        let m = sched.simulate_forward_step(&dense, 1, 1);
        let naive = naive_pcie_streaming_tok_s(&dense, &hw, sched.plan.vram_weights_bytes);
        assert!(m.tokens_per_sec > naive * 4.0);
    }
}
