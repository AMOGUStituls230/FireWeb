//! FireWeb `.fwb` End-to-End Prototype Benchmark
//!
//! Demonstrates:
//! 1. `4bit.gguf -> FireWebMaster -> 4bit.fwb` conversion with 4 KiB alignment & Q4 coalescing.
//! 2. Zero-copy `mmap` loading and CRC32 verification.
//! 3. RTX 3050 (8 GiB VRAM) + 16 GiB RAM simulation for 27B-A3B MoE (50+ tok/s) and KV-cache paging.

use fireweb_fwb::converter::{ConverterConfig, FireWebMaster};
use fireweb_fwb::kv_cache::{PagedKvCache, KV_PAGE_TOKENS};
use fireweb_fwb::mmap::FwbMappedModel;
use fireweb_fwb::streaming::{ExpertVramCache, HardwareProfile, HybridScheduler, VramBudget};

fn main() {
    println!("=== FireWeb .fwb Zero-Copy Engine Prototype ===\n");

    let dir = std::env::temp_dir();
    let gguf_path = dir.join("demo_27b_slice.gguf");
    let fwb_path = dir.join("demo_27b_slice.fwb");

    FireWebMaster::write_synthetic_gguf(&gguf_path, 8, 8, 512).expect("write synthetic gguf");
    let cfg = ConverterConfig {
        coalesce_q4: true,
        compute_crc32: true,
        n_layers: 8,
        n_experts: 8,
        n_experts_used: 2,
        hidden_dim: 512,
        n_heads: 8,
        n_kv_heads: 2,
        head_dim: 64,
        vocab_size: 512,
    };

    let stats = FireWebMaster::convert(&gguf_path, &fwb_path, cfg).expect("convert");
    println!(
        "[FireWebMaster] GGUF ({} B) -> .fwb ({} B) | tensors={} | hot={} B | cold={} B",
        stats.input_bytes,
        stats.output_bytes,
        stats.tensor_count,
        stats.hot_vram_bytes,
        stats.cold_expert_bytes
    );

    let mapped = FwbMappedModel::open(&fwb_path).expect("mmap .fwb");
    println!(
        "[Zero-Copy mmap] Mapped {} bytes, CRC32 valid = {}, hot_ptr = {:p}",
        mapped.file_size(),
        mapped.verify_all_checksums(),
        mapped.hot_section_bytes().as_ptr()
    );

    // Full-scale 27B-A3B MoE RTX 3050 (8 GiB VRAM) + 16 GiB RAM simulation
    let hw = HardwareProfile::rtx_3050_8gb();
    let hot_shared = 2_100 * 1024 * 1024u64; // ~2.1 GiB (Embeddings + GQA + Routers + Norms + Head)
    let kv_budget = 1_024 * 1024 * 1024u64;  // 1.0 GiB paged compressed KV cache
    let budget = VramBudget::plan(hw, hot_shared, kv_budget).expect("vram budget");

    let expert_bytes = 24 * 1024 * 1024u64; // ~24 MiB per 4-bit expert (gate+up+down)
    let expert_slots = (budget.expert_cache_budget / expert_bytes) as usize;
    println!(
        "\n[RTX 3050 VRAM Plan] Total=8192 MiB | Hot={:.0} MiB | KV={:.0} MiB | Scratch=256 MiB | ExpertCache={:.0} MiB ({} slots)",
        budget.hot_shared_weights as f64 / 1048576.0,
        budget.kv_cache_budget as f64 / 1048576.0,
        budget.expert_cache_budget as f64 / 1048576.0,
        expert_slots
    );

    let mut sched = HybridScheduler {
        hw,
        cache: ExpertVramCache::new(expert_slots),
        expert_bytes,
        hot_shared_active_bytes_per_token: 600 * 1024 * 1024, // ~0.6 GiB active shared weights
        hidden_dim: 2048,
        n_layers: 48,
        n_experts_used: 2,
        speculative_k: 4, // 4-token MTP / EAGLE draft verification
    };

    // Simulate 100 tokens with Zipf-like 80% hot / 20% tail expert routing
    let mut total_ms = 0.0;
    for step in 0..100u32 {
        let mut routed = Vec::with_capacity(48);
        for l in 0..48u32 {
            let e0 = (l + (step % 3)) % 8; // hot cluster
            let e1 = if step % 5 == 0 { (l * 3 + step) % 16 } else { (l + 2) % 8 };
            routed.push(vec![e0, e1]);
        }
        let m = sched.step_moe_token(&routed);
        total_ms += m.overlapped_wall_ms;
    }
    let avg_ms = total_ms / 100.0;
    println!(
        "[27B-A3B MoE Sim] HitRate={:.1}% | Avg Latency={:.2} ms/tok | Throughput={:.1} tok/s",
        sched.cache.hit_rate() * 100.0,
        avg_ms,
        1000.0 / avg_ms
    );

    // Paged KV-Cache simulation for 8,192 context tokens
    let sample = vec![0.25f32; 128];
    let mut kv = PagedKvCache::new(48, 4, 128, 512 * 1024 * 1024);
    for p in 0..(8192 / KV_PAGE_TOKENS) {
        kv.allocate_page(p * KV_PAGE_TOKENS, KV_PAGE_TOKENS, &sample, &sample);
    }
    println!(
        "[Paged KV-Cache @ 8K ctx] FP16 equiv={:.1} MiB -> VRAM={:.1} MiB + RAM Swap={:.1} MiB",
        kv.total_fp16_equivalent_bytes() as f64 / 1048576.0,
        kv.vram_used_bytes as f64 / 1048576.0,
        kv.ram_used_bytes as f64 / 1048576.0
    );

    let _ = std::fs::remove_file(&gguf_path);
    let _ = std::fs::remove_file(&fwb_path);
}
