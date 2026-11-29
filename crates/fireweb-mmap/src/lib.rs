pub mod converter;
pub mod format;
pub mod kv_cache;
pub mod mmap;
pub mod streaming;

#[cfg(test)]
mod tests {
    use crate::converter::{repack_q4_0_coalesced, ConverterConfig, FireWebMaster};
    use crate::format::{FWB_FLAG_COALESCED_Q4, FWB_FLAG_CRC32, FWB_FLAG_MOE, FWB_PAGE_SIZE};
    use crate::kv_cache::{dequantize_q4_asymmetric, quantize_q4_asymmetric, KvLocation, PagedKvCache, KV_PAGE_TOKENS};
    use crate::mmap::FwbMappedModel;
    use crate::streaming::{ExpertKey, ExpertVramCache, HardwareProfile, HybridScheduler, StagingRing, VramBudget};

    #[test]
    fn test_gguf_to_fwb_roundtrip_and_zero_copy_mmap() {
        let dir = std::env::temp_dir();
        let gguf_path = dir.join("fireweb_test_4bit.gguf");
        let fwb_path = dir.join("fireweb_test_4bit.fwb");

        FireWebMaster::write_synthetic_gguf(&gguf_path, 4, 8, 256).expect("write synthetic gguf");
        let cfg = ConverterConfig {
            coalesce_q4: true,
            compute_crc32: true,
            n_layers: 4,
            n_experts: 8,
            n_experts_used: 2,
            hidden_dim: 256,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            vocab_size: 512,
        };
        let stats = FireWebMaster::convert(&gguf_path, &fwb_path, cfg).expect("convert gguf->fwb");
        assert!(stats.tensor_count > 0);
        assert_eq!(stats.expert_entries, 32);

        let mapped = FwbMappedModel::open(&fwb_path).expect("mmap .fwb");
        assert_eq!(mapped.header().n_layers, 4);
        assert_eq!(mapped.header().n_experts, 8);
        assert_ne!(mapped.header().flags & FWB_FLAG_MOE, 0);
        assert_ne!(mapped.header().flags & FWB_FLAG_COALESCED_Q4, 0);
        assert_ne!(mapped.header().flags & FWB_FLAG_CRC32, 0);
        assert!(mapped.verify_all_checksums(), "CRC32 checksums must match");

        // Verify 4 KiB page alignment for all MoE experts and hot/cold sections
        assert_eq!(mapped.header().hot_data_offset as usize % FWB_PAGE_SIZE, 0);
        assert_eq!(mapped.header().cold_data_offset as usize % FWB_PAGE_SIZE, 0);
        for e in mapped.experts() {
            assert_eq!(e.file_offset as usize % FWB_PAGE_SIZE, 0);
            let slice = mapped.expert_slice(e.layer_idx, e.expert_idx).expect("expert slice");
            assert_eq!(slice.len(), e.byte_size as usize);
        }

        let _ = std::fs::remove_file(&gguf_path);
        let _ = std::fs::remove_file(&fwb_path);
    }

    #[test]
    fn test_q4_coalesced_repacking_preserves_bytes() {
        // 2 blocks of Q4_0 (36 bytes): [d0(2), qs0(16), d1(2), qs1(16)]
        let mut src = vec![0u8; 36];
        src[0..2].copy_from_slice(&[0xAA, 0xBB]);
        src[2..18].fill(0x11);
        src[18..20].copy_from_slice(&[0xCC, 0xDD]);
        src[20..36].fill(0x22);

        let coalesced = repack_q4_0_coalesced(&src);
        assert_eq!(&coalesced[0..4], &[0xAA, 0xBB, 0xCC, 0xDD]);
        assert!(coalesced[4..20].iter().all(|&b| b == 0x11));
        assert!(coalesced[20..36].iter().all(|&b| b == 0x22));
    }

    #[test]
    fn test_expert_cache_and_hybrid_streaming() {
        let hw = HardwareProfile::rtx_3050_8gb();
        let budget = VramBudget::plan(hw, 2_200 * 1024 * 1024, 1_024 * 1024 * 1024).unwrap();
        assert!(budget.expert_cache_budget > 4_000 * 1024 * 1024);

        let mut cache = ExpertVramCache::new(4);
        assert!(!cache.access(ExpertKey { layer: 0, expert: 0 }));
        assert!(cache.access(ExpertKey { layer: 0, expert: 0 })); // hit
        assert!(!cache.access(ExpertKey { layer: 0, expert: 1 }));
        assert!(!cache.access(ExpertKey { layer: 0, expert: 2 }));
        assert!(!cache.access(ExpertKey { layer: 0, expert: 3 }));
        assert!(!cache.access(ExpertKey { layer: 0, expert: 4 })); // triggers eviction
        assert_eq!(cache.evictions, 1);

        let mut ring = StagingRing::new(4096);
        let (slot, bytes) = ring.acquire_next_slot(&[7u8; 128]);
        assert_eq!(slot, 0);
        assert_eq!(bytes.len(), 128);

        let mut sched = HybridScheduler {
            hw,
            cache: ExpertVramCache::new(64),
            expert_bytes: 16 * 1024 * 1024,
            hot_shared_active_bytes_per_token: 400 * 1024 * 1024,
            hidden_dim: 2048,
            n_layers: 32,
            n_experts_used: 2,
            speculative_k: 4,
        };
        let routed = vec![vec![0, 1]; 32];
        let _warmup = sched.step_moe_token(&routed);
        let steady = sched.step_moe_token(&routed);
        assert_eq!(steady.cache_hits, 64);
        assert_eq!(steady.cache_misses, 0);
        assert!(steady.overlapped_wall_ms < 5.0);
    }

    #[test]
    fn test_kv_cache_q4_compression_and_paging() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let blk = quantize_q4_asymmetric(&src);
        let rec = dequantize_q4_asymmetric(&blk, src.len());
        let max_err = src
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.25, "Q4 error too high: {max_err}");

        // 18 MiB VRAM budget: 17 MiB FP16 sink+window + ~1 MiB Q4 leaves older Q4 pages swapped to RAM
        let mut kv = PagedKvCache::new(32, 4, 128, 18 * 1024 * 1024);
        for p in 0..30 {
            kv.allocate_page(p * KV_PAGE_TOKENS, KV_PAGE_TOKENS, &src, &src);
        }
        let has_sink = kv.pages()[0].location == KvLocation::VramFp16;
        let has_ram_swap = kv.pages().iter().any(|p| p.location == KvLocation::RamSwapQ4);
        let has_window = kv.pages().last().unwrap().location == KvLocation::VramFp16;
        assert!(has_sink, "sink page must remain FP16");
        assert!(has_window, "recent window page must remain FP16");
        assert!(has_ram_swap, "excess compressed pages must swap to RAM");
        assert!(kv.vram_used_bytes <= kv.vram_budget_bytes);
    }
}
