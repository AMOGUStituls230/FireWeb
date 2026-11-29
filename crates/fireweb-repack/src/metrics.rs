/// Fast CRC32 (IEEE 802.3) for tensor & MoE expert slice integrity verification.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Incremental CRC32 hasher for streaming large tensors without buffering them in RAM.
pub struct Crc32Hasher {
    state: u32,
}

impl Crc32Hasher {
    pub fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        self.state = crc;
    }

    pub fn finalize(self) -> u32 {
        !self.state
    }
}

impl Default for Crc32Hasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Memory-transaction & bandwidth efficiency model comparing GGUF AoS vs FWB SoA superblocks.
#[derive(Debug, Clone)]
pub struct BandwidthReport {
    pub quant_name: &'static str,
    pub gguf_block_bytes: usize,
    pub fwb_superblock_bytes: usize,
    pub blocks_per_superblock: usize,
    pub gguf_cache_line_touches_per_sb: usize,
    pub fwb_cache_line_touches_per_sb: usize,
    pub gguf_unaligned_loads_per_sb: usize,
    pub fwb_unaligned_loads_per_sb: usize,
    pub storage_overhead_pct: f64,
    pub effective_bandwidth_gain: f64,
}

/// Simulate 128-byte GPU cache-line transactions (RTX 3050 Ampere L1/L2) for a sequence of
/// blocks vs our 128B-aligned SoA superblocks.
pub fn analyze_bandwidth_gains() -> Vec<BandwidthReport> {
    // 1. Q4_K: 8 blocks = 2048 weights.
    // GGUF AoS: stride 144B. Every block straddles 2 cache lines (128B), plus scales[12] at +4
    // and d/dmin at +0..4 force separate non-coalesced scalar/unaligned loads per warp.
    // FWB_Q4K_SB: 8 blocks = 1152B = 9 * 128B exact! 0% padding overhead.
    // In AoS, a 32-thread warp reading block i's qs[128] across 8 blocks touches 8*2 = 16 cache lines
    // (144B is not 128B aligned, 7 of 8 blocks cross a 128B boundary), plus 8 metadata touches.
    // In SoA, qs[1024] is 8 * 128B (8 exact lines), scales+d_dmin is 128B (1 exact line) = 9 lines!
    let q4k_gguf_lines = simulate_128b_line_touches(144, 8);
    let q4k_fwb_lines = 1152 / 128; // 9 exact

    // 2. Q6_K: 4 blocks = 1024 weights.
    // GGUF AoS: stride 210B (not even 4-byte aligned!). Every block crosses 2-3 cache lines.
    // FWB_Q6K_SB: 4 blocks = 840B -> padded to 896B = 7 * 128B exact!
    let q6k_gguf_lines = simulate_128b_line_touches(210, 4);
    let q6k_fwb_lines = 896 / 128; // 7 exact

    // 3. Q8_0: 64 blocks = 2048 weights.
    // GGUF AoS: stride 34B. 64 * 34 = 2176B, but every block straddles 32B/128B boundaries
    // and d (f16) is at 34-byte stride (unaligned 2-byte offset for every odd block).
    // FWB_Q8_0_SB: 64 blocks = 2176B = 17 * 128B exact! 0% padding overhead!
    let q8_gguf_lines = simulate_128b_line_touches(34, 64);
    let q8_fwb_lines = 2176 / 128; // 17 exact

    vec![
        BandwidthReport {
            quant_name: "Q4_K -> FWB_Q4K_SB (8-blk SoA)",
            gguf_block_bytes: 144,
            fwb_superblock_bytes: 1152,
            blocks_per_superblock: 8,
            gguf_cache_line_touches_per_sb: q4k_gguf_lines,
            fwb_cache_line_touches_per_sb: q4k_fwb_lines,
            gguf_unaligned_loads_per_sb: 8, // 12-byte scales + unaligned block starts
            fwb_unaligned_loads_per_sb: 0,
            storage_overhead_pct: 0.0,
            effective_bandwidth_gain: q4k_gguf_lines as f64 / q4k_fwb_lines as f64,
        },
        BandwidthReport {
            quant_name: "Q6_K -> FWB_Q6K_SB (4-blk SoA)",
            gguf_block_bytes: 210,
            fwb_superblock_bytes: 896,
            blocks_per_superblock: 4,
            gguf_cache_line_touches_per_sb: q6k_gguf_lines,
            fwb_cache_line_touches_per_sb: q6k_fwb_lines,
            gguf_unaligned_loads_per_sb: 12, // 210B stride breaks 4B, 16B, 32B, 128B alignment
            fwb_unaligned_loads_per_sb: 0,
            storage_overhead_pct: (896.0 - 840.0) / 840.0 * 100.0,
            effective_bandwidth_gain: q6k_gguf_lines as f64 / q6k_fwb_lines as f64,
        },
        BandwidthReport {
            quant_name: "Q8_0 -> FWB_Q8_0_SB (64-blk SoA)",
            gguf_block_bytes: 34,
            fwb_superblock_bytes: 2176,
            blocks_per_superblock: 64,
            gguf_cache_line_touches_per_sb: q8_gguf_lines,
            fwb_cache_line_touches_per_sb: q8_fwb_lines,
            gguf_unaligned_loads_per_sb: 64, // 34B stride breaks 4B/32B/128B alignment on every block
            fwb_unaligned_loads_per_sb: 0,
            storage_overhead_pct: 0.0,
            effective_bandwidth_gain: q8_gguf_lines as f64 / q8_fwb_lines as f64,
        },
    ]
}

/// Counts how many 128-byte cache-line transactions are issued when a warp/SIMD kernel
/// accesses each AoS block individually at `block_stride` bytes.
fn simulate_128b_line_touches(block_stride: usize, n_blocks: usize) -> usize {
    let mut touches = 0;
    for i in 0..n_blocks {
        let start = i * block_stride;
        let end = start + block_stride - 1;
        let first_line = start / 128;
        let last_line = end / 128;
        touches += last_line - first_line + 1;
    }
    touches
}
