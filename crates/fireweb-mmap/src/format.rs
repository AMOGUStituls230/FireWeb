//! FireWeb `.fwb` binary format specification and zero-copy structures.
//!
//! Layout:
//! - `[0 .. 4096)`                  : `FwbHeader` (4 KiB page-aligned)
//! - `[expert_index_offset ..)`     : `[FwbExpertEntry; n_layers * n_experts]` (4 KiB aligned)
//! - `[tensor_table_offset ..)`     : `[FwbTensorDesc; tensor_count]` (4 KiB aligned)
//! - `[hot_data_offset ..)`         : Hot shared weights (Embeddings, Attention, Routers, Norms, Head)
//! - `[cold_data_offset ..)`        : Cold/Warm weights (Contiguous 4 KiB-aligned MoE experts or offloaded FFNs)

pub const FWB_MAGIC: [u8; 8] = *b"FWB1\0\0\0\0";
pub const FWB_VERSION: u32 = 1;
pub const FWB_PAGE_SIZE: usize = 4096;

pub const FWB_FLAG_MOE: u32 = 1 << 0;
pub const FWB_FLAG_COALESCED_Q4: u32 = 1 << 1;
pub const FWB_FLAG_CRC32: u32 = 1 << 2;

#[repr(u32)]
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwbDtype {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q8_0 = 3,
    Q6_K = 4,
    Q4_K = 5,
    Q4_0 = 6,
}

impl FwbDtype {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::BF16),
            3 => Some(Self::Q8_0),
            4 => Some(Self::Q6_K),
            5 => Some(Self::Q4_K),
            6 => Some(Self::Q4_0),
            _ => None,
        }
    }

    pub fn bits_per_weight(self) -> f64 {
        match self {
            Self::F32 => 32.0,
            Self::F16 | Self::BF16 => 16.0,
            Self::Q8_0 => 8.5,
            Self::Q6_K => 6.5625,
            Self::Q4_K => 4.5,
            Self::Q4_0 => 4.5,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTier {
    /// Pinned permanently in RTX 3050 8GB VRAM (embeddings, attention, routers, norms).
    HotVram = 0,
    /// Resident in 16GB system RAM (or VRAM hot-expert cache).
    WarmRam = 1,
    /// Zero-copy mmap'd from NVMe `.fwb` file on demand.
    ColdMmap = 2,
}

impl MemoryTier {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::HotVram),
            1 => Some(Self::WarmRam),
            2 => Some(Self::ColdMmap),
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FwbHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub arch_id: u32,
    pub n_layers: u32,
    pub n_experts: u32,
    pub n_experts_used: u32,
    pub hidden_dim: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub tensor_count: u32,
    pub expert_index_offset: u64,
    pub tensor_table_offset: u64,
    pub hot_data_offset: u64,
    pub hot_data_size: u64,
    pub cold_data_offset: u64,
    pub cold_data_size: u64,
    pub header_crc32: u32,
    pub reserved: [u32; 3],
}

impl Default for FwbHeader {
    fn default() -> Self {
        Self {
            magic: FWB_MAGIC,
            version: FWB_VERSION,
            flags: FWB_FLAG_CRC32,
            arch_id: 1,
            n_layers: 0,
            n_experts: 0,
            n_experts_used: 0,
            hidden_dim: 0,
            n_heads: 0,
            n_kv_heads: 0,
            head_dim: 0,
            vocab_size: 0,
            tensor_count: 0,
            expert_index_offset: 0,
            tensor_table_offset: 0,
            hot_data_offset: 0,
            hot_data_size: 0,
            cold_data_offset: 0,
            cold_data_size: 0,
            header_crc32: 0,
            reserved: [0; 3],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FwbTensorDesc {
    pub name: [u8; 64],
    pub dtype: u32,
    pub tier: u8,
    pub ndim: u8,
    pub layer_idx: i16,
    pub expert_idx: i16,
    pub reserved: u16,
    pub dims: [u64; 4],
    pub data_offset: u64,
    pub data_size: u64,
    pub crc32: u32,
    pub pad: u32,
}

impl Default for FwbTensorDesc {
    fn default() -> Self {
        Self {
            name: [0; 64],
            dtype: FwbDtype::Q4_0 as u32,
            tier: MemoryTier::HotVram as u8,
            ndim: 1,
            layer_idx: -1,
            expert_idx: -1,
            reserved: 0,
            dims: [0; 4],
            data_offset: 0,
            data_size: 0,
            crc32: 0,
            pad: 0,
        }
    }
}

impl FwbTensorDesc {
    pub fn name_str(&self) -> &str {
        let len = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..len]).unwrap_or("<invalid-utf8>")
    }

    pub fn set_name(&mut self, s: &str) {
        self.name = [0; 64];
        let bytes = s.as_bytes();
        let n = bytes.len().min(63);
        self.name[..n].copy_from_slice(&bytes[..n]);
    }
}

/// Contiguous 4 KiB-aligned MoE expert descriptor (packs gate + up + down together).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FwbExpertEntry {
    pub layer_idx: u32,
    pub expert_idx: u32,
    pub file_offset: u64,
    pub byte_size: u64,
    pub hotness_hint: f32,
    pub reserved: u32,
}

#[inline]
pub const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

#[inline]
pub const fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

/// Fast IEEE CRC32 checksum (no external dependencies).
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

/// Serialize a `#[repr(C)]` POD struct to a byte slice.
pub unsafe fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    std::slice::from_raw_parts((val as *const T) as *const u8, std::mem::size_of::<T>())
}

/// Compute header CRC32 with `header_crc32` field zeroed.
pub fn compute_header_crc32(hdr: &FwbHeader) -> u32 {
    let mut copy = *hdr;
    copy.header_crc32 = 0;
    let bytes = unsafe { as_bytes(&copy) };
    crc32(bytes)
}
