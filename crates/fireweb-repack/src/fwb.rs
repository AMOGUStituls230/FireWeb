use crate::f16::f16_to_f32;

pub const FWB_MAGIC: [u8; 4] = *b"FWB1";
pub const FWB_MOE_MAGIC: [u8; 4] = *b"FWBM";
pub const FWB_VERSION: u32 = 1;
pub const FWB_SUPERBLOCK_ALIGN: usize = 128;
pub const FWB_PAGE_ALIGN: usize = 4096;

pub const FWB_Q4K_SB_BLOCKS: usize = 8;
pub const FWB_Q4K_SB_ELEMS: usize = 8 * 256; // 2048 weights
pub const FWB_Q4K_SB_BYTES: usize = 1152; // 9 * 128B exact, 0 padding

pub const FWB_Q6K_SB_BLOCKS: usize = 4;
pub const FWB_Q6K_SB_ELEMS: usize = 4 * 256; // 1024 weights
pub const FWB_Q6K_SB_BYTES: usize = 896; // 7 * 128B exact (56B tail pad)

pub const FWB_Q8_0_SB_BLOCKS: usize = 64;
pub const FWB_Q8_0_SB_ELEMS: usize = 64 * 32; // 2048 weights
pub const FWB_Q8_0_SB_BYTES: usize = 2176; // 17 * 128B exact, 0 padding

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum FwbQuantType {
    F32 = 0,
    F16Sb = 1,
    Q8_0Sb = 2,
    Q4KSb = 3,
    Q6KSb = 4,
}

impl FwbQuantType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16Sb),
            2 => Some(Self::Q8_0Sb),
            3 => Some(Self::Q4KSb),
            4 => Some(Self::Q6KSb),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MoeProjRole {
    Gate = 0,
    Up = 1,
    Down = 2,
    SharedGate = 3,
    SharedUp = 4,
    SharedDown = 5,
}

impl MoeProjRole {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Gate),
            1 => Some(Self::Up),
            2 => Some(Self::Down),
            3 => Some(Self::SharedGate),
            4 => Some(Self::SharedUp),
            5 => Some(Self::SharedDown),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FwbHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub flags: u32,
    pub superblock_align: u32,
    pub page_align: u32,
    pub n_tensors: u64,
    pub n_moe_entries: u64,
    pub metadata_offset: u64,
    pub metadata_len: u64,
    pub tensor_dir_offset: u64,
    pub moe_index_offset: u64,
    pub data_offset: u64,
}

impl FwbHeader {
    pub const SIZE: usize = 128;

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.superblock_align.to_le_bytes());
        buf[16..20].copy_from_slice(&self.page_align.to_le_bytes());
        buf[24..32].copy_from_slice(&self.n_tensors.to_le_bytes());
        buf[32..40].copy_from_slice(&self.n_moe_entries.to_le_bytes());
        buf[40..48].copy_from_slice(&self.metadata_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&self.metadata_len.to_le_bytes());
        buf[56..64].copy_from_slice(&self.tensor_dir_offset.to_le_bytes());
        buf[64..72].copy_from_slice(&self.moe_index_offset.to_le_bytes());
        buf[72..80].copy_from_slice(&self.data_offset.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Option<Self> {
        let magic: [u8; 4] = buf[0..4].try_into().ok()?;
        if magic != FWB_MAGIC {
            return None;
        }
        Some(Self {
            magic,
            version: u32::from_le_bytes(buf[4..8].try_into().ok()?),
            flags: u32::from_le_bytes(buf[8..12].try_into().ok()?),
            superblock_align: u32::from_le_bytes(buf[12..16].try_into().ok()?),
            page_align: u32::from_le_bytes(buf[16..20].try_into().ok()?),
            n_tensors: u64::from_le_bytes(buf[24..32].try_into().ok()?),
            n_moe_entries: u64::from_le_bytes(buf[32..40].try_into().ok()?),
            metadata_offset: u64::from_le_bytes(buf[40..48].try_into().ok()?),
            metadata_len: u64::from_le_bytes(buf[48..56].try_into().ok()?),
            tensor_dir_offset: u64::from_le_bytes(buf[56..64].try_into().ok()?),
            moe_index_offset: u64::from_le_bytes(buf[64..72].try_into().ok()?),
            data_offset: u64::from_le_bytes(buf[72..80].try_into().ok()?),
        })
    }
}

#[derive(Debug, Clone)]
pub struct FwbTensorDesc {
    pub name: String,
    pub quant_type: FwbQuantType,
    pub dims: [u64; 4],
    pub n_dims: u32,
    pub n_elements: u64,
    pub n_superblocks: u64,
    pub data_offset: u64,
    pub data_bytes: u64,
    pub crc32: u32,
    pub is_moe_split: bool,
}

impl FwbTensorDesc {
    pub const SIZE: usize = 160;

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        let name_bytes = self.name.as_bytes();
        let copy_len = name_bytes.len().min(64);
        buf[0..2].copy_from_slice(&(copy_len as u16).to_le_bytes());
        buf[2..2 + copy_len].copy_from_slice(&name_bytes[..copy_len]);
        buf[68..72].copy_from_slice(&(self.quant_type as u32).to_le_bytes());
        buf[72..76].copy_from_slice(&self.n_dims.to_le_bytes());
        for i in 0..4 {
            let off = 80 + i * 8;
            buf[off..off + 8].copy_from_slice(&self.dims[i].to_le_bytes());
        }
        buf[112..120].copy_from_slice(&self.n_elements.to_le_bytes());
        buf[120..128].copy_from_slice(&self.n_superblocks.to_le_bytes());
        buf[128..136].copy_from_slice(&self.data_offset.to_le_bytes());
        buf[136..144].copy_from_slice(&self.data_bytes.to_le_bytes());
        buf[144..148].copy_from_slice(&self.crc32.to_le_bytes());
        buf[148..152].copy_from_slice(&(self.is_moe_split as u32).to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Option<Self> {
        let name_len = u16::from_le_bytes(buf[0..2].try_into().ok()?) as usize;
        let name = String::from_utf8(buf[2..2 + name_len.min(64)].to_vec()).ok()?;
        let quant_type = FwbQuantType::from_u32(u32::from_le_bytes(buf[68..72].try_into().ok()?))?;
        let n_dims = u32::from_le_bytes(buf[72..76].try_into().ok()?);
        let mut dims = [0u64; 4];
        for i in 0..4 {
            let off = 80 + i * 8;
            dims[i] = u64::from_le_bytes(buf[off..off + 8].try_into().ok()?);
        }
        Some(Self {
            name,
            quant_type,
            dims,
            n_dims,
            n_elements: u64::from_le_bytes(buf[112..120].try_into().ok()?),
            n_superblocks: u64::from_le_bytes(buf[120..128].try_into().ok()?),
            data_offset: u64::from_le_bytes(buf[128..136].try_into().ok()?),
            data_bytes: u64::from_le_bytes(buf[136..144].try_into().ok()?),
            crc32: u32::from_le_bytes(buf[144..148].try_into().ok()?),
            is_moe_split: u32::from_le_bytes(buf[148..152].try_into().ok()?) != 0,
        })
    }
}

#[derive(Debug, Clone)]
pub struct FwbMoeHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub n_layers: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub n_shared_experts: u32,
    pub n_entries: u64,
}

impl FwbMoeHeader {
    pub const SIZE: usize = 32;

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.n_layers.to_le_bytes());
        buf[12..16].copy_from_slice(&self.n_experts.to_le_bytes());
        buf[16..20].copy_from_slice(&self.top_k.to_le_bytes());
        buf[20..24].copy_from_slice(&self.n_shared_experts.to_le_bytes());
        buf[24..32].copy_from_slice(&self.n_entries.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Option<Self> {
        let magic: [u8; 4] = buf[0..4].try_into().ok()?;
        if magic != FWB_MOE_MAGIC {
            return None;
        }
        Some(Self {
            magic,
            version: u32::from_le_bytes(buf[4..8].try_into().ok()?),
            n_layers: u32::from_le_bytes(buf[8..12].try_into().ok()?),
            n_experts: u32::from_le_bytes(buf[12..16].try_into().ok()?),
            top_k: u32::from_le_bytes(buf[16..20].try_into().ok()?),
            n_shared_experts: u32::from_le_bytes(buf[20..24].try_into().ok()?),
            n_entries: u64::from_le_bytes(buf[24..32].try_into().ok()?),
        })
    }
}

#[derive(Debug, Clone)]
pub struct FwbMoeEntry {
    pub layer_id: u32,
    pub expert_id: u32,
    pub role: MoeProjRole,
    pub quant_type: FwbQuantType,
    pub rows: u32,
    pub cols: u32,
    pub n_superblocks: u32,
    pub crc32: u32,
    pub file_offset: u64,
    pub byte_len: u64,
}

impl FwbMoeEntry {
    pub const SIZE: usize = 48;

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        buf[0..4].copy_from_slice(&self.layer_id.to_le_bytes());
        buf[4..8].copy_from_slice(&self.expert_id.to_le_bytes());
        buf[8..12].copy_from_slice(&(self.role as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(self.quant_type as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&self.rows.to_le_bytes());
        buf[20..24].copy_from_slice(&self.cols.to_le_bytes());
        buf[24..28].copy_from_slice(&self.n_superblocks.to_le_bytes());
        buf[28..32].copy_from_slice(&self.crc32.to_le_bytes());
        buf[32..40].copy_from_slice(&self.file_offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.byte_len.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Option<Self> {
        Some(Self {
            layer_id: u32::from_le_bytes(buf[0..4].try_into().ok()?),
            expert_id: u32::from_le_bytes(buf[4..8].try_into().ok()?),
            role: MoeProjRole::from_u32(u32::from_le_bytes(buf[8..12].try_into().ok()?))?,
            quant_type: FwbQuantType::from_u32(u32::from_le_bytes(buf[12..16].try_into().ok()?))?,
            rows: u32::from_le_bytes(buf[16..20].try_into().ok()?),
            cols: u32::from_le_bytes(buf[20..24].try_into().ok()?),
            n_superblocks: u32::from_le_bytes(buf[24..28].try_into().ok()?),
            crc32: u32::from_le_bytes(buf[28..32].try_into().ok()?),
            file_offset: u64::from_le_bytes(buf[32..40].try_into().ok()?),
            byte_len: u64::from_le_bytes(buf[40..48].try_into().ok()?),
        })
    }
}

/// Repacks 1..=8 GGUF Q4_K blocks (144B each) into 1 FWB_Q4K_SB (1152B = 9 * 128B, 0 padding).
/// Layout (SoA, 128B-aligned):
///   [0..1024]   qs: 8 * 128B (each warp reads 128B coalesced)
///   [1024..1120] scales: 8 * 12B (4-byte aligned per block)
///   [1120..1152] d_dmin: 8 * 4B (packed (d: u16, dmin: u16) as u32)
pub fn pack_q4k_superblock(gguf_blocks: &[u8], out_sb: &mut [u8; FWB_Q4K_SB_BYTES]) {
    out_sb.fill(0);
    let n_blocks = gguf_blocks.len() / 144;
    debug_assert!(n_blocks <= FWB_Q4K_SB_BLOCKS);
    for b in 0..n_blocks {
        let src = &gguf_blocks[b * 144..(b + 1) * 144];
        // qs: 128B
        out_sb[b * 128..(b + 1) * 128].copy_from_slice(&src[16..144]);
        // scales: 12B
        out_sb[1024 + b * 12..1024 + (b + 1) * 12].copy_from_slice(&src[4..16]);
        // d, dmin: 4B
        out_sb[1120 + b * 4..1120 + (b + 1) * 4].copy_from_slice(&src[0..4]);
    }
}

/// Bit-exact dequantizer for FWB_Q4K_SB (1152B -> 2048 f32 weights).
pub fn dequantize_fwb_q4k_superblock(sb: &[u8; FWB_Q4K_SB_BYTES], out: &mut [f32; FWB_Q4K_SB_ELEMS]) {
    for b in 0..FWB_Q4K_SB_BLOCKS {
        let d_off = 1120 + b * 4;
        let d = f16_to_f32(u16::from_le_bytes([sb[d_off], sb[d_off + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([sb[d_off + 2], sb[d_off + 3]]));
        let scales = &sb[1024 + b * 12..1024 + (b + 1) * 12];
        let qs = &sb[b * 128..(b + 1) * 128];

        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        for j in 0..4 {
            sc[j] = scales[j] & 63;
            mn[j] = scales[j + 4] & 63;
        }
        for j in 4..8 {
            sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
            mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        }

        let block_out = &mut out[b * 256..(b + 1) * 256];
        let mut y_idx = 0;
        let mut q_idx = 0;
        let mut is = 0;
        for _chunk in 0..4 {
            let d1 = d * (sc[is] as f32);
            let m1 = dmin * (mn[is] as f32);
            let d2 = d * (sc[is + 1] as f32);
            let m2 = dmin * (mn[is + 1] as f32);

            for l in 0..32 {
                block_out[y_idx + l] = d1 * ((qs[q_idx + l] & 0x0F) as f32) - m1;
            }
            for l in 0..32 {
                block_out[y_idx + 32 + l] = d2 * ((qs[q_idx + l] >> 4) as f32) - m2;
            }
            y_idx += 64;
            q_idx += 32;
            is += 2;
        }
    }
}

/// Repacks 1..=4 GGUF Q6_K blocks (210B each) into 1 FWB_Q6K_SB (896B = 7 * 128B).
/// Layout (SoA, 128B-aligned):
///   [0..512]   ql: 4 * 128B
///   [512..768] qh: 4 * 64B
///   [768..832] scales: 4 * 16B
///   [832..840] d: 4 * 2B
///   [840..896] zeroed padding (56B)
pub fn pack_q6k_superblock(gguf_blocks: &[u8], out_sb: &mut [u8; FWB_Q6K_SB_BYTES]) {
    out_sb.fill(0);
    let n_blocks = gguf_blocks.len() / 210;
    debug_assert!(n_blocks <= FWB_Q6K_SB_BLOCKS);
    for b in 0..n_blocks {
        let src = &gguf_blocks[b * 210..(b + 1) * 210];
        out_sb[b * 128..(b + 1) * 128].copy_from_slice(&src[0..128]);
        out_sb[512 + b * 64..512 + (b + 1) * 64].copy_from_slice(&src[128..192]);
        out_sb[768 + b * 16..768 + (b + 1) * 16].copy_from_slice(&src[192..208]);
        out_sb[832 + b * 2..832 + (b + 1) * 2].copy_from_slice(&src[208..210]);
    }
}

/// Bit-exact dequantizer for FWB_Q6K_SB (896B -> 1024 f32 weights).
pub fn dequantize_fwb_q6k_superblock(sb: &[u8; FWB_Q6K_SB_BYTES], out: &mut [f32; FWB_Q6K_SB_ELEMS]) {
    for b in 0..FWB_Q6K_SB_BLOCKS {
        let ql = &sb[b * 128..(b + 1) * 128];
        let qh = &sb[512 + b * 64..512 + (b + 1) * 64];
        let scales = &sb[768 + b * 16..768 + (b + 1) * 16];
        let d = f16_to_f32(u16::from_le_bytes([sb[832 + b * 2], sb[832 + b * 2 + 1]]));
        let block_out = &mut out[b * 256..(b + 1) * 256];

        for half in 0..2 {
            let ql_h = &ql[half * 64..];
            let qh_h = &qh[half * 32..];
            let sc_h = &scales[half * 8..];
            let out_h = &mut block_out[half * 128..];

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i8 - 32;
                let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32;
                let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
                let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32;

                out_h[l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                out_h[l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                out_h[l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                out_h[l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

/// Repacks 1..=64 GGUF Q8_0 blocks (34B each) into 1 FWB_Q8_0_SB (2176B = 17 * 128B, 0 padding).
/// Layout (SoA, 128B-aligned):
///   [0..2048]    qs: 64 * 32B (16 * 128B)
///   [2048..2176] d:  64 * 2B  (1 * 128B)
pub fn pack_q8_0_superblock(gguf_blocks: &[u8], out_sb: &mut [u8; FWB_Q8_0_SB_BYTES]) {
    out_sb.fill(0);
    let n_blocks = gguf_blocks.len() / 34;
    debug_assert!(n_blocks <= FWB_Q8_0_SB_BLOCKS);
    for b in 0..n_blocks {
        let src = &gguf_blocks[b * 34..(b + 1) * 34];
        out_sb[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
        out_sb[2048 + b * 2..2048 + (b + 1) * 2].copy_from_slice(&src[0..2]);
    }
}

/// Bit-exact dequantizer for FWB_Q8_0_SB (2176B -> 2048 f32 weights).
pub fn dequantize_fwb_q8_0_superblock(
    sb: &[u8; FWB_Q8_0_SB_BYTES],
    out: &mut [f32; FWB_Q8_0_SB_ELEMS],
) {
    for b in 0..FWB_Q8_0_SB_BLOCKS {
        let d = f16_to_f32(u16::from_le_bytes([sb[2048 + b * 2], sb[2048 + b * 2 + 1]]));
        let qs = &sb[b * 32..(b + 1) * 32];
        let block_out = &mut out[b * 32..(b + 1) * 32];
        for i in 0..32 {
            block_out[i] = d * (qs[i] as i8 as f32);
        }
    }
}
