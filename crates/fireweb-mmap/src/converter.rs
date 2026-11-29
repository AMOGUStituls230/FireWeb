//! `FireWebMaster`: Converts `4bit.gguf` (GGUF v3) -> `4bit.fwb` (zero-copy, 4 KiB page-aligned).
//!
//! Key transformations performed by `FireWebMaster`:
//! 1. Parses GGUF v3 header, KV metadata, and tensor descriptors.
//! 2. Classifies tensors into `HotVram` (embeddings, attention, router, norms, head) vs
//!    `WarmRam`/`ColdMmap` (MoE experts or offloaded dense FFNs).
//! 3. Repacks Q4_0 blocks (18B/32 weights) into GPU-coalesced SoA layout (all `f16` scales
//!    followed by all packed 4-bit nibbles) to eliminate bank conflicts on RTX 3050.
//! 4. Groups MoE expert weights (`gate` + `up` + `down`) contiguously at 4 KiB page boundaries
//!    so an expert miss is 1 contiguous DMA/mmap read instead of 3 scattered seeks.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::format::{
    align_up, align_up_u64, as_bytes, compute_header_crc32, crc32, FwbDtype, FwbExpertEntry,
    FwbHeader, FwbTensorDesc, MemoryTier, FWB_FLAG_COALESCED_Q4, FWB_FLAG_CRC32, FWB_FLAG_MOE,
    FWB_MAGIC, FWB_PAGE_SIZE, FWB_VERSION,
};

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug, Clone, Copy)]
pub struct ConverterConfig {
    pub coalesce_q4: bool,
    pub compute_crc32: bool,
    pub n_layers: u32,
    pub n_experts: u32,
    pub n_experts_used: u32,
    pub hidden_dim: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
}

impl Default for ConverterConfig {
    fn default() -> Self {
        Self {
            coalesce_q4: true,
            compute_crc32: true,
            n_layers: 32,
            n_experts: 8,
            n_experts_used: 2,
            hidden_dim: 2048,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 128,
            vocab_size: 32000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConversionStats {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub tensor_count: usize,
    pub hot_vram_bytes: u64,
    pub cold_expert_bytes: u64,
    pub expert_entries: usize,
}

struct GgufTensorMeta {
    name: String,
    dims: [u64; 4],
    ndim: u8,
    ggml_type: u32,
    offset: u64,
    byte_size: u64,
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32) -> io::Result<()> {
    match vtype {
        0 | 1 | 7 => {
            r.seek(SeekFrom::Current(1))?;
        }
        2 | 3 => {
            r.seek(SeekFrom::Current(2))?;
        }
        4 | 5 | 6 => {
            r.seek(SeekFrom::Current(4))?;
        }
        8 => {
            let _ = read_gguf_string(r)?;
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            for _ in 0..count {
                skip_gguf_value(r, elem_type)?;
            }
        }
        10 | 11 | 12 => {
            r.seek(SeekFrom::Current(8))?;
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown gguf kv type {vtype}"),
            ))
        }
    }
    Ok(())
}

fn ggml_type_to_fwb(t: u32) -> FwbDtype {
    match t {
        0 => FwbDtype::F32,
        1 => FwbDtype::F16,
        2 => FwbDtype::Q4_0,
        8 => FwbDtype::Q8_0,
        12 => FwbDtype::Q4_K,
        14 => FwbDtype::Q6_K,
        _ => FwbDtype::Q4_0,
    }
}

fn ggml_byte_size(ggml_type: u32, n_elems: u64) -> u64 {
    match ggml_type {
        0 => n_elems * 4,
        1 => n_elems * 2,
        2 => (n_elems / 32) * 18,  // Q4_0: 32 weights -> 2B scale + 16B nibbles
        8 => (n_elems / 32) * 34,  // Q8_0: 32 weights -> 2B scale + 32B int8
        12 => (n_elems / 256) * 144, // Q4_K
        14 => (n_elems / 256) * 210, // Q6_K
        _ => (n_elems / 32) * 18,
    }
}

/// Repacks Q4_0 blocks `[d0: f16, qs0: 16B][d1: f16, qs1: 16B]...` into
/// GPU-coalesced SoA `[d0, d1, ...][qs0, qs1, ...]`.
pub fn repack_q4_0_coalesced(src: &[u8]) -> Vec<u8> {
    const BLOCK_BYTES: usize = 18;
    if src.len() % BLOCK_BYTES != 0 || src.is_empty() {
        return src.to_vec();
    }
    let n_blocks = src.len() / BLOCK_BYTES;
    let mut out = Vec::with_capacity(src.len());
    // Scales section (2 bytes per block)
    for i in 0..n_blocks {
        let base = i * BLOCK_BYTES;
        out.extend_from_slice(&src[base..base + 2]);
    }
    // Nibbles section (16 bytes per block)
    for i in 0..n_blocks {
        let base = i * BLOCK_BYTES;
        out.extend_from_slice(&src[base + 2..base + BLOCK_BYTES]);
    }
    out
}

fn parse_layer_and_expert(name: &str) -> (i16, i16, bool) {
    let mut layer_idx: i16 = -1;
    let mut expert_idx: i16 = -1;
    let parts: Vec<&str> = name.split('.').collect();
    for i in 0..parts.len() {
        if parts[i] == "blk" && i + 1 < parts.len() {
            if let Ok(l) = parts[i + 1].parse::<i16>() {
                layer_idx = l;
            }
        }
        if (parts[i] == "exp" || parts[i] == "experts") && i + 1 < parts.len() {
            if let Ok(e) = parts[i + 1].parse::<i16>() {
                expert_idx = e;
            }
        }
    }
    let is_cold = expert_idx >= 0 || name.contains("ffn_gate") || name.contains("ffn_up") || name.contains("ffn_down");
    let is_router = name.contains("ffn_gate_inp") || name.contains("router");
    (layer_idx, expert_idx, is_cold && !is_router)
}

pub struct FireWebMaster;

impl FireWebMaster {
    /// Converts a GGUF v3 file into a 4 KiB page-aligned `.fwb` file.
    pub fn convert<P: AsRef<Path>>(
        gguf_path: P,
        fwb_path: P,
        cfg: ConverterConfig,
    ) -> io::Result<ConversionStats> {
        let f_in = File::open(&gguf_path)?;
        let input_bytes = f_in.metadata()?.len();
        let mut reader = BufReader::new(f_in);

        let magic = read_u32(&mut reader)?;
        if magic != GGUF_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"));
        }
        let version = read_u32(&mut reader)?;
        if version != 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {version}"),
            ));
        }
        let tensor_count = read_u64(&mut reader)? as usize;
        let kv_count = read_u64(&mut reader)?;

        for _ in 0..kv_count {
            let _k = read_gguf_string(&mut reader)?;
            let vtype = read_u32(&mut reader)?;
            skip_gguf_value(&mut reader, vtype)?;
        }

        let mut gguf_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_gguf_string(&mut reader)?;
            let ndim = read_u32(&mut reader)? as u8;
            let mut dims = [1u64; 4];
            let mut n_elems = 1u64;
            for d in 0..(ndim as usize).min(4) {
                dims[d] = read_u64(&mut reader)?;
                n_elems *= dims[d];
            }
            let ggml_type = read_u32(&mut reader)?;
            let offset = read_u64(&mut reader)?;
            let byte_size = ggml_byte_size(ggml_type, n_elems);
            gguf_tensors.push(GgufTensorMeta {
                name,
                dims,
                ndim,
                ggml_type,
                offset,
                byte_size,
            });
        }

        let cur_pos = reader.stream_position()?;
        let data_start = align_up_u64(cur_pos, 32);

        // Separate Hot tensors vs Cold/Expert tensors (grouped by (layer, expert))
        let mut hot_tensors: Vec<(GgufTensorMeta, Vec<u8>)> = Vec::new();
        let mut expert_groups: BTreeMap<(i16, i16), Vec<(GgufTensorMeta, Vec<u8>)>> = BTreeMap::new();
        let mut dense_cold: Vec<(GgufTensorMeta, Vec<u8>)> = Vec::new();

        for t in gguf_tensors {
            reader.seek(SeekFrom::Start(data_start + t.offset))?;
            let mut raw = vec![0u8; t.byte_size as usize];
            reader.read_exact(&mut raw)?;

            let processed = if cfg.coalesce_q4 && ggml_type_to_fwb(t.ggml_type) == FwbDtype::Q4_0 {
                repack_q4_0_coalesced(&raw)
            } else {
                raw
            };

            let (layer_idx, expert_idx, is_cold) = parse_layer_and_expert(&t.name);
            if !is_cold {
                hot_tensors.push((t, processed));
            } else if expert_idx >= 0 && layer_idx >= 0 {
                expert_groups
                    .entry((layer_idx, expert_idx))
                    .or_default()
                    .push((t, processed));
            } else {
                dense_cold.push((t, processed));
            }
        }

        // Compute layout offsets (all sections 4 KiB page-aligned)
        let n_expert_entries = (cfg.n_layers as usize) * (cfg.n_experts as usize);
        let expert_index_offset = FWB_PAGE_SIZE as u64;
        let expert_index_bytes = n_expert_entries * std::mem::size_of::<FwbExpertEntry>();
        let tensor_table_offset =
            align_up_u64(expert_index_offset + expert_index_bytes as u64, FWB_PAGE_SIZE as u64);

        let total_tensors = hot_tensors.len()
            + dense_cold.len()
            + expert_groups.values().map(|v| v.len()).sum::<usize>();
        let tensor_table_bytes = total_tensors * std::mem::size_of::<FwbTensorDesc>();
        let hot_data_offset =
            align_up_u64(tensor_table_offset + tensor_table_bytes as u64, FWB_PAGE_SIZE as u64);

        let mut descs = Vec::with_capacity(total_tensors);
        let mut hot_blob = Vec::new();
        for (meta, data) in &hot_tensors {
            let aligned_off = align_up(hot_blob.len(), 64);
            hot_blob.resize(aligned_off, 0);
            let abs_off = hot_data_offset + hot_blob.len() as u64;
            let (layer_idx, expert_idx, _) = parse_layer_and_expert(&meta.name);
            let mut desc = FwbTensorDesc::default();
            desc.set_name(&meta.name);
            desc.dtype = ggml_type_to_fwb(meta.ggml_type) as u32;
            desc.tier = MemoryTier::HotVram as u8;
            desc.ndim = meta.ndim;
            desc.layer_idx = layer_idx;
            desc.expert_idx = expert_idx;
            desc.dims = meta.dims;
            desc.data_offset = abs_off;
            desc.data_size = data.len() as u64;
            desc.crc32 = if cfg.compute_crc32 { crc32(data) } else { 0 };
            descs.push(desc);
            hot_blob.extend_from_slice(data);
        }
        let hot_data_size = hot_blob.len() as u64;
        let cold_data_offset = align_up_u64(hot_data_offset + hot_data_size, FWB_PAGE_SIZE as u64);

        let mut cold_blob = Vec::new();
        let mut expert_entries = vec![FwbExpertEntry::default(); n_expert_entries];

        for ((layer, expert), group) in &expert_groups {
            let group_start_rel = align_up(cold_blob.len(), FWB_PAGE_SIZE);
            cold_blob.resize(group_start_rel, 0);
            let group_abs = cold_data_offset + group_start_rel as u64;

            for (meta, data) in group {
                let rel_off = align_up(cold_blob.len(), 64);
                cold_blob.resize(rel_off, 0);
                let abs_off = cold_data_offset + cold_blob.len() as u64;
                let mut desc = FwbTensorDesc::default();
                desc.set_name(&meta.name);
                desc.dtype = ggml_type_to_fwb(meta.ggml_type) as u32;
                desc.tier = MemoryTier::ColdMmap as u8;
                desc.ndim = meta.ndim;
                desc.layer_idx = *layer;
                desc.expert_idx = *expert;
                desc.dims = meta.dims;
                desc.data_offset = abs_off;
                desc.data_size = data.len() as u64;
                desc.crc32 = if cfg.compute_crc32 { crc32(data) } else { 0 };
                descs.push(desc);
                cold_blob.extend_from_slice(data);
            }

            let group_size = (cold_data_offset + cold_blob.len() as u64) - group_abs;
            let idx = (*layer as usize) * (cfg.n_experts as usize) + (*expert as usize);
            if idx < expert_entries.len() {
                expert_entries[idx] = FwbExpertEntry {
                    layer_idx: *layer as u32,
                    expert_idx: *expert as u32,
                    file_offset: group_abs,
                    byte_size: group_size,
                    hotness_hint: 1.0 / (cfg.n_experts.max(1) as f32),
                    reserved: 0,
                };
            }
        }

        for (meta, data) in &dense_cold {
            let rel_off = align_up(cold_blob.len(), FWB_PAGE_SIZE);
            cold_blob.resize(rel_off, 0);
            let abs_off = cold_data_offset + cold_blob.len() as u64;
            let (layer_idx, expert_idx, _) = parse_layer_and_expert(&meta.name);
            let mut desc = FwbTensorDesc::default();
            desc.set_name(&meta.name);
            desc.dtype = ggml_type_to_fwb(meta.ggml_type) as u32;
            desc.tier = MemoryTier::WarmRam as u8;
            desc.ndim = meta.ndim;
            desc.layer_idx = layer_idx;
            desc.expert_idx = expert_idx;
            desc.dims = meta.dims;
            desc.data_offset = abs_off;
            desc.data_size = data.len() as u64;
            desc.crc32 = if cfg.compute_crc32 { crc32(data) } else { 0 };
            descs.push(desc);
            cold_blob.extend_from_slice(data);
        }

        let cold_data_size = cold_blob.len() as u64;

        let mut flags = 0u32;
        if cfg.n_experts > 0 {
            flags |= FWB_FLAG_MOE;
        }
        if cfg.coalesce_q4 {
            flags |= FWB_FLAG_COALESCED_Q4;
        }
        if cfg.compute_crc32 {
            flags |= FWB_FLAG_CRC32;
        }

        let mut header = FwbHeader {
            magic: FWB_MAGIC,
            version: FWB_VERSION,
            flags,
            arch_id: 1,
            n_layers: cfg.n_layers,
            n_experts: cfg.n_experts,
            n_experts_used: cfg.n_experts_used,
            hidden_dim: cfg.hidden_dim,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            vocab_size: cfg.vocab_size,
            tensor_count: descs.len() as u32,
            expert_index_offset,
            tensor_table_offset,
            hot_data_offset,
            hot_data_size,
            cold_data_offset,
            cold_data_size,
            header_crc32: 0,
            reserved: [0; 3],
        };
        header.header_crc32 = compute_header_crc32(&header);

        let f_out = File::create(&fwb_path)?;
        let mut w = BufWriter::new(f_out);

        // 1. Write 4 KiB header page
        let mut page0 = vec![0u8; FWB_PAGE_SIZE];
        let hdr_bytes = unsafe { as_bytes(&header) };
        page0[..hdr_bytes.len()].copy_from_slice(hdr_bytes);
        w.write_all(&page0)?;

        // 2. Write expert index at expert_index_offset
        for e in &expert_entries {
            w.write_all(unsafe { as_bytes(e) })?;
        }
        let cur = expert_index_offset + expert_index_bytes as u64;
        if cur < tensor_table_offset {
            w.write_all(&vec![0u8; (tensor_table_offset - cur) as usize])?;
        }

        // 3. Write tensor table
        for d in &descs {
            w.write_all(unsafe { as_bytes(d) })?;
        }
        let cur = tensor_table_offset + tensor_table_bytes as u64;
        if cur < hot_data_offset {
            w.write_all(&vec![0u8; (hot_data_offset - cur) as usize])?;
        }

        // 4. Write hot data
        w.write_all(&hot_blob)?;
        let cur = hot_data_offset + hot_data_size;
        if cur < cold_data_offset {
            w.write_all(&vec![0u8; (cold_data_offset - cur) as usize])?;
        }

        // 5. Write cold data
        w.write_all(&cold_blob)?;
        w.flush()?;

        let output_bytes = cold_data_offset + cold_data_size;
        Ok(ConversionStats {
            input_bytes,
            output_bytes,
            tensor_count: descs.len(),
            hot_vram_bytes: hot_data_size,
            cold_expert_bytes: cold_data_size,
            expert_entries: n_expert_entries,
        })
    }

    /// Writes a valid synthetic 4-bit GGUF v3 file for testing and benchmarking.
    pub fn write_synthetic_gguf<P: AsRef<Path>>(
        path: P,
        n_layers: u32,
        n_experts: u32,
        hidden_dim: u32,
    ) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        let mut tensors: Vec<(String, [u64; 2], Vec<u8>)> = Vec::new();

        // Shared embedding (Q4_0)
        let emb_elems = (hidden_dim as u64) * 512;
        tensors.push((
            "token_embd.weight".to_string(),
            [hidden_dim as u64, 512],
            vec![0x3Cu8; (emb_elems as usize / 32) * 18],
        ));

        for l in 0..n_layers {
            let attn_elems = (hidden_dim as u64) * (hidden_dim as u64);
            let q4_bytes = (attn_elems as usize / 32) * 18;
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                [hidden_dim as u64, hidden_dim as u64],
                vec![0x5Au8; q4_bytes],
            ));
            if n_experts > 0 {
                // Router gate
                tensors.push((
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    [hidden_dim as u64, n_experts as u64],
                    vec![0x11u8; (hidden_dim as usize * n_experts as usize / 32).max(1) * 18],
                ));
                for e in 0..n_experts {
                    for proj in ["ffn_gate", "ffn_up", "ffn_down"] {
                        let exp_bytes = ((hidden_dim as usize * 128) / 32) * 18;
                        tensors.push((
                            format!("blk.{l}.exp.{e}.{proj}.weight"),
                            [hidden_dim as u64, 128],
                            vec![((l + e) as u8) ^ 0xA5; exp_bytes],
                        ));
                    }
                }
            }
        }

        // GGUF v3 Header
        w.write_all(&GGUF_MAGIC.to_le_bytes())?;
        w.write_all(&3u32.to_le_bytes())?;
        w.write_all(&(tensors.len() as u64).to_le_bytes())?;
        w.write_all(&0u64.to_le_bytes())?; // kv_count = 0

        let mut offset = 0u64;
        for (name, dims, data) in &tensors {
            let nb = name.as_bytes();
            w.write_all(&(nb.len() as u64).to_le_bytes())?;
            w.write_all(nb)?;
            w.write_all(&2u32.to_le_bytes())?; // ndim = 2
            w.write_all(&dims[0].to_le_bytes())?;
            w.write_all(&dims[1].to_le_bytes())?;
            w.write_all(&2u32.to_le_bytes())?; // GGML_TYPE_Q4_0
            w.write_all(&offset.to_le_bytes())?;
            offset += data.len() as u64;
        }

        let cur = w.stream_position()?;
        let aligned = align_up_u64(cur, 32);
        if aligned > cur {
            w.write_all(&vec![0u8; (aligned - cur) as usize])?;
        }
        for (_, _, data) in &tensors {
            w.write_all(data)?;
        }
        w.flush()
    }
}
