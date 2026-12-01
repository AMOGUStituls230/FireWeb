//! `.fwbc3` (`FWC3`) single-slab binary cache and overlapped Win32 sequential
//! reader -> 3-buffer `PinnedBuf` DMA ring loader.
//!
//! Eliminates:
//! - `.fwb` header + 157k+ `tokenizer_metadata` re-parsing on cache hits
//! - ~200 individual `cuMemAlloc_v2` calls (replaced by 1 contiguous 256B-aligned slab)
//! - `BufReader` extra host memory copy (reads directly into `PinnedBuf::as_mut_slice()`)

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use fireweb_master::fwb::{
    FWB_FLAG_HAS_SLAB, FWB_FLAG_HAS_TOKENIZER, FWB_HEADER_SIZE, FWB_TENSOR_ENTRY_SIZE, FwbHeader,
    FwbTensorEntry, TENSOR_FLAG_MOE_ROUTED, TENSOR_FLAG_MOE_SHARED, TensorRole,
};
use fireweb_master::gguf::GgmlType;

use crate::cuda::{CudaContext, CudaEvent, DeviceBuf, PinnedBuf, PinnedDevBuf};
use crate::model::TransformerConfig;

pub const FWBC3_MAGIC: &[u8; 4] = b"FWC3";
pub const FWBC3_VERSION: u32 = 5; // v5: 128B-aligned pair-packed Q4_FWB warp layout (1152B pair slots)
pub const SLAB_ALIGN: u64 = 256;
pub const SLAB_CHUNK_BYTES: usize = 64 * 1024 * 1024;
const RING_BUFS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FwbSignature {
    pub file_len: u64,
    pub mtime_sec: u64,
    pub mtime_nsec: u32,
}

/// Read source `.fwb` file length + modification timestamp without opening or parsing it.
#[allow(dead_code)]
pub fn fwb_signature(path: &Path) -> Result<FwbSignature, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("stat {path:?}: {e}"))?;
    let file_len = meta.len();
    let (mtime_sec, mtime_nsec) = match meta.modified() {
        Ok(t) => match t.duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => (d.as_secs(), d.subsec_nanos()),
            Err(_) => (0, 0),
        },
        Err(_) => (0, 0),
    };
    Ok(FwbSignature {
        file_len,
        mtime_sec,
        mtime_nsec,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSpec {
    pub is_kda: bool,
    pub is_mla: bool,
    pub is_moe: bool,
    pub shexp_inter: u32,
    pub kda_has_dt_bias: bool,
    pub mla_has_gate: bool,
    pub has_q_norm: bool,
    pub has_k_norm: bool,
    pub has_exp_bias: bool,
    pub has_shexp: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlabEntry {
    pub name: String,
    pub offset: u64,
    pub len: u64,
}

#[derive(Clone)]
pub struct SlabHeader {
    pub fwb_sig: FwbSignature,
    pub config: TransformerConfig,
    pub vocab: u32,
    pub eos_id: u32,
    pub embd_dtype_u32: u32,
    pub embd_cols: u32,
    pub embd_row_bytes: u32,
    pub gemv_packed: bool,
    pub shexp_inter: u32,
    pub layer_specs: Vec<LayerSpec>,
    pub total_slab_bytes: u64,
    pub embd_raw_len: u64,
    pub toc: Vec<SlabEntry>,
}

impl SlabHeader {
    pub fn embd_dtype(&self) -> GgmlType {
        GgmlType::from_u32(self.embd_dtype_u32)
    }

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        if self.layer_specs.len() != self.config.n_layers {
            return Err(format!(
                "layer_specs len {} != config.n_layers {}",
                self.layer_specs.len(),
                self.config.n_layers
            ));
        }
        let mut out = Vec::with_capacity(4096);
        let c = &self.config;
        write_u64(&mut out, c.n_layers as u64);
        write_u32(&mut out, c.hidden_dim);
        write_u32(&mut out, c.intermediate_dim);
        write_u32(&mut out, c.n_q_heads);
        write_u32(&mut out, c.n_kv_heads);
        write_u32(&mut out, c.head_dim);
        write_u32(&mut out, c.max_seq);
        write_u32(&mut out, c.n_experts);
        write_u32(&mut out, c.top_k);
        write_f32(&mut out, c.rope_theta);
        write_f32(&mut out, c.rms_eps);
        write_u32(&mut out, c.moe_inter);
        write_u32(&mut out, c.n_exp_groups);
        write_u32(&mut out, c.topk_group);
        write_f32(&mut out, c.routed_scale);
        write_bool(&mut out, c.bailing_gate);
        write_f32(&mut out, c.kda_lower_bound);
        write_u32(&mut out, c.mla_q_lora);
        write_u32(&mut out, c.mla_kv_lora);
        write_u32(&mut out, c.mla_qk_nope);
        write_u32(&mut out, c.mla_rope_dim);
        write_u32(&mut out, c.mla_v_dim);

        write_u32(&mut out, self.vocab);
        write_u32(&mut out, self.eos_id);
        write_u32(&mut out, self.embd_dtype_u32);
        write_u32(&mut out, self.embd_cols);
        write_u32(&mut out, self.embd_row_bytes);
        write_bool(&mut out, self.gemv_packed);
        write_u32(&mut out, self.shexp_inter);
        write_u64(&mut out, self.total_slab_bytes);
        write_u64(&mut out, self.embd_raw_len);

        write_u32(&mut out, self.layer_specs.len() as u32);
        for ls in &self.layer_specs {
            write_bool(&mut out, ls.is_kda);
            write_bool(&mut out, ls.is_mla);
            write_bool(&mut out, ls.is_moe);
            write_u32(&mut out, ls.shexp_inter);
            write_bool(&mut out, ls.kda_has_dt_bias);
            write_bool(&mut out, ls.mla_has_gate);
            write_bool(&mut out, ls.has_q_norm);
            write_bool(&mut out, ls.has_k_norm);
            write_bool(&mut out, ls.has_exp_bias);
            write_bool(&mut out, ls.has_shexp);
        }

        write_u32(&mut out, self.toc.len() as u32);
        for e in &self.toc {
            let nb = e.name.as_bytes();
            write_u32(&mut out, nb.len() as u32);
            out.extend_from_slice(nb);
            write_u64(&mut out, e.offset);
            write_u64(&mut out, e.len);
        }
        Ok(out)
    }

    pub fn decode(fwb_sig: FwbSignature, bytes: &[u8]) -> Option<Self> {
        let mut cur = ByteCursor::new(bytes);
        let config = TransformerConfig {
            name: "fwb-model",
            n_layers: cur.read_u64()? as usize,
            hidden_dim: cur.read_u32()?,
            intermediate_dim: cur.read_u32()?,
            n_q_heads: cur.read_u32()?,
            n_kv_heads: cur.read_u32()?,
            head_dim: cur.read_u32()?,
            max_seq: cur.read_u32()?,
            n_experts: cur.read_u32()?,
            top_k: cur.read_u32()?,
            rope_theta: cur.read_f32()?,
            rms_eps: cur.read_f32()?,
            moe_inter: cur.read_u32()?,
            n_exp_groups: cur.read_u32()?,
            topk_group: cur.read_u32()?,
            routed_scale: cur.read_f32()?,
            bailing_gate: cur.read_bool()?,
            kda_lower_bound: cur.read_f32()?,
            mla_q_lora: cur.read_u32()?,
            mla_kv_lora: cur.read_u32()?,
            mla_qk_nope: cur.read_u32()?,
            mla_rope_dim: cur.read_u32()?,
            mla_v_dim: cur.read_u32()?,
        };

        let vocab = cur.read_u32()?;
        let eos_id = cur.read_u32()?;
        let embd_dtype_u32 = cur.read_u32()?;
        let embd_cols = cur.read_u32()?;
        let embd_row_bytes = cur.read_u32()?;
        let gemv_packed = cur.read_bool()?;
        let shexp_inter = cur.read_u32()?;
        let total_slab_bytes = cur.read_u64()?;
        let embd_raw_len = cur.read_u64()?;

        let n_ls = cur.read_u32()? as usize;
        if n_ls != config.n_layers {
            return None;
        }
        let mut layer_specs = Vec::with_capacity(n_ls);
        for _ in 0..n_ls {
            layer_specs.push(LayerSpec {
                is_kda: cur.read_bool()?,
                is_mla: cur.read_bool()?,
                is_moe: cur.read_bool()?,
                shexp_inter: cur.read_u32()?,
                kda_has_dt_bias: cur.read_bool()?,
                mla_has_gate: cur.read_bool()?,
                has_q_norm: cur.read_bool()?,
                has_k_norm: cur.read_bool()?,
                has_exp_bias: cur.read_bool()?,
                has_shexp: cur.read_bool()?,
            });
        }

        let n_toc = cur.read_u32()? as usize;
        let mut toc = Vec::with_capacity(n_toc);
        for _ in 0..n_toc {
            let name = cur.read_string()?;
            let offset = cur.read_u64()?;
            let len = cur.read_u64()?;
            if offset % SLAB_ALIGN != 0 {
                return None;
            }
            if offset.checked_add(len)? > total_slab_bytes {
                return None;
            }
            toc.push(SlabEntry { name, offset, len });
        }

        if cur.remaining() != 0 {
            return None;
        }

        Some(Self {
            fwb_sig,
            config,
            vocab,
            eos_id,
            embd_dtype_u32,
            embd_cols,
            embd_row_bytes,
            gemv_packed,
            shexp_inter,
            layer_specs,
            total_slab_bytes,
            embd_raw_len,
            toc,
        })
    }
}

pub struct LoadedSlab<'a> {
    pub slab: DeviceBuf<'a>,
    pub header: SlabHeader,
    pub embd_raw: Vec<u8>,
    /// Host-mapped (UVA) Q4_K token-embedding table extracted from the slab so
    /// it does not occupy VRAM. `Some` only when the slab contained a raw
    /// `token_embd.weight` Q4_K blob (legacy layout).
    pub embd_host: Option<PinnedDevBuf<'a>>,
    pub entries: HashMap<String, (u64, usize)>,
}

impl<'a> LoadedSlab<'a> {
    #[allow(dead_code)]
    pub fn view(&self, name: &str) -> Option<DeviceBuf<'a>> {
        self.entries
            .get(name)
            .map(|&(off, len)| self.slab.view(off as usize, len))
    }

    pub fn take_view(&mut self, name: &str) -> Option<DeviceBuf<'a>> {
        self.entries
            .remove(name)
            .map(|(off, len)| self.slab.view(off as usize, len))
    }

    pub fn take_view_req(&mut self, name: &str) -> Result<DeviceBuf<'a>, String> {
        self.take_view(name)
            .ok_or_else(|| format!("missing .fwbc3 slab entry {name}"))
    }
}

#[inline]
pub fn align_up(v: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

/// Compute 256-byte-aligned offsets for all blobs inside a single contiguous slab.
pub fn build_slab_toc(blobs: &[(String, Vec<u8>)]) -> (Vec<SlabEntry>, u64) {
    let mut toc = Vec::with_capacity(blobs.len());
    let mut cursor = 0u64;
    for (name, data) in blobs {
        let offset = align_up(cursor, SLAB_ALIGN);
        let len = data.len() as u64;
        toc.push(SlabEntry {
            name: name.clone(),
            offset,
            len,
        });
        cursor = offset + len;
    }
    let total_slab_bytes = align_up(cursor, SLAB_ALIGN);
    (toc, total_slab_bytes)
}

fn write_zeros<W: Write>(w: &mut W, mut count: u64) -> Result<(), String> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let n = (count as usize).min(ZEROS.len());
        w.write_all(&ZEROS[..n]).map_err(|e| e.to_string())?;
        count -= n as u64;
    }
    Ok(())
}

fn write_slab_blobs<W: Write>(
    w: &mut W,
    header: &SlabHeader,
    blobs: &[(String, Vec<u8>)],
) -> Result<(), String> {
    let mut written = 0u64;
    for (entry, (name, bytes)) in header.toc.iter().zip(blobs.iter()) {
        if entry.name != *name || entry.len != bytes.len() as u64 {
            return Err(format!(
                "toc mismatch at {}: expected ({}, {}), got ({}, {})",
                name, entry.name, entry.len, name, bytes.len()
            ));
        }
        if entry.offset < written {
            return Err(format!("overlapping slab entry {name}"));
        }
        let pad = entry.offset - written;
        if pad > 0 {
            write_zeros(w, pad)?;
            written += pad;
        }
        w.write_all(bytes).map_err(|e| e.to_string())?;
        written += bytes.len() as u64;
    }
    if header.total_slab_bytes > written {
        write_zeros(w, header.total_slab_bytes - written)?;
    }
    Ok(())
}

/// Write a `.fwbc3` cache file atomically via `.fwbc3.tmp` + rename.
#[allow(dead_code)]
pub fn write_fwbc3(
    path: &Path,
    header: &SlabHeader,
    embd_raw: &[u8],
    blobs: &[(String, Vec<u8>)],
) -> Result<(), String> {
    if embd_raw.len() as u64 != header.embd_raw_len {
        return Err(format!(
            "embd_raw len mismatch: slice={} header={}",
            embd_raw.len(),
            header.embd_raw_len
        ));
    }
    if blobs.len() != header.toc.len() {
        return Err(format!(
            "blobs len {} != header.toc len {}",
            blobs.len(),
            header.toc.len()
        ));
    }
    let hdr_bytes = header.encode()?;
    let tmp = path.with_extension("fwbc3.tmp");
    let f = File::create(&tmp).map_err(|e| format!("create {tmp:?}: {e}"))?;
    let mut w = std::io::BufWriter::with_capacity(16 * 1024 * 1024, f);

    w.write_all(FWBC3_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&FWBC3_VERSION.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&header.fwb_sig.file_len.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&header.fwb_sig.mtime_sec.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&header.fwb_sig.mtime_nsec.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(hdr_bytes.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
    if !embd_raw.is_empty() {
        w.write_all(embd_raw).map_err(|e| e.to_string())?;
    }

    write_slab_blobs(&mut w, header, blobs)?;

    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {tmp:?}: {e}"))?;
    Ok(())
}

fn infer_slab_tensor_meta(name: &str, embd_dtype: GgmlType) -> (GgmlType, TensorRole, i32, u16) {
    let layer_id = if let Some(rest) = name.strip_prefix("blk.") {
        rest.split('.')
            .next()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(-1)
    } else {
        -1
    };
    let base = name.rsplit('.').next().unwrap_or(name);

    let role = match base {
        "lm_head" => TensorRole::LmHead,
        "output_norm" => TensorRole::OutputNorm,
        "attn_norm" => TensorRole::AttnNorm,
        "ffn_norm" => TensorRole::FfnNorm,
        "wqkv" | "kda_qkvfg" | "kda_qkvfgb" => TensorRole::AttnQkv,
        "wo" => TensorRole::AttnOutput,
        "w_gu_exps" | "w_down_exps" => TensorRole::MoeExpertPacked,
        "router" => TensorRole::MoeRouter,
        "wgu" | "wdown" => TensorRole::FfnDense,
        _ if base.starts_with("shexp") => TensorRole::MoeSharedExpert,
        _ => TensorRole::Unknown,
    };

    let flags = match role {
        TensorRole::MoeExpertPacked => TENSOR_FLAG_MOE_ROUTED,
        TensorRole::MoeSharedExpert => TENSOR_FLAG_MOE_SHARED,
        _ => 0,
    };

    let ggml_type = if base.ends_with("norm")
        || base == "kda_dt"
        || base == "kda_a"
        || base.starts_with("kda_conv_")
        || base == "kda_beta"
        || base.contains("bias")
        || base == "router"
        || base == "shexp_gate"
        || base == "mla_gate"
    {
        GgmlType::F32
    } else if base == "wqkv"
        || base == "wo"
        || base == "wgu"
        || base == "wdown"
        || base == "w_gu_exps"
        || base == "w_down_exps"
        || base == "lm_head"
        || base == "kda_qkvfgb"
        || base == "kda_qkvfg"
        || base.starts_with("mla_")
        || base.starts_with("shexp_w")
    {
        GgmlType::Q4FwbMrp
    } else if base.contains("embd") {
        embd_dtype
    } else {
        GgmlType::F32
    };

    (ggml_type, role, layer_id, flags)
}

/// Upgrade an `.fwb` file in place (atomically via `<fwb_path>.tmp`) by preserving its raw
/// `metadata` and `tokenizer` sections verbatim and embedding the pre-packed `"FWC3"` slab
/// container + updated `FwbTensorEntry` index with `FWB_FLAG_HAS_SLAB`.
pub fn upgrade_fwb_with_slab(
    fwb_path: &Path,
    header: &SlabHeader,
    embd_raw: &[u8],
    blobs: &[(String, Vec<u8>)],
) -> Result<(), String> {
    if embd_raw.len() as u64 != header.embd_raw_len {
        return Err(format!(
            "embd_raw len mismatch: slice={} header={}",
            embd_raw.len(),
            header.embd_raw_len
        ));
    }
    if blobs.len() != header.toc.len() {
        return Err(format!(
            "blobs len {} != header.toc len {}",
            blobs.len(),
            header.toc.len()
        ));
    }
    let slab_hdr_bytes = header.encode()?;

    // Read existing FwbHeader + verbatim metadata and tokenizer bytes, then close handle
    // before replacing fwb_path (required on Windows).
    let (old_hdr, metadata_raw, tokenizer_raw) = {
        let mut src = File::open(fwb_path).map_err(|e| format!("open {fwb_path:?}: {e}"))?;
        let mut hbuf = [0u8; FWB_HEADER_SIZE];
        src.read_exact(&mut hbuf)
            .map_err(|e| format!("read FWB header {fwb_path:?}: {e}"))?;
        let old_hdr = FwbHeader::from_bytes(&hbuf)
            .map_err(|e| format!("invalid FWB header {fwb_path:?}: {e}"))?;

        let meta_len = usize::try_from(old_hdr.metadata_size)
            .map_err(|_| "metadata_size exceeds usize".to_string())?;
        let mut metadata_raw = vec![0u8; meta_len];
        if meta_len > 0 {
            src.seek(SeekFrom::Start(old_hdr.metadata_offset))
                .map_err(|e| format!("seek metadata {fwb_path:?}: {e}"))?;
            src.read_exact(&mut metadata_raw)
                .map_err(|e| format!("read metadata {fwb_path:?}: {e}"))?;
        }

        let tok_len = usize::try_from(old_hdr.tokenizer_size)
            .map_err(|_| "tokenizer_size exceeds usize".to_string())?;
        let mut tokenizer_raw = vec![0u8; tok_len];
        if tok_len > 0 {
            src.seek(SeekFrom::Start(old_hdr.tokenizer_offset))
                .map_err(|e| format!("seek tokenizer {fwb_path:?}: {e}"))?;
            src.read_exact(&mut tokenizer_raw)
                .map_err(|e| format!("read tokenizer {fwb_path:?}: {e}"))?;
        }

        (old_hdr, metadata_raw, tokenizer_raw)
    };

    let metadata_offset = FWB_HEADER_SIZE as u64;
    let metadata_size = metadata_raw.len() as u64;
    let tokenizer_offset = align_up(metadata_offset + metadata_size, 64);
    let tokenizer_size = tokenizer_raw.len() as u64;
    let tok_end_64 = align_up(tokenizer_offset + tokenizer_size, 64);
    let layer_index_offset = tok_end_64;
    let layer_index_size = 0u64;
    let tensor_index_offset = tok_end_64;

    let embd_dtype = header.embd_dtype();
    let mut name_pool = Vec::new();
    let mut tensor_entries = Vec::with_capacity(header.toc.len());
    for entry in &header.toc {
        let name_bytes = entry.name.as_bytes();
        let name_offset = u32::try_from(name_pool.len())
            .map_err(|_| "FWB name_pool exceeds u32".to_string())?;
        let name_len = u32::try_from(name_bytes.len())
            .map_err(|_| format!("tensor name too long: {}", entry.name))?;
        name_pool.extend_from_slice(name_bytes);

        let (ggml_type, role, layer_id, flags) = infer_slab_tensor_meta(&entry.name, embd_dtype);
        tensor_entries.push(FwbTensorEntry {
            name: entry.name.clone(),
            name_offset,
            name_len,
            ggml_type,
            n_dims: 1,
            dims: [entry.len, 1, 1, 1],
            layer_id,
            expert_id: -1,
            role,
            flags,
            crc32: 0,
            data_offset: 0,
            byte_size: entry.len,
            quant_block_elems: 0,
            quant_block_bytes: 0,
            reserved: 0,
        });
    }

    let tensor_index_size =
        (tensor_entries.len() * FWB_TENSOR_ENTRY_SIZE + 4 + name_pool.len()) as u64;
    let data_offset = align_up(tensor_index_offset + tensor_index_size, 4096);
    let fwc3_payload_start = 24u64
        .checked_add(slab_hdr_bytes.len() as u64)
        .and_then(|v| v.checked_add(embd_raw.len() as u64))
        .ok_or_else(|| "FWC3 header size overflow".to_string())?;
    let slab_rel_offset = align_up(fwc3_payload_start, SLAB_ALIGN);
    let slab_abs_offset = data_offset
        .checked_add(slab_rel_offset)
        .ok_or_else(|| "slab_abs_offset overflow".to_string())?;
    let data_size = slab_rel_offset
        .checked_add(header.total_slab_bytes)
        .ok_or_else(|| "data_size overflow".to_string())?;

    for (te, entry) in tensor_entries.iter_mut().zip(header.toc.iter()) {
        te.data_offset = slab_abs_offset + entry.offset;
    }

    let mut new_hdr = old_hdr;
    new_hdr.flags |= FWB_FLAG_HAS_SLAB;
    if !tokenizer_raw.is_empty() {
        new_hdr.flags |= FWB_FLAG_HAS_TOKENIZER;
    }
    new_hdr.tensor_count = tensor_entries.len() as u64;
    new_hdr.metadata_offset = metadata_offset;
    new_hdr.metadata_size = metadata_size;
    new_hdr.tokenizer_offset = tokenizer_offset;
    new_hdr.tokenizer_size = tokenizer_size;
    new_hdr.layer_index_offset = layer_index_offset;
    new_hdr.layer_index_size = layer_index_size;
    new_hdr.tensor_index_offset = tensor_index_offset;
    new_hdr.tensor_index_size = tensor_index_size;
    new_hdr.data_offset = data_offset;
    new_hdr.data_size = data_size;

    let mut tmp_os = fwb_path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = PathBuf::from(tmp_os);

    let write_res: Result<(), String> = (|| {
        let f = File::create(&tmp).map_err(|e| format!("create {tmp:?}: {e}"))?;
        let mut w = std::io::BufWriter::with_capacity(16 * 1024 * 1024, f);

        // 128B header placeholder
        w.write_all(&[0u8; FWB_HEADER_SIZE])
            .map_err(|e| e.to_string())?;

        // Verbatim metadata + 64B pad
        if !metadata_raw.is_empty() {
            w.write_all(&metadata_raw).map_err(|e| e.to_string())?;
        }
        write_zeros(&mut w, tokenizer_offset - (metadata_offset + metadata_size))?;

        // Verbatim tokenizer + 64B pad
        if !tokenizer_raw.is_empty() {
            w.write_all(&tokenizer_raw).map_err(|e| e.to_string())?;
        }
        write_zeros(&mut w, tok_end_64 - (tokenizer_offset + tokenizer_size))?;

        // Updated tensor index + name_pool + 4096B pad to data_offset
        for te in &tensor_entries {
            te.write_record(&mut w).map_err(|e| e.to_string())?;
        }
        w.write_all(&(name_pool.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        if !name_pool.is_empty() {
            w.write_all(&name_pool).map_err(|e| e.to_string())?;
        }
        write_zeros(&mut w, data_offset - (tensor_index_offset + tensor_index_size))?;

        // Embedded FWC3 container at data_offset
        w.write_all(FWBC3_MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&FWBC3_VERSION.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(slab_hdr_bytes.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&slab_rel_offset.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&slab_hdr_bytes).map_err(|e| e.to_string())?;
        if !embd_raw.is_empty() {
            w.write_all(embd_raw).map_err(|e| e.to_string())?;
        }
        write_zeros(&mut w, slab_rel_offset - fwc3_payload_start)?;

        // Slab blobs padded to 256B offsets + total_slab_bytes
        write_slab_blobs(&mut w, header, blobs)?;

        // Finalize header at offset 0 with updated CRC32
        w.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        let hdr_bytes = new_hdr.to_bytes();
        w.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }

    #[cfg(windows)]
    {
        if std::fs::rename(&tmp, fwb_path).is_err() {
            if fwb_path.exists() {
                if let Err(e) = std::fs::remove_file(fwb_path) {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(format!("remove old {fwb_path:?}: {e}"));
                }
            }
            if let Err(e) = std::fs::rename(&tmp, fwb_path) {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("rename {tmp:?} -> {fwb_path:?}: {e}"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Err(e) = std::fs::rename(&tmp, fwb_path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("rename {tmp:?} -> {fwb_path:?}: {e}"));
        }
    }

    Ok(())
}

/// Delete legacy sidecar cache files (`<stem>.fwbc`, `.fwbc2`, `.fwbc3`) if present.
pub fn cleanup_sidecar_caches(fwb_path: &Path) {
    for ext in ["fwbc", "fwbc2", "fwbc3"] {
        let _ = std::fs::remove_file(fwb_path.with_extension(ext));
    }
}

#[cfg(windows)]
fn open_sequential(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_SEQUENTIAL_SCAN)
        .open(path)
}

#[cfg(not(windows))]
fn open_sequential(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// Open `.fwbc3` sequentially, validate magic/version/signature, decode `SlabHeader`,
/// and read optional CPU `embd_raw`. Leaves `File` positioned at byte 0 of the weight slab.
#[allow(dead_code)]
pub fn read_fwbc3_header(
    path: &Path,
    expected_sig: &FwbSignature,
) -> Option<(File, SlabHeader, Vec<u8>)> {
    let mut file = open_sequential(path).ok()?;
    let mut pre = [0u8; 32];
    file.read_exact(&mut pre).ok()?;
    if &pre[0..4] != FWBC3_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]);
    if version != FWBC3_VERSION {
        return None;
    }
    let file_len = u64::from_le_bytes(pre[8..16].try_into().ok()?);
    let mtime_sec = u64::from_le_bytes(pre[16..24].try_into().ok()?);
    let mtime_nsec = u32::from_le_bytes(pre[24..28].try_into().ok()?);
    let sig = FwbSignature {
        file_len,
        mtime_sec,
        mtime_nsec,
    };
    if sig != *expected_sig {
        return None;
    }
    let hdr_len = u32::from_le_bytes(pre[28..32].try_into().ok()?) as usize;
    if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 {
        return None;
    }
    let mut hdr_buf = vec![0u8; hdr_len];
    file.read_exact(&mut hdr_buf).ok()?;
    let header = SlabHeader::decode(sig, &hdr_buf)?;
    let embd_len = usize::try_from(header.embd_raw_len).ok()?;
    let mut embd_raw = vec![0u8; embd_len];
    if embd_len > 0 {
        file.read_exact(&mut embd_raw).ok()?;
    }
    Some((file, header, embd_raw))
}

/// Open an `.fwb` file sequentially, check `FWB_FLAG_HAS_SLAB`, seek directly to
/// `hdr.data_offset` (skipping metadata and tokenizer KVs), decode the embedded `"FWC3"`
/// `SlabHeader` + `embd_raw`, and position `File` at `hdr.data_offset + slab_rel_offset`.
fn read_embedded_fwb_header(fwb_path: &Path) -> Result<Option<(File, SlabHeader, Vec<u8>)>, String> {
    let mut file = open_sequential(fwb_path).map_err(|e| format!("open {fwb_path:?}: {e}"))?;
    let mut hbuf = [0u8; FWB_HEADER_SIZE];
    file.read_exact(&mut hbuf)
        .map_err(|e| format!("read FWB header {fwb_path:?}: {e}"))?;
    let hdr = FwbHeader::from_bytes(&hbuf)
        .map_err(|e| format!("invalid FWB header {fwb_path:?}: {e}"))?;

    if (hdr.flags & FWB_FLAG_HAS_SLAB) == 0 {
        return Ok(None);
    }

    file.seek(SeekFrom::Start(hdr.data_offset))
        .map_err(|e| format!("seek embedded FWC3 in {fwb_path:?}: {e}"))?;

    let mut pre = [0u8; 24];
    file.read_exact(&mut pre)
        .map_err(|e| format!("read embedded FWC3 preamble in {fwb_path:?}: {e}"))?;
    if &pre[0..4] != FWBC3_MAGIC {
        return Err(format!("embedded FWC3 magic mismatch in {fwb_path:?}"));
    }
    let version = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]);
    if version != FWBC3_VERSION {
        return Err(format!(
            "embedded FWC3 version mismatch in {fwb_path:?}: {version}"
        ));
    }
    let hdr_len = u32::from_le_bytes(pre[8..12].try_into().unwrap()) as usize;
    if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 {
        return Err(format!(
            "invalid embedded FWC3 header len in {fwb_path:?}: {hdr_len}"
        ));
    }
    let slab_rel_offset = u64::from_le_bytes(pre[12..20].try_into().unwrap());

    let mut hdr_buf = vec![0u8; hdr_len];
    file.read_exact(&mut hdr_buf)
        .map_err(|e| format!("read embedded SlabHeader in {fwb_path:?}: {e}"))?;
    let unused_sig = FwbSignature {
        file_len: 0,
        mtime_sec: 0,
        mtime_nsec: 0,
    };
    let header = SlabHeader::decode(unused_sig, &hdr_buf)
        .ok_or_else(|| format!("corrupt embedded SlabHeader in {fwb_path:?}"))?;

    let embd_len = usize::try_from(header.embd_raw_len)
        .map_err(|_| "embd_raw_len exceeds usize".to_string())?;
    let mut embd_raw = vec![0u8; embd_len];
    if embd_len > 0 {
        file.read_exact(&mut embd_raw)
            .map_err(|e| format!("read embedded embd_raw in {fwb_path:?}: {e}"))?;
    }

    let slab_abs = hdr
        .data_offset
        .checked_add(slab_rel_offset)
        .ok_or_else(|| "embedded slab offset overflow".to_string())?;
    file.seek(SeekFrom::Start(slab_abs))
        .map_err(|e| format!("seek embedded slab in {fwb_path:?}: {e}"))?;

    Ok(Some((file, header, embd_raw)))
}

#[derive(Clone, Copy)]
struct PinnedSliceRaw {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PinnedSliceRaw {}

impl PinnedSliceRaw {
    unsafe fn as_mut_slice(&mut self, n: usize) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, n.min(self.len)) }
    }
}

fn alloc_pinned_ring<'a>(
    ctx: &'a CudaContext,
    total_slab_bytes: u64,
) -> Result<(Vec<PinnedBuf<'a>>, usize), String> {
    let desired = (total_slab_bytes as usize).clamp(4096, SLAB_CHUNK_BYTES);
    let mut candidates = Vec::with_capacity(3);
    candidates.push(desired);
    if desired > 32 * 1024 * 1024 {
        candidates.push(32 * 1024 * 1024);
    }
    if desired > 16 * 1024 * 1024 {
        candidates.push(16 * 1024 * 1024);
    }

    let mut last_err = String::new();
    for cap in candidates {
        let mut pins = Vec::with_capacity(RING_BUFS);
        let mut ok = true;
        for _ in 0..RING_BUFS {
            match ctx.alloc_pinned(cap) {
                Ok(p) => pins.push(p),
                Err(e) => {
                    last_err = e;
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return Ok((pins, cap));
        }
    }
    Err(format!("failed to allocate 3x pinned ring buffers: {last_err}"))
}

fn read_exact_or_eof(file: &mut File, dst: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0usize;
    while filled < dst.len() {
        match file.read(&mut dst[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// Load a `.fwbc3` cache file via overlapped Win32 sequential reads directly into a
/// 3-buffer `PinnedBuf` ring and async DMA into a single `DeviceBuf` allocation.
///
/// Returns `Ok(None)` on cache miss (missing file, bad magic/version, or `.fwb` signature mismatch).
pub fn read_fwbc3<'a>(
    ctx: &'a CudaContext,
    fwbc3_path: &Path,
    expected_sig: &FwbSignature,
) -> Result<Option<LoadedSlab<'a>>, String> {
    let Some((file, header, embd_raw)) = read_fwbc3_header(fwbc3_path, expected_sig) else {
        return Ok(None);
    };
    Ok(Some(slab_from_file(ctx, file, header, embd_raw)?))
}

/// Load the GPU slab embedded inside an `.fwb` (`FWB_FLAG_HAS_SLAB`). Returns
/// `Ok(None)` when the file has no embedded slab.
pub fn read_embedded_fwb<'a>(
    ctx: &'a CudaContext,
    fwb_path: &Path,
) -> Result<Option<LoadedSlab<'a>>, String> {
    let Some((file, header, embd_raw)) = read_embedded_fwb_header(fwb_path)? else {
        return Ok(None);
    };
    Ok(Some(slab_from_file(ctx, file, header, embd_raw)?))
}

/// Stream `total_slab_bytes` from `file` (already positioned at slab start)
/// into a single device allocation via the pinned-ring DMA pipeline.
///
/// VRAM optimization: when the slab embeds a raw Q4_K `token_embd.weight`
/// blob (legacy layout, `embd_raw_len == 0`), that region is streamed into a
/// host-mapped `PinnedDevBuf` instead of VRAM and the device slab is compacted
/// around it (entries after the region are shifted down by the aligned region
/// size). `embed_q4_k_f32` reads embedding rows through the UVA mapping, so
/// generated ids are unchanged while ~100-300 MiB of VRAM is freed.
fn slab_from_file<'a>(
    ctx: &'a CudaContext,
    mut file: File,
    mut header: SlabHeader,
    embd_raw: Vec<u8>,
) -> Result<LoadedSlab<'a>, String> {
    let total_bytes = usize::try_from(header.total_slab_bytes)
        .map_err(|_| "slab size exceeds usize".to_string())?;

    // Decide whether to extract token_embd.weight to host-mapped memory.
    // (start_in_slab, aligned_region_len, payload_len); None = no extraction.
    let mut skip: Option<(usize, usize, usize)> = None;
    let mut embd_pdb: Option<PinnedDevBuf<'a>> = None;
    if header.embd_raw_len == 0 && header.embd_dtype() == GgmlType::Q4K && total_bytes > 0 {
        if let Some(e) = header.toc.iter().find(|e| e.name == "token_embd.weight") {
            let elen = e.len as usize;
            if elen > 0 && (e.offset as usize) < total_bytes {
                let off = e.offset as usize;
                let slen = (align_up(e.len, SLAB_ALIGN) as usize).min(total_bytes - off);
                // Fall back to the device-resident layout if pinned host
                // allocation fails (correctness first, VRAM saving best-effort).
                if let Ok(pdb) = ctx.alloc_pinned_dev(elen) {
                    embd_pdb = Some(pdb);
                    skip = Some((off, slen, elen));
                }
            }
        }
    }
    let (skip_start, skip_len, embd_len) =
        skip.map_or((usize::MAX, 0usize, 0usize), |(a, b, c)| (a, b, c));
    let extract = skip.is_some();
    let slab_bytes = total_bytes - skip_len;
    let slab_dev = ctx.alloc_bytes(slab_bytes)?;

    if total_bytes > 0 {
        let stream = ctx.create_stream()?;
        let (pins, chunk_bytes) = alloc_pinned_ring(ctx, header.total_slab_bytes)?;
        let events: [CudaEvent<'a>; RING_BUFS] = [
            ctx.create_event()?,
            ctx.create_event()?,
            ctx.create_event()?,
        ];

        let mut raw_slices = [
            PinnedSliceRaw {
                ptr: pins[0].ptr,
                len: pins[0].len,
            },
            PinnedSliceRaw {
                ptr: pins[1].ptr,
                len: pins[1].len,
            },
            PinnedSliceRaw {
                ptr: pins[2].ptr,
                len: pins[2].len,
            },
        ];

        // Raw view into the host-mapped embedding buffer for the reader thread.
        let embd_slice_raw = embd_pdb.as_mut().map(|p| {
            let s = p.as_mut_slice();
            PinnedSliceRaw {
                ptr: s.as_mut_ptr(),
                len: s.len(),
            }
        });

        let (free_tx, free_rx) = mpsc::channel::<usize>();
        // (buf_idx == usize::MAX) marks a skipped slab region: `bytes` file
        // bytes were consumed but nothing was uploaded.
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(usize, usize), String>>();
        for idx in 0..RING_BUFS {
            free_tx
                .send(idx)
                .map_err(|e| format!("ring init send: {e}"))?;
        }

        let mut upload_res: Result<(), String> = Ok(());
        let reader_res: Result<(), String> = std::thread::scope(|scope| {
            let reader_handle = scope.spawn(move || -> Result<(), String> {
                let mut pos = 0usize; // slab-file offset consumed (incl. skip region)
                while pos < total_bytes {
                    if extract && pos == skip_start {
                        // Stream the embedding payload into host-mapped pinned
                        // memory, then seek over the 256B alignment padding.
                        let mut embd_view = embd_slice_raw.expect("embd slice");
                        let dst = unsafe { embd_view.as_mut_slice(embd_len) };
                        let read_n = match read_exact_or_eof(&mut file, dst) {
                            Ok(n) => n,
                            Err(e) => {
                                let msg = format!("read token_embd slab entry: {e}");
                                let _ = ready_tx.send(Err(msg.clone()));
                                return Err(msg);
                            }
                        };
                        if read_n != embd_len {
                            let msg = "unexpected EOF in token_embd slab entry".to_string();
                            let _ = ready_tx.send(Err(msg.clone()));
                            return Err(msg);
                        }
                        let pad = skip_len - embd_len;
                        if pad > 0 {
                            if let Err(e) = file.seek(SeekFrom::Current(pad as i64)) {
                                let msg = format!("seek over token_embd slab padding: {e}");
                                let _ = ready_tx.send(Err(msg.clone()));
                                return Err(msg);
                            }
                        }
                        if ready_tx.send(Ok((usize::MAX, skip_len))).is_err() {
                            return Ok(());
                        }
                        pos += skip_len;
                        continue;
                    }
                    let Ok(buf_idx) = free_rx.recv() else {
                        return Ok(());
                    };
                    let mut want = (total_bytes - pos).min(chunk_bytes);
                    // Never let a ring read straddle the skip region so `pos`
                    // lands exactly on `skip_start`.
                    if extract && pos < skip_start {
                        want = want.min(skip_start - pos);
                    }
                    let dst = unsafe { raw_slices[buf_idx].as_mut_slice(want) };
                    let read_n = match read_exact_or_eof(&mut file, dst) {
                        Ok(n) => n,
                        Err(e) => {
                            let msg = format!("read .fwbc3 slab: {e}");
                            let _ = ready_tx.send(Err(msg.clone()));
                            return Err(msg);
                        }
                    };
                    if read_n == 0 {
                        let msg = "unexpected EOF in .fwbc3 slab".to_string();
                        let _ = ready_tx.send(Err(msg.clone()));
                        return Err(msg);
                    }
                    if ready_tx.send(Ok((buf_idx, read_n))).is_err() {
                        return Ok(());
                    }
                    pos += read_n;
                }
                Ok(())
            });

            let mut uploaded = 0usize; // device bytes written (slab minus skip region)
            let mut file_done = 0usize; // slab-file bytes consumed (incl. skip region)
            let mut in_flight: VecDeque<usize> = VecDeque::with_capacity(RING_BUFS);
            while file_done < total_bytes {
                let msg = match ready_rx.recv() {
                    Ok(m) => m,
                    Err(_) => {
                        upload_res = Err("reader channel closed unexpectedly".into());
                        break;
                    }
                };
                let (buf_idx, bytes_read) = match msg {
                    Ok(v) => v,
                    Err(e) => {
                        upload_res = Err(e);
                        break;
                    }
                };
                file_done += bytes_read;
                if buf_idx == usize::MAX {
                    continue; // skipped region marker
                }
                if let Err(e) = slab_dev
                    .view(uploaded, bytes_read)
                    .upload_async(&pins[buf_idx], bytes_read, &stream)
                {
                    upload_res = Err(e);
                    break;
                }
                if let Err(e) = stream.record(&events[buf_idx]) {
                    upload_res = Err(e);
                    break;
                }
                uploaded += bytes_read;
                in_flight.push_back(buf_idx);

                // Keep up to 2 buffers in flight on the GPU/DMA queue while the 3rd is read on CPU.
                if in_flight.len() >= 2 && file_done < total_bytes {
                    if let Some(done_idx) = in_flight.pop_front() {
                        if let Err(e) = events[done_idx].sync() {
                            upload_res = Err(e);
                            break;
                        }
                        if free_tx.send(done_idx).is_err() {
                            break;
                        }
                    }
                }
            }

            // Close channels before joining so the reader thread cannot block on error paths.
            drop(free_tx);
            drop(ready_rx);

            if upload_res.is_ok() {
                upload_res = stream.sync();
            }

            match reader_handle.join() {
                Ok(r) => r,
                Err(_) => Err("fwbc3 reader thread panicked".into()),
            }
        });

        upload_res?;
        reader_res?;
    }

    // Rewrite the TOC-derived view map for the compacted device slab: drop the
    // extracted embedding entry and shift every later entry down by skip_len.
    let mut entries = HashMap::with_capacity(header.toc.len());
    for e in &header.toc {
        if extract && e.name == "token_embd.weight" {
            continue;
        }
        let mut off = e.offset;
        if extract && (off as usize) >= skip_start + skip_len {
            off -= skip_len as u64;
        }
        entries.insert(e.name.clone(), (off, e.len as usize));
    }
    if extract {
        header.total_slab_bytes = slab_bytes as u64;
    }

    Ok(LoadedSlab {
        slab: slab_dev,
        header,
        embd_raw,
        embd_host: embd_pdb,
        entries,
    })
}

/// Upload in-memory blobs into a single contiguous GPU slab using a 2-buffer pinned DMA ring.
/// Used on `.fwbc3` cache miss so both hit and miss paths yield the same single-slab layout.
pub fn upload_blobs_to_slab<'a>(
    ctx: &'a CudaContext,
    header: SlabHeader,
    embd_raw: Vec<u8>,
    blobs: &[(String, Vec<u8>)],
) -> Result<LoadedSlab<'a>, String> {
    if blobs.len() != header.toc.len() {
        return Err(format!(
            "blobs len {} != header.toc len {}",
            blobs.len(),
            header.toc.len()
        ));
    }
    let total_bytes = usize::try_from(header.total_slab_bytes)
        .map_err(|_| "slab size exceeds usize".to_string())?;
    let slab_dev = ctx.alloc_bytes(total_bytes)?;

    if total_bytes > 0 {
        let stream = ctx.create_stream()?;
        let cap = total_bytes.clamp(4096, 32 * 1024 * 1024);
        let mut pins = [ctx.alloc_pinned(cap)?, ctx.alloc_pinned(cap)?];
        let evs = [ctx.create_event()?, ctx.create_event()?];
        let mut used = [false; 2];
        let mut buf_idx = 0usize;
        let mut pin_fill = 0usize;
        let mut slab_off = 0usize;

        let flush_pin = |pins: &mut [PinnedBuf<'a>; 2],
                         evs: &[CudaEvent<'a>; 2],
                         used: &mut [bool; 2],
                         buf_idx: &mut usize,
                         pin_fill: &mut usize,
                         slab_off: &mut usize|
         -> Result<(), String> {
            if *pin_fill == 0 {
                return Ok(());
            }
            let b = *buf_idx;
            let n = *pin_fill;
            slab_dev
                .view(*slab_off, n)
                .upload_async(&pins[b], n, &stream)?;
            stream.record(&evs[b])?;
            used[b] = true;
            *slab_off += n;
            *pin_fill = 0;
            *buf_idx = b ^ 1;
            if used[*buf_idx] {
                evs[*buf_idx].sync()?;
            }
            Ok(())
        };

        let mut staged = 0usize;
        for (entry, (name, bytes)) in header.toc.iter().zip(blobs.iter()) {
            if entry.name != *name || entry.len != bytes.len() as u64 {
                return Err(format!(
                    "toc mismatch at {}: expected ({}, {})",
                    name, entry.name, entry.len
                ));
            }
            let entry_off = entry.offset as usize;
            if entry_off < staged {
                return Err(format!("overlapping slab entry {name}"));
            }
            let mut pad = entry_off - staged;
            while pad > 0 {
                if pin_fill == cap {
                    flush_pin(
                        &mut pins,
                        &evs,
                        &mut used,
                        &mut buf_idx,
                        &mut pin_fill,
                        &mut slab_off,
                    )?;
                }
                let take = pad.min(cap - pin_fill);
                pins[buf_idx].as_mut_slice()[pin_fill..pin_fill + take].fill(0);
                pin_fill += take;
                pad -= take;
            }
            staged = entry_off;

            let mut src_pos = 0usize;
            while src_pos < bytes.len() {
                if pin_fill == cap {
                    flush_pin(
                        &mut pins,
                        &evs,
                        &mut used,
                        &mut buf_idx,
                        &mut pin_fill,
                        &mut slab_off,
                    )?;
                }
                let take = (bytes.len() - src_pos).min(cap - pin_fill);
                pins[buf_idx].as_mut_slice()[pin_fill..pin_fill + take]
                    .copy_from_slice(&bytes[src_pos..src_pos + take]);
                pin_fill += take;
                src_pos += take;
            }
            staged += bytes.len();
        }

        let mut tail_pad = total_bytes - staged;
        while tail_pad > 0 {
            if pin_fill == cap {
                flush_pin(
                    &mut pins,
                    &evs,
                    &mut used,
                    &mut buf_idx,
                    &mut pin_fill,
                    &mut slab_off,
                )?;
            }
            let take = tail_pad.min(cap - pin_fill);
            pins[buf_idx].as_mut_slice()[pin_fill..pin_fill + take].fill(0);
            pin_fill += take;
            tail_pad -= take;
        }
        flush_pin(
            &mut pins,
            &evs,
            &mut used,
            &mut buf_idx,
            &mut pin_fill,
            &mut slab_off,
        )?;
        stream.sync()?;
    }

    let entries = header
        .toc
        .iter()
        .map(|e| (e.name.clone(), (e.offset, e.len as usize)))
        .collect();

    Ok(LoadedSlab {
        slab: slab_dev,
        header,
        embd_raw,
        embd_host: None,
        entries,
    })
}

fn write_u8(dst: &mut Vec<u8>, v: u8) {
    dst.push(v);
}

fn write_bool(dst: &mut Vec<u8>, v: bool) {
    write_u8(dst, if v { 1 } else { 0 });
}

fn write_u32(dst: &mut Vec<u8>, v: u32) {
    dst.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(dst: &mut Vec<u8>, v: u64) {
    dst.extend_from_slice(&v.to_le_bytes());
}

fn write_f32(dst: &mut Vec<u8>, v: f32) {
    dst.extend_from_slice(&v.to_le_bytes());
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.remaining() < n {
            return None;
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Some(s)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.read_bytes(1)?[0])
    }

    fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn read_u32(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Option<u64> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Option<f32> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().ok()?;
        Some(f32::from_le_bytes(b))
    }

    fn read_string(&mut self) -> Option<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_header(toc: Vec<SlabEntry>, total_slab_bytes: u64, embd_raw_len: u64) -> SlabHeader {
        let sig = FwbSignature {
            file_len: 123_456_789,
            mtime_sec: 1_700_000_123,
            mtime_nsec: 456_789_000,
        };
        let config = TransformerConfig {
            name: "fwb-model",
            n_layers: 2,
            hidden_dim: 2048,
            intermediate_dim: 6144,
            n_q_heads: 16,
            n_kv_heads: 4,
            head_dim: 128,
            max_seq: 4096,
            n_experts: 64,
            top_k: 6,
            rope_theta: 1_000_000.0,
            rms_eps: 1e-6,
            moe_inter: 1024,
            n_exp_groups: 8,
            topk_group: 2,
            routed_scale: 2.5,
            bailing_gate: true,
            kda_lower_bound: -5.0,
            mla_q_lora: 512,
            mla_kv_lora: 512,
            mla_qk_nope: 128,
            mla_rope_dim: 64,
            mla_v_dim: 128,
        };
        let layer_specs = vec![
            LayerSpec {
                is_kda: true,
                is_mla: false,
                is_moe: true,
                shexp_inter: 1024,
                kda_has_dt_bias: true,
                mla_has_gate: false,
                has_q_norm: false,
                has_k_norm: false,
                has_exp_bias: true,
                has_shexp: true,
            },
            LayerSpec {
                is_kda: false,
                is_mla: true,
                is_moe: false,
                shexp_inter: 0,
                kda_has_dt_bias: false,
                mla_has_gate: true,
                has_q_norm: true,
                has_k_norm: true,
                has_exp_bias: false,
                has_shexp: false,
            },
        ];
        SlabHeader {
            fwb_sig: sig,
            config,
            vocab: 151936,
            eos_id: 151645,
            embd_dtype_u32: GgmlType::Q4K.as_u32(),
            embd_cols: 2048,
            embd_row_bytes: 1152,
            gemv_packed: true,
            shexp_inter: 1024,
            layer_specs,
            total_slab_bytes,
            embd_raw_len,
            toc,
        }
    }

    #[test]
    fn header_roundtrip_preserves_all_fields() {
        let blobs = vec![
            ("blk.0.kda_qkvfg".to_string(), vec![0xAA; 17]),
            ("blk.1.mla_qa".to_string(), vec![0xBB; 300]),
            ("output_norm".to_string(), vec![0xCC; 8192]),
        ];
        let (toc, total) = build_slab_toc(&blobs);
        assert_eq!(toc[0].offset, 0);
        assert_eq!(toc[1].offset, 256);
        assert_eq!(toc[2].offset, 768);
        assert_eq!(total, align_up(768 + 8192, SLAB_ALIGN));

        let orig = sample_header(toc.clone(), total, 4096);
        let encoded = orig.encode().expect("encode header");
        let decoded = SlabHeader::decode(orig.fwb_sig, &encoded).expect("decode header");

        assert_eq!(decoded.fwb_sig, orig.fwb_sig);
        assert_eq!(decoded.config.n_layers, orig.config.n_layers);
        assert_eq!(decoded.config.hidden_dim, orig.config.hidden_dim);
        assert_eq!(decoded.config.intermediate_dim, orig.config.intermediate_dim);
        assert_eq!(decoded.config.n_q_heads, orig.config.n_q_heads);
        assert_eq!(decoded.config.n_kv_heads, orig.config.n_kv_heads);
        assert_eq!(decoded.config.head_dim, orig.config.head_dim);
        assert_eq!(decoded.config.max_seq, orig.config.max_seq);
        assert_eq!(decoded.config.n_experts, orig.config.n_experts);
        assert_eq!(decoded.config.top_k, orig.config.top_k);
        assert_eq!(decoded.config.rope_theta.to_bits(), orig.config.rope_theta.to_bits());
        assert_eq!(decoded.config.rms_eps.to_bits(), orig.config.rms_eps.to_bits());
        assert_eq!(decoded.config.moe_inter, orig.config.moe_inter);
        assert_eq!(decoded.config.n_exp_groups, orig.config.n_exp_groups);
        assert_eq!(decoded.config.topk_group, orig.config.topk_group);
        assert_eq!(decoded.config.routed_scale.to_bits(), orig.config.routed_scale.to_bits());
        assert_eq!(decoded.config.bailing_gate, orig.config.bailing_gate);
        assert_eq!(
            decoded.config.kda_lower_bound.to_bits(),
            orig.config.kda_lower_bound.to_bits()
        );
        assert_eq!(decoded.config.mla_q_lora, orig.config.mla_q_lora);
        assert_eq!(decoded.config.mla_kv_lora, orig.config.mla_kv_lora);
        assert_eq!(decoded.config.mla_qk_nope, orig.config.mla_qk_nope);
        assert_eq!(decoded.config.mla_rope_dim, orig.config.mla_rope_dim);
        assert_eq!(decoded.config.mla_v_dim, orig.config.mla_v_dim);

        assert_eq!(decoded.vocab, orig.vocab);
        assert_eq!(decoded.eos_id, orig.eos_id);
        assert_eq!(decoded.embd_dtype(), GgmlType::Q4K);
        assert_eq!(decoded.embd_cols, orig.embd_cols);
        assert_eq!(decoded.embd_row_bytes, orig.embd_row_bytes);
        assert_eq!(decoded.gemv_packed, orig.gemv_packed);
        assert_eq!(decoded.shexp_inter, orig.shexp_inter);
        assert_eq!(decoded.total_slab_bytes, orig.total_slab_bytes);
        assert_eq!(decoded.embd_raw_len, orig.embd_raw_len);
        assert_eq!(decoded.layer_specs, orig.layer_specs);
        assert_eq!(decoded.toc, toc);
    }

    #[test]
    fn write_and_read_fwbc3_file_layout_and_sig_validation() {
        let dir = std::env::temp_dir().join(format!(
            "fireweb_fwbc3_test_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.fwbc3");

        let blobs = vec![
            ("tensor_a".to_string(), vec![0x11u8; 33]),
            ("tensor_b".to_string(), vec![0x22u8; 512]),
            ("tensor_c".to_string(), vec![0x33u8; 7]),
        ];
        let embd_raw = vec![0x44u8; 128];
        let (toc, total) = build_slab_toc(&blobs);
        let hdr = sample_header(toc, total, embd_raw.len() as u64);

        write_fwbc3(&path, &hdr, &embd_raw, &blobs).expect("write_fwbc3");

        // Wrong signature must cleanly miss.
        let bad_sig = FwbSignature {
            file_len: hdr.fwb_sig.file_len + 1,
            ..hdr.fwb_sig
        };
        assert!(read_fwbc3_header(&path, &bad_sig).is_none());

        // Matching signature reads header, embd_raw, and positions File at exact slab start.
        let (mut file, dec_hdr, dec_embd) =
            read_fwbc3_header(&path, &hdr.fwb_sig).expect("read_fwbc3_header");
        assert_eq!(dec_embd, embd_raw);
        assert_eq!(dec_hdr.total_slab_bytes, total);

        let mut slab = vec![0u8; total as usize];
        file.read_exact(&mut slab).expect("read slab payload");
        for (entry, (_, data)) in dec_hdr.toc.iter().zip(blobs.iter()) {
            let off = entry.offset as usize;
            let len = entry.len as usize;
            assert_eq!(&slab[off..off + len], data.as_slice());
        }
        // Padding bytes between tensor_a (33B) and tensor_b (at 256) must be zero.
        assert!(slab[33..256].iter().all(|&b| b == 0));

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn decode_rejects_unaligned_or_out_of_bounds_toc() {
        let bad_toc = vec![SlabEntry {
            name: "bad".into(),
            offset: 128, // not 256-aligned
            len: 16,
        }];
        let hdr = sample_header(bad_toc, 256, 0);
        let enc = hdr.encode().unwrap();
        assert!(SlabHeader::decode(hdr.fwb_sig, &enc).is_none());

        let oob_toc = vec![SlabEntry {
            name: "oob".into(),
            offset: 256,
            len: 64,
        }];
        let hdr2 = sample_header(oob_toc, 256, 0);
        let enc2 = hdr2.encode().unwrap();
        assert!(SlabHeader::decode(hdr2.fwb_sig, &enc2).is_none());
    }
}
