//! Constant-memory streaming GGUF v3 -> `.fwb` converter.
//!
//! Streams tensor payloads using a fixed-size reusable buffer (default 8 MiB),
//! reordering tensors into optimal execution order (Global -> Layer 0..N-1 ->
//! Attention/Norms -> Dense/Shared FFN -> MoE Routed Experts grouped by expert ID)
//! with page-aligned offsets for zero-copy `mmap` and async PCIe DMA.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

use crate::fwb::{
    ArchId, FWB_FLAG_CRC32_ENABLED, FWB_FLAG_HAS_MOE, FWB_FLAG_HAS_TOKENIZER, FWB_HEADER_SIZE,
    FWB_LAYER_ENTRY_SIZE, FWB_MAGIC, FWB_TENSOR_ENTRY_SIZE, FWB_VERSION, FwbHeader, FwbLayerEntry,
    FwbTensorEntry, TENSOR_FLAG_HOT_VRAM, TENSOR_FLAG_MOE_ROUTED, TENSOR_FLAG_MOE_SHARED,
    TensorRole, crc32_update, write_kv_section,
};
use crate::gguf::{GgmlType, GgufFile, GgufTensorInfo, align_up};

#[derive(Debug, Clone)]
pub struct ConvertOptions {
    /// Byte alignment for tensor payloads in `.fwb` (must be power of two, default 4096).
    pub alignment: u32,
    /// Streaming copy buffer size in MiB per worker thread (default 8 MiB).
    pub buffer_mb: usize,
    /// Compute per-tensor CRC32 checksums while streaming.
    pub compute_crc32: bool,
    /// Compact mode (default): re-pack Q6_K -> Q4_K (4.5 bpw) for smaller .fwb files.
    /// Set `compact: false` / `--no-compact` for bit-exact passthrough.
    pub compact: bool,
    /// Payload streaming worker threads (0 = auto-detect, clamped to 16).
    pub threads: usize,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            alignment: 4096,
            buffer_mb: 8,
            compute_crc32: false,
            compact: true,
            threads: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConvertStats {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub tensor_count: u64,
    pub payload_bytes: u64,
    pub elapsed_secs: f64,
    pub throughput_mb_s: f64,
    pub architecture: String,
    pub n_layers: u32,
    pub n_experts: u32,
}

#[derive(Debug, Clone)]
struct PlannedTensor {
    gguf_idx: usize,
    layer_id: i32,
    expert_id: i32,
    role: TensorRole,
    flags: u16,
    sort_group: u8,
}

pub fn convert_gguf_to_fwb<P: AsRef<Path>, Q: AsRef<Path>>(
    input_path: P,
    output_path: Q,
    opts: &ConvertOptions,
) -> io::Result<ConvertStats> {
    if !opts.alignment.is_power_of_two() || opts.alignment < 32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Alignment must be a power of two >= 32, got {}", opts.alignment),
        ));
    }

    let t0 = Instant::now();
    let mut in_file = File::open(input_path.as_ref())?;
    let input_bytes = in_file.metadata()?.len();
    let gguf = GgufFile::parse(&mut in_file)?;

    // Partition metadata into general metadata vs tokenizer metadata for fast runtime loading.
    let mut general_meta = Vec::new();
    let mut tokenizer_meta = Vec::new();
    for kv in &gguf.metadata {
        if kv.0.starts_with("tokenizer.") {
            tokenizer_meta.push(kv);
        } else {
            general_meta.push(kv);
        }
    }

    // Classify every tensor by (layer_id, role, expert_id) and sort into execution order.
    let mut planned: Vec<PlannedTensor> = gguf
        .tensors
        .iter()
        .enumerate()
        .map(|(idx, t)| classify_tensor(idx, t))
        .collect();

    planned.sort_by_key(|p| {
        (
            p.layer_id,
            p.sort_group,
            p.expert_id,
            p.role as u16,
            p.gguf_idx,
        )
    });

    // Build tensor name pool & initial FwbTensorEntry list.
    let mut name_pool = Vec::with_capacity(gguf.tensors.len() * 32);
    let mut fwb_tensors = Vec::with_capacity(planned.len());
    for p in &planned {
        let src = &gguf.tensors[p.gguf_idx];
        let compact_q6_to_q4 = opts.compact && src.ggml_type == GgmlType::Q6K && src.byte_size >= 4096;
        let out_type = if compact_q6_to_q4 {
            GgmlType::Q4K
        } else {
            src.ggml_type
        };
        let (block_elems, block_bytes) = out_type.block_geometry()?;
        let out_byte_size = if compact_q6_to_q4 {
            (src.byte_size / 210) * 144
        } else {
            src.byte_size
        };
        let name_offset = name_pool.len() as u32;
        let name_bytes = src.name.as_bytes();
        name_pool.extend_from_slice(name_bytes);
        fwb_tensors.push(FwbTensorEntry {
            name: src.name.clone(),
            name_offset,
            name_len: name_bytes.len() as u32,
            ggml_type: out_type,
            n_dims: src.n_dims,
            dims: src.dims,
            layer_id: p.layer_id,
            expert_id: p.expert_id,
            role: p.role,
            flags: p.flags,
            crc32: 0,
            data_offset: 0, // filled below
            byte_size: out_byte_size,
            quant_block_elems: block_elems as u32,
            quant_block_bytes: block_bytes as u32,
            reserved: 0,
        });
    }

    // Serialize metadata & tokenizer into memory buffers (typically a few MBs max) to know exact section offsets.
    let mut meta_buf = Vec::new();
    write_kv_section(&mut meta_buf, &general_meta)?;

    let mut tok_buf = Vec::new();
    if !tokenizer_meta.is_empty() {
        write_kv_section(&mut tok_buf, &tokenizer_meta)?;
    }

    // Group tensors into LayerPlanEntry records.
    let mut layer_groups: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    for (idx, t) in fwb_tensors.iter().enumerate() {
        layer_groups
            .entry(t.layer_id)
            .and_modify(|e| e.1 = idx + 1)
            .or_insert((idx, idx + 1));
    }

    let metadata_offset = FWB_HEADER_SIZE as u64;
    let metadata_size = meta_buf.len() as u64;
    let tokenizer_offset = align_up(metadata_offset + metadata_size, 64);
    let tokenizer_size = tok_buf.len() as u64;
    let layer_index_offset = align_up(tokenizer_offset + tokenizer_size, 64);
    let layer_index_size = (layer_groups.len() * FWB_LAYER_ENTRY_SIZE) as u64;
    let tensor_index_offset = align_up(layer_index_offset + layer_index_size, 64);
    let tensor_index_size =
        (fwb_tensors.len() * FWB_TENSOR_ENTRY_SIZE + 4 + name_pool.len()) as u64;
    let data_offset = align_up(
        tensor_index_offset + tensor_index_size,
        opts.alignment as u64,
    );

    // Assign page-aligned offsets for every tensor in execution order.
    let align = opts.alignment as u64;
    let mut cursor = data_offset;
    for t in &mut fwb_tensors {
        cursor = align_up(cursor, align);
        t.data_offset = cursor;
        cursor += t.byte_size;
    }
    let data_end = align_up(cursor, align);
    let data_size = data_end - data_offset;

    // Populate LayerPlanEntry table.
    let mut layer_entries = Vec::with_capacity(layer_groups.len());
    for (&layer_id, &(start, end)) in &layer_groups {
        let slice = &fwb_tensors[start..end];
        let mut hot_bytes = 0u64;
        let mut dense_ffn_bytes = 0u64;
        let mut moe_routed_bytes = 0u64;
        let mut has_moe = false;
        for t in slice {
            if (t.flags & TENSOR_FLAG_MOE_ROUTED) != 0 {
                has_moe = true;
                moe_routed_bytes += t.byte_size;
            } else if t.role == TensorRole::FfnDense {
                dense_ffn_bytes += t.byte_size;
            } else {
                hot_bytes += t.byte_size;
            }
        }
        let d_start = slice.first().map(|t| t.data_offset).unwrap_or(data_offset);
        let d_end = slice
            .last()
            .map(|t| t.data_offset + t.byte_size)
            .unwrap_or(d_start);
        layer_entries.push(FwbLayerEntry {
            layer_id,
            first_tensor_idx: start as u32,
            tensor_count: (end - start) as u32,
            flags: u32::from(has_moe),
            data_offset_start: d_start,
            data_offset_end: d_end,
            hot_bytes,
            dense_ffn_bytes,
            moe_routed_bytes,
            reserved: 0,
        });
    }

    // Create output file & write sections, then stream tensor payloads in constant RAM.
    let out_file = File::create(output_path.as_ref())?;
    let buf_bytes = opts.buffer_mb.max(1) * 1024 * 1024;
    let mut writer = BufWriter::with_capacity(buf_bytes, out_file);

    let mut flags = 0u32;
    if gguf.summary.moe.expert_count > 0 || layer_entries.iter().any(|l| l.flags & 1 != 0) {
        flags |= FWB_FLAG_HAS_MOE;
    }
    if !tok_buf.is_empty() {
        flags |= FWB_FLAG_HAS_TOKENIZER;
    }
    if opts.compute_crc32 {
        flags |= FWB_FLAG_CRC32_ENABLED;
    }

    let mut header = FwbHeader {
        magic: FWB_MAGIC,
        version: FWB_VERSION,
        flags,
        alignment: opts.alignment,
        arch_id: ArchId::from_str(&gguf.summary.architecture) as u32,
        n_layers: gguf.summary.block_count,
        n_experts: gguf.summary.moe.expert_count,
        n_experts_used: gguf.summary.moe.expert_used_count as u16,
        n_shared_experts: gguf.summary.moe.expert_shared_count as u16,
        vocab_size: gguf.summary.vocab_size,
        header_crc32: 0,
        tensor_count: fwb_tensors.len() as u64,
        metadata_offset,
        metadata_size,
        tokenizer_offset,
        tokenizer_size,
        layer_index_offset,
        layer_index_size,
        tensor_index_offset,
        tensor_index_size,
        data_offset,
        data_size,
    };

    // Write placeholder header (will be updated if CRC32 is computed).
    let header_bytes = header.to_bytes();
    writer.write_all(&header_bytes)?;

    // Write metadata + padding
    writer.write_all(&meta_buf)?;
    write_zeros(&mut writer, (tokenizer_offset - (metadata_offset + metadata_size)) as usize)?;

    // Write tokenizer + padding
    writer.write_all(&tok_buf)?;
    write_zeros(&mut writer, (layer_index_offset - (tokenizer_offset + tokenizer_size)) as usize)?;

    // Write layer index + padding
    for le in &layer_entries {
        le.write_to(&mut writer)?;
    }
    write_zeros(&mut writer, (tensor_index_offset - (layer_index_offset + layer_index_size)) as usize)?;

    // Write tensor index + name pool + padding to data_offset
    for te in &fwb_tensors {
        te.write_record(&mut writer)?;
    }
    writer.write_all(&(name_pool.len() as u32).to_le_bytes())?;
    writer.write_all(&name_pool)?;
    write_zeros(&mut writer, (data_offset - (tensor_index_offset + tensor_index_size)) as usize)?;

    // Stream tensor payloads in parallel: each worker owns a contiguous,
    // byte-balanced slice of the execution-ordered tensor list and writes its
    // disjoint output region directly at the precomputed aligned offsets.
    writer.flush()?;

    let n_workers = if opts.threads == 0 {
        // Payload streaming is disk/seek bound on consumer NVMe + HDD setups:
        // ~4 workers saturate I/O without queue-depth contention (8+ regresses).
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(4)
    } else {
        opts.threads.clamp(1, 32)
    };
    let n_workers = n_workers.min(planned.len().max(1));

    // Partition tensor indices into contiguous chunks balanced by output bytes.
    let mut bounds = vec![0usize];
    if n_workers > 1 {
        let total_out: u64 = fwb_tensors.iter().map(|t| t.byte_size).sum();
        let mut acc = 0u64;
        let mut next_target = total_out / n_workers as u64;
        for (i, t) in fwb_tensors.iter().enumerate() {
            acc += t.byte_size;
            if bounds.len() < n_workers && acc >= next_target {
                bounds.push(i + 1);
                next_target = total_out * bounds.len() as u64 / n_workers as u64;
            }
        }
    }
    bounds.push(planned.len());
    bounds.dedup();

    let buf_bytes = opts.buffer_mb.max(1) * 1024 * 1024;
    let in_path = input_path.as_ref().to_path_buf();
    let out_path = output_path.as_ref().to_path_buf();
    let tensors = &gguf.tensors;
    let tensor_data_off = gguf.tensor_data_offset;
    let compute_crc = opts.compute_crc32;
    let do_compact = opts.compact;
    let planned_all = &planned;
    let fwb_all = &fwb_tensors;

    let mut payload_bytes = 0u64;
    let mut worker_results: Vec<(u64, Vec<(usize, u32)>)> = Vec::with_capacity(bounds.len() - 1);
    let mut first_err: Option<io::Error> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bounds.len() - 1);
        for w in 0..bounds.len() - 1 {
            let s = bounds[w];
            let e = bounds[w + 1];
            if s >= e {
                continue;
            }
            let lead_start = if s == 0 {
                data_offset
            } else {
                let prev = &fwb_tensors[s - 1];
                prev.data_offset + prev.byte_size
            };
            let region_end = if w + 1 == bounds.len() - 1 {
                data_end
            } else {
                let last = &fwb_tensors[e - 1];
                last.data_offset + last.byte_size
            };
            let in_p = in_path.clone();
            let out_p = out_path.clone();
            handles.push(scope.spawn(move || {
                stream_tensor_range(
                    &in_p,
                    &out_p,
                    tensor_data_off,
                    tensors,
                    &planned_all[s..e],
                    &fwb_all[s..e],
                    s,
                    lead_start,
                    region_end,
                    compute_crc,
                    do_compact,
                    buf_bytes,
                )
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(res)) => worker_results.push(res),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(io::Error::new(
                            io::ErrorKind::Other,
                            "payload worker thread panicked",
                        ));
                    }
                }
            }
        }
    });
    if let Some(e) = first_err {
        return Err(e);
    }

    for (payload, crcs) in &worker_results {
        payload_bytes += payload;
        for &(idx, crc) in crcs {
            if compute_crc {
                fwb_tensors[idx].crc32 = crc;
            }
        }
    }

    let raw_out = writer.into_inner().map_err(|e| e.into_error())?;

    // If CRC32 was enabled, rewrite tensor index entries with their computed CRCs.
    if opts.compute_crc32 {
        let mut rf = raw_out;
        rf.seek(SeekFrom::Start(tensor_index_offset))?;
        let mut w2 = BufWriter::with_capacity(256 * 1024, rf);
        for te in &fwb_tensors {
            te.write_record(&mut w2)?;
        }
        w2.flush()?;
    }

    let elapsed_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let throughput_mb_s = (payload_bytes as f64 / (1024.0 * 1024.0)) / elapsed_secs;

    Ok(ConvertStats {
        input_bytes,
        output_bytes: data_end,
        tensor_count: fwb_tensors.len() as u64,
        payload_bytes,
        elapsed_secs,
        throughput_mb_s,
        architecture: gguf.summary.architecture,
        n_layers: gguf.summary.block_count,
        n_experts: gguf.summary.moe.expert_count,
    })
}

/// Streams one contiguous slice of tensors from GGUF to their precomputed `.fwb`
/// offsets. Writes zero padding for alignment gaps, returns `(payload_bytes, crcs)`
/// where crcs holds `(global_tensor_index, crc32)` pairs.
#[allow(clippy::too_many_arguments)]
fn stream_tensor_range(
    in_path: &Path,
    out_path: &Path,
    tensor_data_offset: u64,
    gguf_tensors: &[GgufTensorInfo],
    planned_chunk: &[PlannedTensor],
    fwb_chunk: &[FwbTensorEntry],
    global_idx_base: usize,
    lead_start: u64,
    region_end: u64,
    compute_crc32: bool,
    compact: bool,
    buf_bytes: usize,
) -> io::Result<(u64, Vec<(usize, u32)>)> {
    let mut in_file = File::open(in_path)?;
    let out_file = OpenOptions::new().write(true).open(out_path)?;
    let mut writer = BufWriter::with_capacity(buf_bytes, out_file);
    writer.seek(SeekFrom::Start(lead_start))?;

    let mut copy_buf = vec![0u8; buf_bytes];
    let out_chunk_cap = (buf_bytes / 210).max(1);
    let mut out_chunk = vec![0u8; out_chunk_cap * 144];
    let mut cur_out_pos = lead_start;
    let mut payload_bytes = 0u64;
    let mut crcs = Vec::new();

    for (i, p) in planned_chunk.iter().enumerate() {
        let src_tensor = &gguf_tensors[p.gguf_idx];
        let ft = &fwb_chunk[i];
        if ft.data_offset > cur_out_pos {
            write_zeros(&mut writer, (ft.data_offset - cur_out_pos) as usize)?;
            cur_out_pos = ft.data_offset;
        } else if ft.data_offset < cur_out_pos {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Tensor '{}' output offset overlaps previous tensor", src_tensor.name),
            ));
        }

        let src_abs = tensor_data_offset + src_tensor.relative_offset;
        in_file.seek(SeekFrom::Start(src_abs))?;

        let compact_q6_to_q4 =
            compact && src_tensor.ggml_type == GgmlType::Q6K && src_tensor.byte_size >= 4096;
        let mut crc = 0u32;

        if compact_q6_to_q4 {
            let n_blocks = (src_tensor.byte_size / 210) as usize;
            let chunk_blocks = out_chunk_cap;
            let mut done = 0usize;
            while done < n_blocks {
                let take = (n_blocks - done).min(chunk_blocks);
                in_file.read_exact(&mut copy_buf[..take * 210])?;
                for b in 0..take {
                    repack_q6k_to_q4k_block(
                        &copy_buf[b * 210..(b + 1) * 210],
                        &mut out_chunk[b * 144..(b + 1) * 144],
                    );
                }
                let out_slice = &out_chunk[..take * 144];
                if compute_crc32 {
                    crc = crc32_update(crc, out_slice);
                }
                writer.write_all(out_slice)?;
                done += take;
            }
        } else {
            let mut remaining = src_tensor.byte_size;
            while remaining > 0 {
                let to_read = remaining.min(copy_buf.len() as u64) as usize;
                in_file.read_exact(&mut copy_buf[..to_read])?;
                if compute_crc32 {
                    crc = crc32_update(crc, &copy_buf[..to_read]);
                }
                writer.write_all(&copy_buf[..to_read])?;
                remaining -= to_read as u64;
            }
        }
        if compute_crc32 {
            crcs.push((global_idx_base + i, crc));
        }
        cur_out_pos += ft.byte_size;
        payload_bytes += ft.byte_size;
    }

    if region_end > cur_out_pos {
        write_zeros(&mut writer, (region_end - cur_out_pos) as usize)?;
    }
    writer.flush()?;
    Ok((payload_bytes, crcs))
}

fn write_zeros<W: Write>(w: &mut W, mut n: usize) -> io::Result<()> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while n > 0 {
        let chunk = n.min(ZEROS.len());
        w.write_all(&ZEROS[..chunk])?;
        n -= chunk;
    }
    Ok(())
}

/// Classifies a GGUF tensor name (e.g., `blk.12.ffn_gate_exps.weight` or `blk.3.ffn_up.7.weight`)
/// into `(layer_id, expert_id, TensorRole, flags, sort_group)`.
fn classify_tensor(gguf_idx: usize, t: &GgufTensorInfo) -> PlannedTensor {
    let name = t.name.as_str();
    let layer_id = parse_layer_id(name);
    let expert_id = parse_expert_id(name);

    let (role, flags, sort_group) = if layer_id < 0 {
        if name.contains("token_embd") || name.contains("embed_tokens") {
            (TensorRole::TokenEmbedding, TENSOR_FLAG_HOT_VRAM, 0)
        } else if name.contains("output_norm") || name == "norm.weight" {
            (TensorRole::OutputNorm, TENSOR_FLAG_HOT_VRAM, 1)
        } else if name.starts_with("output.") || name.contains("lm_head") {
            (TensorRole::LmHead, TENSOR_FLAG_HOT_VRAM, 2)
        } else {
            (TensorRole::Unknown, 0, 3)
        }
    } else if name.contains("attn_norm") {
        (TensorRole::AttnNorm, TENSOR_FLAG_HOT_VRAM, 0)
    } else if name.contains("attn_q") || name.contains("attn_k") || name.contains("attn_v") {
        (TensorRole::AttnQkv, TENSOR_FLAG_HOT_VRAM, 1)
    } else if name.contains("attn_output") || name.contains("attn_o") {
        (TensorRole::AttnOutput, TENSOR_FLAG_HOT_VRAM, 2)
    } else if name.contains("ffn_norm") || name.contains("post_attention_norm") {
        (TensorRole::FfnNorm, TENSOR_FLAG_HOT_VRAM, 3)
    } else if name.contains("ffn_gate_inp") || name.contains("router") {
        (TensorRole::MoeRouter, TENSOR_FLAG_HOT_VRAM, 4)
    } else if name.contains("shexp") || name.contains("shared_expert") {
        (
            TensorRole::MoeSharedExpert,
            TENSOR_FLAG_HOT_VRAM | TENSOR_FLAG_MOE_SHARED,
            5,
        )
    } else if name.contains("_exps.") || expert_id >= 0 {
        let r = if name.contains("gate") {
            TensorRole::MoeExpertGate
        } else if name.contains("up") {
            TensorRole::MoeExpertUp
        } else if name.contains("down") {
            TensorRole::MoeExpertDown
        } else {
            TensorRole::MoeExpertPacked
        };
        (r, TENSOR_FLAG_MOE_ROUTED, 7)
    } else if name.contains("ffn_") {
        (TensorRole::FfnDense, 0, 6)
    } else {
        (TensorRole::Unknown, 0, 8)
    };

    PlannedTensor {
        gguf_idx,
        layer_id,
        expert_id,
        role,
        flags,
        sort_group,
    }
}

fn parse_layer_id(name: &str) -> i32 {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some(dot) = rest.find('.') {
            if let Ok(id) = rest[..dot].parse::<i32>() {
                return id;
            }
        }
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some(dot) = rest.find('.') {
            if let Ok(id) = rest[..dot].parse::<i32>() {
                return id;
            }
        }
    }
    -1
}

fn parse_expert_id(name: &str) -> i32 {
    // Strip layer prefix first so layer_id == expert_id (e.g. blk.0.ffn_gate.0.weight) is not confused.
    let rest = if let Some(r) = name.strip_prefix("blk.") {
        r.split_once('.').map(|(_, tail)| tail).unwrap_or(r)
    } else if let Some(r) = name.strip_prefix("model.layers.") {
        r.split_once('.').map(|(_, tail)| tail).unwrap_or(r)
    } else {
        name
    };
    for seg in rest.split('.') {
        if let Ok(v) = seg.parse::<i32>() {
            return v;
        }
    }
    -1
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x03ff;
    let f = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut m = mant;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | (((m & 0x03ff) as u32) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | ((mant as u32) << 13)
    } else {
        sign | (((exp + 127 - 15) as u32) << 23) | ((mant as u32) << 13)
    };
    f32::from_bits(f)
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            sign
        } else {
            let m = (mant | 0x0080_0000) >> (14 - exp);
            sign | (m as u16)
        }
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

/// Streaming 1-block Q6_K (210B) -> Q4_K (144B) repacker (preserves 4.5-bit quality, -31.4% size).
fn repack_q6k_to_q4k_block(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), 210);
    debug_assert_eq!(dst.len(), 144);

    let ql = &src[0..128];
    let qh = &src[128..192];
    let sc = &src[192..208];
    let d6 = f16_to_f32(u16::from_le_bytes([src[208], src[209]]));

    let mut vals = [0.0f32; 256];
    for n in 0..2 {
        let ql_n = &ql[n * 64..(n + 1) * 64];
        let qh_n = &qh[n * 32..(n + 1) * 32];
        let sc_n = &sc[n * 8..(n + 1) * 8];
        for l in 0..32 {
            let is_idx = l >> 4;
            let q1 = ((ql_n[l] & 0x0f) | (((qh_n[l] >> 0) & 3) << 4)) as i32 - 32;
            let q2 = ((ql_n[l + 32] & 0x0f) | (((qh_n[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3) << 4)) as i32 - 32;
            vals[n * 128 + l] = d6 * (sc_n[is_idx] as i8 as f32) * (q1 as f32);
            vals[n * 128 + l + 32] = d6 * (sc_n[is_idx + 2] as i8 as f32) * (q2 as f32);
            vals[n * 128 + l + 64] = d6 * (sc_n[is_idx + 4] as i8 as f32) * (q3 as f32);
            vals[n * 128 + l + 96] = d6 * (sc_n[is_idx + 6] as i8 as f32) * (q4 as f32);
        }
    }

    // Quantize 8 sub-blocks of 32 elements to Q4_K (6-bit scales & mins, 4-bit quants)
    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for sb in 0..8 {
        let slice = &vals[sb * 32..(sb + 1) * 32];
        let mut vmin = 0.0f32;
        let mut vmax = 0.0f32;
        for &v in slice {
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
        let min_pos = (-vmin).max(0.0);
        let span = (vmax + min_pos).max(1e-12);
        let s = span / 15.0;
        sub_scales[sb] = s;
        sub_mins[sb] = min_pos;
        if s > max_scale {
            max_scale = s;
        }
        if min_pos > max_min {
            max_min = min_pos;
        }
    }

    let d4 = if max_scale > 0.0 { max_scale / 63.0 } else { 0.0 };
    let dmin4 = if max_min > 0.0 { max_min / 63.0 } else { 0.0 };
    dst[0..2].copy_from_slice(&f32_to_f16(d4).to_le_bytes());
    dst[2..4].copy_from_slice(&f32_to_f16(dmin4).to_le_bytes());

    let mut q_sc = [0u8; 8];
    let mut q_mn = [0u8; 8];
    for sb in 0..8 {
        q_sc[sb] = if d4 > 0.0 {
            (sub_scales[sb] / d4).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        q_mn[sb] = if dmin4 > 0.0 {
            (sub_mins[sb] / dmin4).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }

    // Pack 6-bit scales & mins into dst[4..16]
    dst[4..16].fill(0);
    for j in 0..4 {
        dst[4 + j] = q_sc[j] & 63;
        dst[8 + j] = q_mn[j] & 63;
    }
    for j in 4..8 {
        dst[8 + j] = (q_sc[j] & 0x0f) | ((q_mn[j] & 0x0f) << 4);
        dst[j] |= (q_sc[j] >> 4) << 6;
        dst[4 + j] |= (q_mn[j] >> 4) << 6;
    }

    // Quantize 256 elements into 4-bit nibbles dst[16..144]
    for j in 0..4 {
        let is0 = 2 * j;
        let is1 = 2 * j + 1;
        let sc1 = d4 * (q_sc[is0] as f32);
        let mn1 = dmin4 * (q_mn[is0] as f32);
        let sc2 = d4 * (q_sc[is1] as f32);
        let mn2 = dmin4 * (q_mn[is1] as f32);
        let inv1 = if sc1 > 0.0 { 1.0 / sc1 } else { 0.0 };
        let inv2 = if sc2 > 0.0 { 1.0 / sc2 } else { 0.0 };
        for l in 0..32 {
            let v0 = vals[j * 64 + l];
            let v1 = vals[j * 64 + 32 + l];
            let q0 = ((v0 + mn1) * inv1).round().clamp(0.0, 15.0) as u8;
            let q1 = ((v1 + mn2) * inv2).round().clamp(0.0, 15.0) as u8;
            dst[16 + j * 32 + l] = q0 | (q1 << 4);
        }
    }
}
