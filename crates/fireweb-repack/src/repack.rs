use std::io::{self, Read, Seek, SeekFrom, Write};

use crate::fwb::{
    FWB_MOE_MAGIC, FWB_MAGIC, FWB_PAGE_ALIGN, FWB_Q4K_SB_BLOCKS, FWB_Q4K_SB_BYTES,
    FWB_Q6K_SB_BLOCKS, FWB_Q6K_SB_BYTES, FWB_Q8_0_SB_BLOCKS, FWB_Q8_0_SB_BYTES,
    FWB_SUPERBLOCK_ALIGN, FWB_VERSION, FwbHeader, FwbMoeEntry, FwbMoeHeader, FwbQuantType,
    FwbTensorDesc, MoeProjRole, pack_q4k_superblock, pack_q6k_superblock, pack_q8_0_superblock,
};
use crate::gguf::{GgmlType, GgufFileHeader, GgufTensorInfo, GgufValue, parse_gguf_header};
use crate::metrics::Crc32Hasher;

#[derive(Debug, Clone)]
pub struct RepackStats {
    pub tensors_converted: usize,
    pub moe_entries_indexed: usize,
    pub gguf_data_bytes: u64,
    pub fwb_data_bytes: u64,
    pub fwb_total_bytes: u64,
    pub peak_buffer_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct FwbFileIndex {
    pub header: FwbHeader,
    pub tensors: Vec<FwbTensorDesc>,
    pub moe_header: Option<FwbMoeHeader>,
    pub moe_entries: Vec<FwbMoeEntry>,
}

fn align_up(val: u64, align: u64) -> u64 {
    val.div_ceil(align) * align
}

fn write_zero_pad<W: Write>(w: &mut W, count: u64) -> io::Result<()> {
    let zeros = [0u8; 4096];
    let mut rem = count as usize;
    while rem > 0 {
        let chunk = rem.min(zeros.len());
        w.write_all(&zeros[..chunk])?;
        rem -= chunk;
    }
    Ok(())
}

fn map_quant_type(t: GgmlType) -> io::Result<FwbQuantType> {
    match t {
        GgmlType::F32 => Ok(FwbQuantType::F32),
        GgmlType::F16 => Ok(FwbQuantType::F16Sb),
        GgmlType::Q8_0 => Ok(FwbQuantType::Q8_0Sb),
        GgmlType::Q4_K => Ok(FwbQuantType::Q4KSb),
        GgmlType::Q6_K => Ok(FwbQuantType::Q6KSb),
        GgmlType::Q4_0 => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Q4_0 legacy format not supported; use Q4_K/Q6_K/Q8_0/F16/F32",
        )),
    }
}

/// Detect MoE tensor naming conventions:
/// - 3D stacked: `blk.<L>.ffn_{gate,up,down}_exps.weight` -> Some((L, None, role))
/// - 2D per-expert: `blk.<L>.ffn_{gate,up,down}.<E>.weight` -> Some((L, Some(E), role))
/// - 2D shared expert: `blk.<L>.ffn_{gate,up,down}_shexp.weight` -> Some((L, Some(u32::MAX), shared_role))
fn parse_moe_tensor_name(name: &str) -> Option<(u32, Option<u32>, MoeProjRole)> {
    let rest = name.strip_prefix("blk.")?;
    let dot_pos = rest.find('.')?;
    let layer_id: u32 = rest[..dot_pos].parse().ok()?;
    let tail = &rest[dot_pos + 1..];

    match tail {
        "ffn_gate_exps.weight" => Some((layer_id, None, MoeProjRole::Gate)),
        "ffn_up_exps.weight" => Some((layer_id, None, MoeProjRole::Up)),
        "ffn_down_exps.weight" => Some((layer_id, None, MoeProjRole::Down)),
        "ffn_gate_shexp.weight" => Some((layer_id, Some(u32::MAX), MoeProjRole::SharedGate)),
        "ffn_up_shexp.weight" => Some((layer_id, Some(u32::MAX), MoeProjRole::SharedUp)),
        "ffn_down_shexp.weight" => Some((layer_id, Some(u32::MAX), MoeProjRole::SharedDown)),
        _ => {
            // Check `ffn_gate.<E>.weight`
            for (prefix, role) in [
                ("ffn_gate.", MoeProjRole::Gate),
                ("ffn_up.", MoeProjRole::Up),
                ("ffn_down.", MoeProjRole::Down),
            ] {
                if let Some(after) = tail.strip_prefix(prefix)
                    && let Some(exp_str) = after.strip_suffix(".weight")
                    && let Ok(exp_id) = exp_str.parse::<u32>()
                {
                    return Some((layer_id, Some(exp_id), role));
                }
            }
            None
        }
    }
}

fn serialize_metadata(hdr: &GgufFileHeader) -> Vec<u8> {
    let mut out = Vec::new();
    let mut kv_items: Vec<(&String, &GgufValue)> = hdr.metadata.iter().collect();
    kv_items.sort_by(|a, b| a.0.cmp(b.0));

    // Write count placeholder, then only scalar/string keys (skip huge arrays or keep compact)
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut count: u32 = 0;
    for (k, v) in kv_items {
        let (tag, payload): (u8, Vec<u8>) = match v {
            GgufValue::String(s) => {
                let mut p = (s.len() as u32).to_le_bytes().to_vec();
                p.extend_from_slice(s.as_bytes());
                (1, p)
            }
            GgufValue::U32(x) => (2, x.to_le_bytes().to_vec()),
            GgufValue::U64(x) => (3, x.to_le_bytes().to_vec()),
            GgufValue::F32(x) => (4, x.to_le_bytes().to_vec()),
            GgufValue::Bool(b) => (5, vec![*b as u8]),
            GgufValue::I32(x) => (6, x.to_le_bytes().to_vec()),
            _ => continue,
        };
        let kb = k.as_bytes();
        out.extend_from_slice(&(kb.len() as u16).to_le_bytes());
        out.extend_from_slice(kb);
        out.push(tag);
        out.extend_from_slice(&payload);
        count += 1;
    }
    out[0..4].copy_from_slice(&count.to_le_bytes());
    out
}

fn find_meta_u32(hdr: &GgufFileHeader, suffix: &str) -> u32 {
    for (k, v) in &hdr.metadata {
        if (k == suffix || k.ends_with(suffix))
            && let Some(val) = v.as_u64()
        {
            return val as u32;
        }
    }
    0
}

/// Streams a single slice of quantized blocks from `src` at `src_offset`, repacks into
/// GPU-coalesced/SIMD-aligned superblocks, writes to `dst`, and returns
/// `(n_superblocks, bytes_written, crc32)`.
fn stream_repack_slice<R: Read + Seek, W: Write>(
    src: &mut R,
    dst: &mut W,
    src_offset: u64,
    n_elements: u64,
    ggml_type: GgmlType,
) -> io::Result<(u64, u64, u32)> {
    src.seek(SeekFrom::Start(src_offset))?;
    let mut hasher = Crc32Hasher::new();
    let mut bytes_written: u64 = 0;

    match ggml_type {
        GgmlType::Q4_K => {
            let total_blocks = (n_elements as usize).div_ceil(256);
            let total_sb = total_blocks.div_ceil(FWB_Q4K_SB_BLOCKS);
            const CHUNK_SB: usize = 32; // 32 * 8 * 144 = 36 KB read buffer
            let mut in_buf = vec![0u8; CHUNK_SB * FWB_Q4K_SB_BLOCKS * 144];
            let mut sb_buf = [0u8; FWB_Q4K_SB_BYTES];

            let mut blocks_rem = total_blocks;
            while blocks_rem > 0 {
                let batch_blocks = blocks_rem.min(CHUNK_SB * FWB_Q4K_SB_BLOCKS);
                let read_bytes = batch_blocks * 144;
                src.read_exact(&mut in_buf[..read_bytes])?;

                let mut off = 0;
                while off < read_bytes {
                    let end = (off + FWB_Q4K_SB_BLOCKS * 144).min(read_bytes);
                    pack_q4k_superblock(&in_buf[off..end], &mut sb_buf);
                    dst.write_all(&sb_buf)?;
                    hasher.update(&sb_buf);
                    bytes_written += FWB_Q4K_SB_BYTES as u64;
                    off = end;
                }
                blocks_rem -= batch_blocks;
            }
            Ok((total_sb as u64, bytes_written, hasher.finalize()))
        }
        GgmlType::Q6_K => {
            let total_blocks = (n_elements as usize).div_ceil(256);
            let total_sb = total_blocks.div_ceil(FWB_Q6K_SB_BLOCKS);
            const CHUNK_SB: usize = 32;
            let mut in_buf = vec![0u8; CHUNK_SB * FWB_Q6K_SB_BLOCKS * 210];
            let mut sb_buf = [0u8; FWB_Q6K_SB_BYTES];

            let mut blocks_rem = total_blocks;
            while blocks_rem > 0 {
                let batch_blocks = blocks_rem.min(CHUNK_SB * FWB_Q6K_SB_BLOCKS);
                let read_bytes = batch_blocks * 210;
                src.read_exact(&mut in_buf[..read_bytes])?;

                let mut off = 0;
                while off < read_bytes {
                    let end = (off + FWB_Q6K_SB_BLOCKS * 210).min(read_bytes);
                    pack_q6k_superblock(&in_buf[off..end], &mut sb_buf);
                    dst.write_all(&sb_buf)?;
                    hasher.update(&sb_buf);
                    bytes_written += FWB_Q6K_SB_BYTES as u64;
                    off = end;
                }
                blocks_rem -= batch_blocks;
            }
            Ok((total_sb as u64, bytes_written, hasher.finalize()))
        }
        GgmlType::Q8_0 => {
            let total_blocks = (n_elements as usize).div_ceil(32);
            let total_sb = total_blocks.div_ceil(FWB_Q8_0_SB_BLOCKS);
            const CHUNK_SB: usize = 16;
            let mut in_buf = vec![0u8; CHUNK_SB * FWB_Q8_0_SB_BLOCKS * 34];
            let mut sb_buf = [0u8; FWB_Q8_0_SB_BYTES];

            let mut blocks_rem = total_blocks;
            while blocks_rem > 0 {
                let batch_blocks = blocks_rem.min(CHUNK_SB * FWB_Q8_0_SB_BLOCKS);
                let read_bytes = batch_blocks * 34;
                src.read_exact(&mut in_buf[..read_bytes])?;

                let mut off = 0;
                while off < read_bytes {
                    let end = (off + FWB_Q8_0_SB_BLOCKS * 34).min(read_bytes);
                    pack_q8_0_superblock(&in_buf[off..end], &mut sb_buf);
                    dst.write_all(&sb_buf)?;
                    hasher.update(&sb_buf);
                    bytes_written += FWB_Q8_0_SB_BYTES as u64;
                    off = end;
                }
                blocks_rem -= batch_blocks;
            }
            Ok((total_sb as u64, bytes_written, hasher.finalize()))
        }
        GgmlType::F16 | GgmlType::F32 => {
            let elem_bytes = ggml_type.block_bytes() as u64;
            let raw_bytes = n_elements * elem_bytes;
            let mut buf = vec![0u8; 64 * 1024];
            let mut rem = raw_bytes as usize;
            while rem > 0 {
                let chunk = rem.min(buf.len());
                src.read_exact(&mut buf[..chunk])?;
                dst.write_all(&buf[..chunk])?;
                hasher.update(&buf[..chunk]);
                bytes_written += chunk as u64;
                rem -= chunk;
            }
            let aligned = align_up(bytes_written, FWB_SUPERBLOCK_ALIGN as u64);
            if aligned > bytes_written {
                let pad = (aligned - bytes_written) as usize;
                let zeros = vec![0u8; pad];
                dst.write_all(&zeros)?;
                hasher.update(&zeros);
                bytes_written = aligned;
            }
            Ok((bytes_written / FWB_SUPERBLOCK_ALIGN as u64, bytes_written, hasher.finalize()))
        }
        GgmlType::Q4_0 => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Q4_0 not supported",
        )),
    }
}

fn count_moe_entries(tensors: &[GgufTensorInfo]) -> usize {
    let mut total = 0;
    for t in tensors {
        if let Some((_, exp_opt, _)) = parse_moe_tensor_name(&t.name) {
            match exp_opt {
                None if t.dims.len() >= 3 => total += t.dims[2] as usize,
                Some(_) => total += 1,
                _ => {}
            }
        }
    }
    total
}

/// Converts a GGUF v2/v3 file into a GPU-coalesced, SIMD-aligned `.fwb` file in streaming fashion
/// with bounded RAM (< 1 MB working buffers).
pub fn gguf_to_fwb<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    dst: &mut W,
) -> io::Result<RepackStats> {
    let hdr = parse_gguf_header(src)?;
    let meta_bytes = serialize_metadata(&hdr);

    let n_tensors = hdr.tensors.len();
    let n_moe_entries = count_moe_entries(&hdr.tensors);

    let metadata_offset = FwbHeader::SIZE as u64;
    let metadata_len = meta_bytes.len() as u64;
    let tensor_dir_offset = align_up(metadata_offset + metadata_len, 64);
    let tensor_dir_len = (n_tensors * FwbTensorDesc::SIZE) as u64;
    let moe_index_offset = align_up(tensor_dir_offset + tensor_dir_len, 64);
    let moe_index_len = if n_moe_entries > 0 {
        (FwbMoeHeader::SIZE + n_moe_entries * FwbMoeEntry::SIZE) as u64
    } else {
        0
    };
    let data_offset = align_up(moe_index_offset + moe_index_len, FWB_PAGE_ALIGN as u64);

    // Reserve header + directories space and write metadata
    dst.seek(SeekFrom::Start(0))?;
    write_zero_pad(dst, data_offset)?;
    dst.seek(SeekFrom::Start(metadata_offset))?;
    dst.write_all(&meta_bytes)?;

    dst.seek(SeekFrom::Start(data_offset))?;
    let mut cur_offset = data_offset;

    let mut fwb_tensors = Vec::with_capacity(n_tensors);
    let mut moe_entries = Vec::with_capacity(n_moe_entries);
    let mut gguf_data_bytes: u64 = 0;
    let mut fwb_data_bytes: u64 = 0;

    for t in &hdr.tensors {
        let fwb_qtype = map_quant_type(t.ggml_type)?;
        let gguf_abs_offset = hdr.data_offset + t.offset;
        gguf_data_bytes += t.byte_size();

        let mut dims = [1u64; 4];
        for (i, &d) in t.dims.iter().take(4).enumerate() {
            dims[i] = d;
        }

        if let Some((layer_id, None, role)) = parse_moe_tensor_name(&t.name)
            && t.dims.len() >= 3
        {
            // 3D stacked MoE tensor: split each expert at 4KB page boundaries for O(1) sparse DMA!
            let cols = t.dims[0];
            let rows = t.dims[1];
            let n_experts = t.dims[2];
            let expert_elems = cols * rows;
            let blk_elems = t.ggml_type.block_elements() as u64;
            let expert_gguf_bytes =
                expert_elems.div_ceil(blk_elems) * (t.ggml_type.block_bytes() as u64);

            let tensor_start = align_up(cur_offset, FWB_PAGE_ALIGN as u64);
            if tensor_start > cur_offset {
                write_zero_pad(dst, tensor_start - cur_offset)?;
                cur_offset = tensor_start;
            }

            let mut total_sbs = 0u64;
            let mut total_bytes = 0u64;
            for e in 0..n_experts {
                let slice_start = align_up(cur_offset, FWB_PAGE_ALIGN as u64);
                if slice_start > cur_offset {
                    write_zero_pad(dst, slice_start - cur_offset)?;
                    cur_offset = slice_start;
                }

                let (n_sb, written, crc) = stream_repack_slice(
                    src,
                    dst,
                    gguf_abs_offset + e * expert_gguf_bytes,
                    expert_elems,
                    t.ggml_type,
                )?;
                cur_offset += written;
                fwb_data_bytes += written;
                total_sbs += n_sb;
                total_bytes += written;

                moe_entries.push(FwbMoeEntry {
                    layer_id,
                    expert_id: e as u32,
                    role,
                    quant_type: fwb_qtype,
                    rows: rows as u32,
                    cols: cols as u32,
                    n_superblocks: n_sb as u32,
                    crc32: crc,
                    file_offset: slice_start,
                    byte_len: written,
                });
            }

            fwb_tensors.push(FwbTensorDesc {
                name: t.name.clone(),
                quant_type: fwb_qtype,
                dims,
                n_dims: t.dims.len() as u32,
                n_elements: t.n_elements(),
                n_superblocks: total_sbs,
                data_offset: tensor_start,
                data_bytes: total_bytes,
                crc32: 0, // per-expert CRCs stored in FWB_MOE_INDEX
                is_moe_split: true,
            });
        } else {
            // Standard dense tensor or 2D per-expert/shared-expert tensor
            let is_moe_2d = parse_moe_tensor_name(&t.name);
            let align = if is_moe_2d.is_some() {
                FWB_PAGE_ALIGN as u64
            } else {
                FWB_SUPERBLOCK_ALIGN as u64
            };
            let tensor_start = align_up(cur_offset, align);
            if tensor_start > cur_offset {
                write_zero_pad(dst, tensor_start - cur_offset)?;
                cur_offset = tensor_start;
            }

            let (n_sb, written, crc) =
                stream_repack_slice(src, dst, gguf_abs_offset, t.n_elements(), t.ggml_type)?;
            cur_offset += written;
            fwb_data_bytes += written;

            if let Some((layer_id, Some(exp_id), role)) = is_moe_2d {
                moe_entries.push(FwbMoeEntry {
                    layer_id,
                    expert_id: exp_id,
                    role,
                    quant_type: fwb_qtype,
                    rows: *t.dims.get(1).unwrap_or(&1) as u32,
                    cols: *t.dims.first().unwrap_or(&1) as u32,
                    n_superblocks: n_sb as u32,
                    crc32: crc,
                    file_offset: tensor_start,
                    byte_len: written,
                });
            }

            fwb_tensors.push(FwbTensorDesc {
                name: t.name.clone(),
                quant_type: fwb_qtype,
                dims,
                n_dims: t.dims.len() as u32,
                n_elements: t.n_elements(),
                n_superblocks: n_sb,
                data_offset: tensor_start,
                data_bytes: written,
                crc32: crc,
                is_moe_split: false,
            });
        }
    }

    let fwb_total_bytes = cur_offset;

    // Write FwbHeader
    let fwb_hdr = FwbHeader {
        magic: FWB_MAGIC,
        version: FWB_VERSION,
        flags: if moe_entries.is_empty() { 0 } else { 1 },
        superblock_align: FWB_SUPERBLOCK_ALIGN as u32,
        page_align: FWB_PAGE_ALIGN as u32,
        n_tensors: fwb_tensors.len() as u64,
        n_moe_entries: moe_entries.len() as u64,
        metadata_offset,
        metadata_len,
        tensor_dir_offset,
        moe_index_offset,
        data_offset,
    };
    dst.seek(SeekFrom::Start(0))?;
    dst.write_all(&fwb_hdr.to_bytes())?;

    // Write Tensor Directory
    dst.seek(SeekFrom::Start(tensor_dir_offset))?;
    for td in &fwb_tensors {
        dst.write_all(&td.to_bytes())?;
    }

    // Write FWB_MOE_INDEX
    if !moe_entries.is_empty() {
        let moe_hdr = FwbMoeHeader {
            magic: FWB_MOE_MAGIC,
            version: 1,
            n_layers: find_meta_u32(&hdr, ".block_count"),
            n_experts: find_meta_u32(&hdr, ".expert_count"),
            top_k: find_meta_u32(&hdr, ".expert_used_count"),
            n_shared_experts: find_meta_u32(&hdr, ".expert_shared_count"),
            n_entries: moe_entries.len() as u64,
        };
        dst.seek(SeekFrom::Start(moe_index_offset))?;
        dst.write_all(&moe_hdr.to_bytes())?;
        for me in &moe_entries {
            dst.write_all(&me.to_bytes())?;
        }
    }

    dst.seek(SeekFrom::Start(fwb_total_bytes))?;
    dst.flush()?;

    Ok(RepackStats {
        tensors_converted: fwb_tensors.len(),
        moe_entries_indexed: moe_entries.len(),
        gguf_data_bytes,
        fwb_data_bytes,
        fwb_total_bytes,
        peak_buffer_bytes: 256 * 1024, // bounded streaming buffers
    })
}

/// Reads the FWB header, tensor directory, and MoE expert index table.
pub fn read_fwb_index<R: Read + Seek>(r: &mut R) -> io::Result<FwbFileIndex> {
    r.seek(SeekFrom::Start(0))?;
    let mut hbuf = [0u8; FwbHeader::SIZE];
    r.read_exact(&mut hbuf)?;
    let header = FwbHeader::from_bytes(&hbuf)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Invalid FWB1 header"))?;

    r.seek(SeekFrom::Start(header.tensor_dir_offset))?;
    let mut tensors = Vec::with_capacity(header.n_tensors as usize);
    for _ in 0..header.n_tensors {
        let mut tbuf = [0u8; FwbTensorDesc::SIZE];
        r.read_exact(&mut tbuf)?;
        let td = FwbTensorDesc::from_bytes(&tbuf).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Corrupt FwbTensorDesc")
        })?;
        tensors.push(td);
    }

    let mut moe_header = None;
    let mut moe_entries = Vec::new();
    if header.n_moe_entries > 0 {
        r.seek(SeekFrom::Start(header.moe_index_offset))?;
        let mut mbuf = [0u8; FwbMoeHeader::SIZE];
        r.read_exact(&mut mbuf)?;
        let mh = FwbMoeHeader::from_bytes(&mbuf).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Invalid FWBM MoE header")
        })?;
        moe_entries.reserve(header.n_moe_entries as usize);
        for _ in 0..header.n_moe_entries {
            let mut ebuf = [0u8; FwbMoeEntry::SIZE];
            r.read_exact(&mut ebuf)?;
            let me = FwbMoeEntry::from_bytes(&ebuf).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Corrupt FwbMoeEntry")
            })?;
            moe_entries.push(me);
        }
        moe_header = Some(mh);
    }

    Ok(FwbFileIndex {
        header,
        tensors,
        moe_header,
        moe_entries,
    })
}
