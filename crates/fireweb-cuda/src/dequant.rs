//! GGUF/`.fwb` weight dequantization to `f32` (CPU reference).
//!
//! Layouts match the GGUF v3 block formats, ported from `python/fireweb/runtime_torch.py`.

use fireweb_master::gguf::GgmlType;

use crate::quant::f16_to_f32;

/// Number of elements covered by one quantization superblock for `K`-quant types.
pub fn quant_block_elems(dtype: &GgmlType) -> usize {
    match dtype {
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8K => 256,
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => 32,
        GgmlType::Q8_0 | GgmlType::Q8_1 => 32,
        _ => 1,
    }
}

/// Bytes per quantization block for `dtype` (GGUF layout).
pub fn quant_block_bytes(dtype: &GgmlType) -> usize {
    match dtype {
        GgmlType::Q4K => 144,
        GgmlType::Q5K => 176,
        GgmlType::Q6K => 210,
        GgmlType::Q8K => 292,
        GgmlType::Q4_0 => 18,
        GgmlType::Q4_1 => 20,
        GgmlType::Q5_0 => 22,
        GgmlType::Q5_1 => 24,
        GgmlType::Q8_0 | GgmlType::Q8_1 => 34,
        _ => 0,
    }
}

#[inline]
fn read_f16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

pub fn dequant_q4_k_block(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 144);
    debug_assert_eq!(out.len(), 256);
    let d = read_f16(b, 0);
    let dmin = read_f16(b, 2);
    let sc = &b[4..16];
    let qs = &b[16..144];

    let scale_min = |j: usize| -> (f32, f32) {
        if j < 4 {
            ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
        } else {
            (
                ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4)) as f32,
                ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32,
            )
        }
    };

    for j in 0..4 {
        let (sc1, m1) = scale_min(2 * j);
        let (sc2, m2) = scale_min(2 * j + 1);
        let d1 = d * sc1;
        let dm1 = dmin * m1;
        let d2 = d * sc2;
        let dm2 = dmin * m2;
        let chunk = &qs[j * 32..(j + 1) * 32];
        let o = j * 64;
        for i in 0..32 {
            out[o + i] = d1 * (chunk[i] & 0x0F) as f32 - dm1;
            out[o + 32 + i] = d2 * (chunk[i] >> 4) as f32 - dm2;
        }
    }
}

fn dequant_q6_k_block(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 210);
    debug_assert_eq!(out.len(), 256);
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = read_f16(b, 208);

    for n in 0..2 {
        let ql_n = &ql[n * 64..(n + 1) * 64];
        let qh_n = &qh[n * 32..(n + 1) * 32];
        let sc_n = &sc[n * 8..(n + 1) * 8];
        for l in 0..32 {
            let is_idx = l >> 4;
            let s0 = sc_n[is_idx] as i8 as f32 * d;
            let s1 = sc_n[is_idx + 2] as i8 as f32 * d;
            let s2 = sc_n[is_idx + 4] as i8 as f32 * d;
            let s3 = sc_n[is_idx + 6] as i8 as f32 * d;
            let h = qh_n[l];
            let q1 = ((ql_n[l] & 0x0F) | (((h >> 0) & 3) << 4)) as i32 - 32;
            let q2 = ((ql_n[l + 32] & 0x0F) | (((h >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql_n[l] >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql_n[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
            out[n * 128 + l] = s0 * q1 as f32;
            out[n * 128 + l + 32] = s1 * q2 as f32;
            out[n * 128 + l + 64] = s2 * q3 as f32;
            out[n * 128 + l + 96] = s3 * q4 as f32;
        }
    }
}

fn dequant_q8_0_block(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 34);
    debug_assert_eq!(out.len(), 32);
    let d = read_f16(b, 0);
    for i in 0..32 {
        out[i] = d * (b[2 + i] as i8) as f32;
    }
}

fn dequant_q4_0_block(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 18);
    debug_assert_eq!(out.len(), 32);
    let d = read_f16(b, 0);
    for i in 0..16 {
        let byte = b[2 + i];
        out[i] = d * ((byte & 0x0F) as i32 - 8) as f32;
        out[i + 16] = d * ((byte >> 4) as i32 - 8) as f32;
    }
}

fn dequant_q5_0_block(b: &[u8], out: &mut [f32]) {
    debug_assert_eq!(b.len(), 22);
    debug_assert_eq!(out.len(), 32);
    let d = read_f16(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    let qs = &b[6..22];
    for j in 0..16 {
        let xh0 = (((qh >> j) & 1) << 4) as u8;
        let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
        let q0 = ((qs[j] & 0x0F) | xh0) as i32 - 16;
        let q1 = ((qs[j] >> 4) | xh1) as i32 - 16;
        out[j] = d * q0 as f32;
        out[j + 16] = d * q1 as f32;
    }
}

/// Dequantize a whole tensor payload to `f32`. `n_elems` = product of tensor dims.
pub fn dequant_tensor(src: &[u8], dtype: &GgmlType, n_elems: usize) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; n_elems];
    match dtype {
        GgmlType::F32 => {
            let need = n_elems * 4;
            if src.len() < need {
                return Err("F32 tensor too small".into());
            }
            for (i, c) in out.iter_mut().enumerate() {
                *c = f32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            if src.len() < n_elems * 2 {
                return Err("F16 tensor too small".into());
            }
            for (i, c) in out.iter_mut().enumerate() {
                *c = f16_to_f32(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]));
            }
        }
        GgmlType::Bf16 => {
            if src.len() < n_elems * 2 {
                return Err("BF16 tensor too small".into());
            }
            for (i, c) in out.iter_mut().enumerate() {
                let u = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]) as u32;
                *c = f32::from_bits(u << 16);
            }
        }
        GgmlType::Q4K => {
            let be = quant_block_bytes(dtype);
            for (bidx, chunk) in out.chunks_exact_mut(256).enumerate() {
                dequant_q4_k_block(&src[bidx * be..(bidx + 1) * be], chunk);
            }
        }
        GgmlType::Q6K => {
            let be = quant_block_bytes(dtype);
            for (bidx, chunk) in out.chunks_exact_mut(256).enumerate() {
                dequant_q6_k_block(&src[bidx * be..(bidx + 1) * be], chunk);
            }
        }
        GgmlType::Q8_0 => {
            let be = quant_block_bytes(dtype);
            for (bidx, chunk) in out.chunks_exact_mut(32).enumerate() {
                dequant_q8_0_block(&src[bidx * be..(bidx + 1) * be], chunk);
            }
        }
        GgmlType::Q4_0 => {
            let be = quant_block_bytes(dtype);
            for (bidx, chunk) in out.chunks_exact_mut(32).enumerate() {
                dequant_q4_0_block(&src[bidx * be..(bidx + 1) * be], chunk);
            }
        }
        GgmlType::Q5_0 => {
            let be = quant_block_bytes(dtype);
            for (bidx, chunk) in out.chunks_exact_mut(32).enumerate() {
                dequant_q5_0_block(&src[bidx * be..(bidx + 1) * be], chunk);
            }
        }
        other => {
            return Err(format!("dequant_tensor: unsupported dtype {other:?}"));
        }
    }
    Ok(out)
}

/// Dequantize a single matrix row (`row_elems` elements starting at `row_idx`).
/// `src` must contain the full tensor payload (row stride = row_elems elements).
pub fn dequant_row(
    src: &[u8],
    dtype: &GgmlType,
    row_elems: usize,
    row_idx: usize,
) -> Result<Vec<f32>, String> {
    let be = quant_block_bytes(dtype);
    if be == 0 {
        // Element-wise dtype (F32/F16/BF16): row is `row_elems` contiguous elems.
        let esize = match dtype {
            GgmlType::F32 => 4usize,
            GgmlType::F16 | GgmlType::Bf16 => 2,
            _ => return Err(format!("unsupported dtype {dtype:?} in dequant_row")),
        };
        let off = row_idx * row_elems * esize;
        let row_src = &src[off..off + row_elems * esize];
        return dequant_tensor(row_src, dtype, row_elems);
    }
    let elems_per_block = quant_block_elems(dtype);
    let blocks_per_row = row_elems / elems_per_block;
    let row_start_block = row_idx * blocks_per_row;
    let n_blocks = blocks_per_row;
    let byte_off = row_start_block * be;
    let byte_len = n_blocks * be;
    let row_src = &src[byte_off..byte_off + byte_len];
    dequant_tensor(row_src, dtype, n_blocks * elems_per_block)
}
