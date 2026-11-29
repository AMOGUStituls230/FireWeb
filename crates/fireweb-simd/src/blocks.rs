//! Quantized block definitions for GGUF (Q4_K, Q6_K, Q8_0) and FireWeb (.fwb SIMD-aligned)
//! plus scalar reference kernels and Q4_K -> FWB_Q4X repacking.

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;

/// IEEE 754 binary16 (f16) -> f32 conversion (software fallback).
#[inline(always)]
pub fn f16_to_f32_scalar(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let e = (exp as u32) + (127 - 15);
    f32::from_bits(sign | (e << 23) | (mant << 13))
}

/// f32 -> IEEE 754 binary16 (f16) conversion (round-to-nearest-even).
#[inline(always)]
pub fn f32_to_f16_scalar(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

/// GGUF Q8_0 block: 32 weights, 34 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; 32],
}

/// GGUF Q4_K superblock: 256 weights, 144 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ4K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

/// GGUF Q6_K superblock: 256 weights, 210 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ6K {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: u16,
}

/// FireWeb `.fwb` SIMD-aligned Q4 superblock: 256 weights, 160 bytes (32-byte aligned).
/// Layout puts `qs` at byte offset 32..160 so every 32-byte chunk is 32-byte aligned
/// when the tensor buffer is 32/64-byte aligned, and pre-unpacks scales/mins + f32 d/dmin.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockFwbQ4X {
    pub d: f32,
    pub dmin: f32,
    pub scales: [u8; 8],
    pub mins: [u8; 8],
    pub _pad: [u8; 8],
    pub qs: [u8; 128],
}

/// Quantized activation block (256 elements) for fast integer AVX2 dot products.
/// `bsums[k]` holds the sum of the 16 elements `qs[16*k .. 16*(k+1)]`.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub _pad: [u32; 7],
    pub bsums: [i16; 16],
    pub qs: [i8; 256],
}

/// Decode 6-bit scale and min for sub-block `j` (0..8) in Q4_K.
#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Repack GGUF `BlockQ4K` slice into FireWeb `.fwb` `BlockFwbQ4X` slice.
pub fn repack_q4k_to_fwb_q4x(src: &[BlockQ4K], dst: &mut [BlockFwbQ4X]) {
    assert_eq!(src.len(), dst.len());
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        d.d = f16_to_f32_scalar(s.d);
        d.dmin = f16_to_f32_scalar(s.dmin);
        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &s.scales);
            d.scales[j] = sc;
            d.mins[j] = m;
        }
        d._pad = [0; 8];
        d.qs = s.qs;
    }
}

/// Quantize `f32` activation slice (length multiple of 256) into `BlockQ8K`.
pub fn quantize_row_q8k_scalar(x: &[f32], out: &mut [BlockQ8K]) {
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb);
    for (i, blk) in out.iter_mut().enumerate() {
        let xp = &x[i * QK_K..(i + 1) * QK_K];
        let mut amax = 0.0f32;
        for &v in xp {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let d = amax / 127.0;
        let id = 127.0 / amax;
        blk.d = d;
        for g in 0..16 {
            let mut sum = 0i16;
            let base = g * 16;
            for l in 0..16 {
                let q = (xp[base + l] * id).round().clamp(-127.0, 127.0) as i8;
                blk.qs[base + l] = q;
                sum += q as i16;
            }
            blk.bsums[g] = sum;
        }
    }
}

/// Quantize `f32` activation slice (length multiple of 32) into `BlockQ8_0`.
pub fn quantize_row_q8_0_scalar(x: &[f32], out: &mut [BlockQ8_0]) {
    let nb = x.len() / QK8_0;
    assert_eq!(out.len(), nb);
    for (i, blk) in out.iter_mut().enumerate() {
        let xp = &x[i * QK8_0..(i + 1) * QK8_0];
        let mut amax = 0.0f32;
        for &v in xp {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            blk.d = 0;
            blk.qs = [0; 32];
            continue;
        }
        let d = amax / 127.0;
        let id = 127.0 / amax;
        blk.d = f32_to_f16_scalar(d);
        for l in 0..32 {
            blk.qs[l] = (xp[l] * id).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Scalar reference dot product: Q4_K x f32.
pub fn dot_q4k_f32_scalar(w: &[BlockQ4K], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (bi, blk) in w.iter().enumerate() {
        let d = f16_to_f32_scalar(blk.d);
        let dmin = f16_to_f32_scalar(blk.dmin);
        let xp = &x[bi * QK_K..(bi + 1) * QK_K];
        let mut is = 0usize;
        for j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &blk.scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, &blk.scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let qbase = j * 32;
            let xbase = j * 64;
            for l in 0..32 {
                let q = blk.qs[qbase + l];
                let q_lo = (q & 0x0F) as f32;
                let q_hi = (q >> 4) as f32;
                acc += (d1 * q_lo - min1) * xp[xbase + l];
                acc += (d2 * q_hi - min2) * xp[xbase + 32 + l];
            }
            is += 2;
        }
    }
    acc
}

/// Scalar reference dot product: FWB_Q4X x f32.
pub fn dot_fwb_q4x_f32_scalar(w: &[BlockFwbQ4X], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (bi, blk) in w.iter().enumerate() {
        let d = blk.d;
        let dmin = blk.dmin;
        let xp = &x[bi * QK_K..(bi + 1) * QK_K];
        let mut is = 0usize;
        for j in 0..4 {
            let d1 = d * (blk.scales[is] as f32);
            let min1 = dmin * (blk.mins[is] as f32);
            let d2 = d * (blk.scales[is + 1] as f32);
            let min2 = dmin * (blk.mins[is + 1] as f32);
            let qbase = j * 32;
            let xbase = j * 64;
            for l in 0..32 {
                let q = blk.qs[qbase + l];
                let q_lo = (q & 0x0F) as f32;
                let q_hi = (q >> 4) as f32;
                acc += (d1 * q_lo - min1) * xp[xbase + l];
                acc += (d2 * q_hi - min2) * xp[xbase + 32 + l];
            }
            is += 2;
        }
    }
    acc
}

/// Scalar reference dot product: Q6_K x f32.
pub fn dot_q6k_f32_scalar(w: &[BlockQ6K], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (bi, blk) in w.iter().enumerate() {
        let d = f16_to_f32_scalar(blk.d);
        let xp = &x[bi * QK_K..(bi + 1) * QK_K];
        for n in 0..2 {
            let ql = &blk.ql[n * 64..(n + 1) * 64];
            let qh = &blk.qh[n * 32..(n + 1) * 32];
            let sc = &blk.scales[n * 8..(n + 1) * 8];
            let xbase = n * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                acc += d * (sc[is + 0] as f32) * (q1 as f32) * xp[xbase + l];
                acc += d * (sc[is + 2] as f32) * (q2 as f32) * xp[xbase + l + 32];
                acc += d * (sc[is + 4] as f32) * (q3 as f32) * xp[xbase + l + 64];
                acc += d * (sc[is + 6] as f32) * (q4 as f32) * xp[xbase + l + 96];
            }
        }
    }
    acc
}

/// Scalar reference dot product: Q8_0 x f32.
pub fn dot_q8_0_f32_scalar(w: &[BlockQ8_0], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (bi, blk) in w.iter().enumerate() {
        let d = f16_to_f32_scalar(blk.d);
        let xp = &x[bi * QK8_0..(bi + 1) * QK8_0];
        let mut sum = 0.0f32;
        for l in 0..32 {
            sum += (blk.qs[l] as f32) * xp[l];
        }
        acc += d * sum;
    }
    acc
}
