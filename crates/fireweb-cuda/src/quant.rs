//! Pure-Rust FP16 & Q4_0 / Q8_0 block quantization utilities.
//!
//! Block layouts match GGUF / FireWeb (.fwb) conventions:
//! - `Q4_0`: 32 weights per block = 2-byte `f16` scale + 16 bytes packed 4-bit nibbles (18 bytes/block = 4.5 bpw).
//!   Nibbles are unsigned [0..15] with zero-point 8: `w = (nibble - 8) * scale`.
//! - `Q8_0`: 32 weights per block = 4-byte `f32` scale + 32 `i8` weights (36 bytes/block = 9.0 bpw).

/// Convert IEEE 754 `f32` to `f16` (stored as `u16`).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;

    if exp == 0xff {
        // Inf or NaN
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00; // Overflow to Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // Underflow to 0
        }
        let mant = (frac | 0x80_0000) >> (1 - new_exp + 13);
        return sign | (mant as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

/// Convert `f16` (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;

    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Q4_0 block size in elements.
pub const Q4_0_BLOCK_SIZE: usize = 32;
/// Q4_0 block size in bytes (2-byte f16 scale + 16 bytes packed nibbles).
pub const Q4_0_BYTES: usize = 18;

/// Quantize a slice of `f32` (length must be multiple of 32) into `Q4_0` bytes.
pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % Q4_0_BLOCK_SIZE, 0);
    let n_blocks = src.len() / Q4_0_BLOCK_SIZE;
    let mut dst = Vec::with_capacity(n_blocks * Q4_0_BYTES);

    for blk in src.chunks_exact(Q4_0_BLOCK_SIZE) {
        let mut amax = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in blk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_val = v;
            }
        }
        let d = max_val / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f32_to_f16(d);
        dst.extend_from_slice(&d_f16.to_le_bytes());

        // Pack low nibble = blk[i], high nibble = blk[i + 16] (GGUF Q4_0 layout)
        for i in 0..16 {
            let q0 = ((blk[i] * id + 8.5) as i32).clamp(0, 15) as u8;
            let q1 = ((blk[i + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
            dst.push(q0 | (q1 << 4));
        }
    }
    dst
}

/// Dequantize `Q4_0` bytes back to `f32` (CPU reference).
pub fn dequantize_q4_0(src: &[u8], n_elems: usize) -> Vec<f32> {
    assert_eq!(n_elems % Q4_0_BLOCK_SIZE, 0);
    let n_blocks = n_elems / Q4_0_BLOCK_SIZE;
    assert_eq!(src.len(), n_blocks * Q4_0_BYTES);
    let mut out = vec![0.0f32; n_elems];

    for b in 0..n_blocks {
        let blk = &src[b * Q4_0_BYTES..(b + 1) * Q4_0_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let base = b * Q4_0_BLOCK_SIZE;
        for i in 0..16 {
            let byte = blk[2 + i];
            let q0 = (byte & 0x0f) as i32 - 8;
            let q1 = (byte >> 4) as i32 - 8;
            out[base + i] = (q0 as f32) * d;
            out[base + i + 16] = (q1 as f32) * d;
        }
    }
    out
}

/// Q8_0 block size in elements.
pub const Q8_0_BLOCK_SIZE: usize = 32;
/// Q8_0 block size in bytes (4-byte f32 scale + 32 i8s).
pub const Q8_0_BYTES: usize = 36;

/// Quantize a slice of `f32` (length must be multiple of 32) into `Q8_0` bytes.
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % Q8_0_BLOCK_SIZE, 0);
    let n_blocks = src.len() / Q8_0_BLOCK_SIZE;
    let mut dst = Vec::with_capacity(n_blocks * Q8_0_BYTES);

    for blk in src.chunks_exact(Q8_0_BLOCK_SIZE) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        dst.extend_from_slice(&d.to_le_bytes());
        for &v in blk {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            dst.push(q as u8);
        }
    }
    dst
}

/// Dequantize `Q8_0` bytes back to `f32` (CPU reference).
pub fn dequantize_q8_0(src: &[u8], n_elems: usize) -> Vec<f32> {
    assert_eq!(n_elems % Q8_0_BLOCK_SIZE, 0);
    let n_blocks = n_elems / Q8_0_BLOCK_SIZE;
    assert_eq!(src.len(), n_blocks * Q8_0_BYTES);
    let mut out = vec![0.0f32; n_elems];

    for b in 0..n_blocks {
        let blk = &src[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let base = b * Q8_0_BLOCK_SIZE;
        for i in 0..32 {
            out[base + i] = (blk[4 + i] as i8 as f32) * d;
        }
    }
    out
}

/// FireWeb `.fwb` GPU-coalesced Q4 superblock:
/// 256 weights = 8 sub-blocks of 32 weights.
/// Layout (144 bytes, 4.5 bpw):
/// - `[0..16)`: 8 x `f16` scales (`s[0..8]`)
/// - `[16..144)`: 32 x `u32` packed 4-bit nibbles (1 `u32` = 8 weights for warp lane `0..31`)
pub const Q4_FWB_BLOCK_SIZE: usize = 256;
pub const Q4_FWB_BYTES: usize = 144;

/// Quantize `f32` slice (length multiple of 256) into FireWeb `.fwb` GPU-coalesced Q4 superblocks.
pub fn quantize_q4_fwb(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % Q4_FWB_BLOCK_SIZE, 0);
    let n_super = src.len() / Q4_FWB_BLOCK_SIZE;
    let mut dst = Vec::with_capacity(n_super * Q4_FWB_BYTES);

    for sblk in src.chunks_exact(Q4_FWB_BLOCK_SIZE) {
        let mut scales = [0.0f32; 8];
        for (sb, sub) in sblk.chunks_exact(32).enumerate() {
            let mut amax = 0.0f32;
            let mut max_val = 0.0f32;
            for &v in sub {
                let av = v.abs();
                if av > amax {
                    amax = av;
                    max_val = v;
                }
            }
            let d = max_val / -8.0;
            scales[sb] = d;
            dst.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        }
        // 32 lanes, each lane holds 8 consecutive weights belonging to sub-block `lane / 4`
        for lane in 0..32 {
            let d = scales[lane >> 2];
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut packed = 0u32;
            for j in 0..8 {
                let q = ((sblk[lane * 8 + j] * id + 8.5) as i32).clamp(0, 15) as u32;
                packed |= q << (j * 4);
            }
            dst.extend_from_slice(&packed.to_le_bytes());
        }
    }
    dst
}

/// Dequantize FireWeb `.fwb` Q4 superblocks back to `f32` (CPU reference).
pub fn dequantize_q4_fwb(src: &[u8], n_elems: usize) -> Vec<f32> {
    assert_eq!(n_elems % Q4_FWB_BLOCK_SIZE, 0);
    let n_super = n_elems / Q4_FWB_BLOCK_SIZE;
    assert_eq!(src.len(), n_super * Q4_FWB_BYTES);
    let mut out = vec![0.0f32; n_elems];

    for s in 0..n_super {
        let blk = &src[s * Q4_FWB_BYTES..(s + 1) * Q4_FWB_BYTES];
        let mut scales = [0.0f32; 8];
        for sb in 0..8 {
            scales[sb] = f16_to_f32(u16::from_le_bytes([blk[sb * 2], blk[sb * 2 + 1]]));
        }
        let base = s * Q4_FWB_BLOCK_SIZE;
        for lane in 0..32 {
            let d = scales[lane >> 2];
            let off = 16 + lane * 4;
            let packed = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            for j in 0..8 {
                let q = ((packed >> (j * 4)) & 0x0f) as i32 - 8;
                out[base + lane * 8 + j] = (q as f32) * d;
            }
        }
    }
    out
}

/// Convert a slice of `f32` values to packed little-endian IEEE 754 `f16` bytes (`2 * src.len()` bytes).
pub fn f32_slice_to_f16_bytes(src: &[f32]) -> Vec<u8> {
    let mut dst = Vec::with_capacity(src.len() * 2);
    for &v in src {
        dst.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f32_slice_to_f16_bytes_empty() {
        assert!(f32_slice_to_f16_bytes(&[]).is_empty());
    }

    #[test]
    fn test_f32_slice_to_f16_bytes_values_and_roundtrip() {
        let input = [0.0f32, -0.0, 1.0, -2.5, 0.125, 65504.0];
        let bytes = f32_slice_to_f16_bytes(&input);
        assert_eq!(bytes.len(), input.len() * 2);

        // Verify exact little-endian encoding of known IEEE 754 f16 bit patterns.
        assert_eq!(&bytes[0..2], &[0x00, 0x00]); // +0.0
        assert_eq!(&bytes[2..4], &[0x00, 0x80]); // -0.0
        assert_eq!(&bytes[4..6], &[0x00, 0x3c]); // 1.0
        assert_eq!(&bytes[6..8], &[0x00, 0xc1]); // -2.5

        for (i, &expected) in input.iter().enumerate() {
            let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            assert_eq!(bits, f32_to_f16(expected));
            let decoded = f16_to_f32(bits);
            assert_eq!(decoded.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn test_f32_slice_to_f16_bytes_special_and_subnormal() {
        let input = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-10, 1e10];
        let bytes = f32_slice_to_f16_bytes(&input);
        assert_eq!(bytes.len(), input.len() * 2);

        let inf = u16::from_le_bytes([bytes[0], bytes[1]]);
        let ninf = u16::from_le_bytes([bytes[2], bytes[3]]);
        let nan = u16::from_le_bytes([bytes[4], bytes[5]]);
        let underflow = u16::from_le_bytes([bytes[6], bytes[7]]);
        let overflow = u16::from_le_bytes([bytes[8], bytes[9]]);

        assert_eq!(inf, 0x7c00);
        assert_eq!(ninf, 0xfc00);
        assert!(f16_to_f32(nan).is_nan());
        assert_eq!(underflow, 0x0000);
        assert_eq!(overflow, 0x7c00);
    }
}
