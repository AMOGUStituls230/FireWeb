//! AVX2 + FMA + F16C SIMD kernels for FireWeb quantized matvec (M=1) and matmul (M>1).
//! Supports Q4_K, FWB_Q4X (32-byte aligned .fwb), Q6_K, and Q8_0.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::blocks::{
    f16_to_f32_scalar, f32_to_f16_scalar, get_scale_min_k4, BlockFwbQ4X, BlockQ4K, BlockQ6K,
    BlockQ8K, BlockQ8_0, QK8_0, QK_K,
};

#[inline(always)]
unsafe fn hsum_i32_avx2(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(sum128);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
    let sum32 = _mm_add_epi32(sum64, shuf2);
    _mm_cvtsi128_si32(sum32)
}

#[inline(always)]
unsafe fn f16_to_f32_f16c(h: u16) -> f32 {
    let v = _mm_cvtsi32_si128(h as i32);
    let f = _mm_cvtph_ps(v);
    _mm_cvtss_f32(f)
}

/// Fast AVX2 activation quantization: f32[nb*256] -> BlockQ8K[nb].
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_row_q8k_avx2(x: &[f32], out: &mut [BlockQ8K]) {
    let nb = x.len() / QK_K;
    debug_assert_eq!(out.len(), nb);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let min_i8 = _mm256_set1_epi32(-127);
    let max_i8 = _mm256_set1_epi32(127);
    let ones_u8_128 = _mm_set1_epi8(1);

    for i in 0..nb {
        let xp = x.as_ptr().add(i * QK_K);
        let mut vmax = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < 256 {
            let v0 = _mm256_and_ps(_mm256_loadu_ps(xp.add(k)), abs_mask);
            let v1 = _mm256_and_ps(_mm256_loadu_ps(xp.add(k + 8)), abs_mask);
            let v2 = _mm256_and_ps(_mm256_loadu_ps(xp.add(k + 16)), abs_mask);
            let v3 = _mm256_and_ps(_mm256_loadu_ps(xp.add(k + 24)), abs_mask);
            let m01 = _mm256_max_ps(v0, v1);
            let m23 = _mm256_max_ps(v2, v3);
            vmax = _mm256_max_ps(vmax, _mm256_max_ps(m01, m23));
            k += 32;
        }
        let hi = _mm256_extractf128_ps::<1>(vmax);
        let lo = _mm256_castps256_ps128(vmax);
        let m128 = _mm_max_ps(lo, hi);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64));
        let amax = _mm_cvtss_f32(m32);

        let blk = &mut out[i];
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let d = amax / 127.0;
        let id = 127.0 / amax;
        blk.d = d;
        let vid = _mm256_set1_ps(id);

        let qptr = blk.qs.as_mut_ptr();
        let mut g = 0usize;
        for c in 0..8 {
            let base = c * 32;
            let f0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(base)), vid);
            let f1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(base + 8)), vid);
            let f2 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(base + 16)), vid);
            let f3 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(base + 24)), vid);

            let i0 = _mm256_max_epi32(min_i8, _mm256_min_epi32(max_i8, _mm256_cvtps_epi32(f0)));
            let i1 = _mm256_max_epi32(min_i8, _mm256_min_epi32(max_i8, _mm256_cvtps_epi32(f1)));
            let i2 = _mm256_max_epi32(min_i8, _mm256_min_epi32(max_i8, _mm256_cvtps_epi32(f2)));
            let i3 = _mm256_max_epi32(min_i8, _mm256_min_epi32(max_i8, _mm256_cvtps_epi32(f3)));

            // Pack i32 -> i16 -> i8 and fix AVX2 128-bit lane interleaving
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let p0123 = _mm256_packs_epi16(p01, p23);
            // After two in-lane packs, dword order is [a0, b0, c0, d0, a1, b1, c1, d1].
            // Permute to [a0, a1, b0, b1, c0, c1, d0, d1] (set_epi32 is high-to-low).
            let idx = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
            let q32 = _mm256_permutevar8x32_epi32(p0123, idx);
            _mm256_storeu_si256(qptr.add(base) as *mut __m256i, q32);

            // Compute 2 bsums (16 elements each) from low/high 128-bit lanes
            let q_lo = _mm256_castsi256_si128(q32);
            let q_hi = _mm256_extracti128_si256::<1>(q32);

            let s_lo = _mm_maddubs_epi16(ones_u8_128, q_lo);
            let s_lo = _mm_hadd_epi16(s_lo, s_lo);
            let s_lo = _mm_hadd_epi16(s_lo, s_lo);
            let s_lo = _mm_hadd_epi16(s_lo, s_lo);
            blk.bsums[g] = _mm_extract_epi16::<0>(s_lo) as i16;

            let s_hi = _mm_maddubs_epi16(ones_u8_128, q_hi);
            let s_hi = _mm_hadd_epi16(s_hi, s_hi);
            let s_hi = _mm_hadd_epi16(s_hi, s_hi);
            let s_hi = _mm_hadd_epi16(s_hi, s_hi);
            blk.bsums[g + 1] = _mm_extract_epi16::<0>(s_hi) as i16;
            g += 2;
        }
    }
}

/// Fast AVX2 activation quantization: f32[nb*32] -> BlockQ8_0[nb].
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_row_q8_0_avx2(x: &[f32], out: &mut [BlockQ8_0]) {
    let nb = x.len() / QK8_0;
    debug_assert_eq!(out.len(), nb);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let min_i8 = _mm256_set1_epi32(-127);
    let max_i8 = _mm256_set1_epi32(127);
    let idx = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);

    for i in 0..nb {
        let xp = x.as_ptr().add(i * QK8_0);
        let v0 = _mm256_and_ps(_mm256_loadu_ps(xp), abs_mask);
        let v1 = _mm256_and_ps(_mm256_loadu_ps(xp.add(8)), abs_mask);
        let v2 = _mm256_and_ps(_mm256_loadu_ps(xp.add(16)), abs_mask);
        let v3 = _mm256_and_ps(_mm256_loadu_ps(xp.add(24)), abs_mask);
        let vmax = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        let m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps::<1>(vmax));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64)));

        let blk = &mut out[i];
        if amax == 0.0 {
            blk.d = 0;
            blk.qs = [0; 32];
            continue;
        }
        blk.d = f32_to_f16_scalar(amax / 127.0);
        let vid = _mm256_set1_ps(127.0 / amax);
        let f0 = _mm256_mul_ps(_mm256_loadu_ps(xp), vid);
        let f1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(8)), vid);
        let f2 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(16)), vid);
        let f3 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(24)), vid);
        let i0 = _mm256_max_epi32(min_i8, _mm256_min_epi32(max_i8, _mm256_cvtps_epi32(f0)));
        let i1 = _mm256_max_epi32(min_i8, _mm256_min_epi32(max_i8, _mm256_cvtps_epi32(f1)));
        let i2 = _mm256_max_epi32(min_i8, _mm256_min_epi32(max_i8, _mm256_cvtps_epi32(f2)));
        let i3 = _mm256_max_epi32(min_i8, _mm256_min_epi32(max_i8, _mm256_cvtps_epi32(f3)));
        let p0123 = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        let q32 = _mm256_permutevar8x32_epi32(p0123, idx);
        let qptr = std::ptr::addr_of_mut!(blk.qs) as *mut __m256i;
        _mm256_storeu_si256(qptr, q32);
    }
}

/// Single-row AVX2+FMA+F16C dot product: Q4_K x Q8_K.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4k_q8k_avx2(w: *const BlockQ4K, x: *const BlockQ8K, nb: usize) -> f32 {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut sumf = 0.0f32;

    for bi in 0..nb {
        if bi + 2 < nb {
            _mm_prefetch(w.add(bi + 2) as *const i8, _MM_HINT_T0);
        }
        let wb = &*w.add(bi);
        let xb = &*x.add(bi);
        let d = f16_to_f32_f16c(wb.d) * xb.d;
        let dmin = f16_to_f32_f16c(wb.dmin) * xb.d;

        let mut sumi = _mm256_setzero_si256();
        let mut sum_m = 0i32;

        let qptr = wb.qs.as_ptr();
        let xptr = xb.qs.as_ptr();

        for j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * j, &wb.scales);
            let (sc2, m2) = get_scale_min_k4(2 * j + 1, &wb.scales);

            let bs0 = xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32;
            let bs1 = xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32;
            sum_m += (m1 as i32) * bs0 + (m2 as i32) * bs1;

            let qv = _mm256_loadu_si256(qptr.add(j * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(qv, mask_lo);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask_lo);

            let x_lo = _mm256_loadu_si256(xptr.add(j * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(xptr.add(j * 64 + 32) as *const __m256i);

            let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_16);
            let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_16);

            let vsc1 = _mm256_set1_epi32(sc1 as i32);
            let vsc2 = _mm256_set1_epi32(sc2 as i32);
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p_lo, vsc1));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p_hi, vsc2));
        }

        let isum = hsum_i32_avx2(sumi) as f32;
        sumf += d * isum - dmin * (sum_m as f32);
    }
    sumf
}

/// 4-row register-blocked AVX2+FMA+F16C matvec kernel: 4 rows of Q4_K x 1 row of Q8_K.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot4_q4k_q8k_avx2(
    w0: *const BlockQ4K,
    w1: *const BlockQ4K,
    w2: *const BlockQ4K,
    w3: *const BlockQ4K,
    x: *const BlockQ8K,
    nb: usize,
) -> [f32; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = [0.0f32; 4];

    for bi in 0..nb {
        if bi + 2 < nb {
            _mm_prefetch(w0.add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w2.add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3.add(bi + 2) as *const i8, _MM_HINT_T0);
        }
        let xb = &*x.add(bi);
        let dx = xb.d;
        let xptr = xb.qs.as_ptr();

        let b0 = &*w0.add(bi);
        let b1 = &*w1.add(bi);
        let b2 = &*w2.add(bi);
        let b3 = &*w3.add(bi);

        let mut si0 = _mm256_setzero_si256();
        let mut si1 = _mm256_setzero_si256();
        let mut si2 = _mm256_setzero_si256();
        let mut si3 = _mm256_setzero_si256();
        let mut sm0 = 0i32;
        let mut sm1 = 0i32;
        let mut sm2 = 0i32;
        let mut sm3 = 0i32;

        for j in 0..4 {
            let x_lo = _mm256_loadu_si256(xptr.add(j * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(xptr.add(j * 64 + 32) as *const __m256i);
            let bs0 = xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32;
            let bs1 = xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32;

            macro_rules! step_row {
                ($b:expr, $si:expr, $sm:expr) => {{
                    let (sc1, m1) = get_scale_min_k4(2 * j, &$b.scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, &$b.scales);
                    $sm += (m1 as i32) * bs0 + (m2 as i32) * bs1;
                    let qv = _mm256_loadu_si256($b.qs.as_ptr().add(j * 32) as *const __m256i);
                    let q_lo = _mm256_and_si256(qv, mask_lo);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask_lo);
                    let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_16);
                    let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_16);
                    $si = _mm256_add_epi32($si, _mm256_mullo_epi32(p_lo, _mm256_set1_epi32(sc1 as i32)));
                    $si = _mm256_add_epi32($si, _mm256_mullo_epi32(p_hi, _mm256_set1_epi32(sc2 as i32)));
                }};
            }
            step_row!(b0, si0, sm0);
            step_row!(b1, si1, sm1);
            step_row!(b2, si2, sm2);
            step_row!(b3, si3, sm3);
        }

        acc[0] += (f16_to_f32_f16c(b0.d) * dx) * (hsum_i32_avx2(si0) as f32)
            - (f16_to_f32_f16c(b0.dmin) * dx) * (sm0 as f32);
        acc[1] += (f16_to_f32_f16c(b1.d) * dx) * (hsum_i32_avx2(si1) as f32)
            - (f16_to_f32_f16c(b1.dmin) * dx) * (sm1 as f32);
        acc[2] += (f16_to_f32_f16c(b2.d) * dx) * (hsum_i32_avx2(si2) as f32)
            - (f16_to_f32_f16c(b2.dmin) * dx) * (sm2 as f32);
        acc[3] += (f16_to_f32_f16c(b3.d) * dx) * (hsum_i32_avx2(si3) as f32)
            - (f16_to_f32_f16c(b3.dmin) * dx) * (sm3 as f32);
    }
    acc
}

/// Single-row AVX2+FMA dot product: FireWeb `.fwb` SIMD-aligned `BlockFwbQ4X` x `BlockQ8K`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_fwb_q4x_q8k_avx2(w: *const BlockFwbQ4X, x: *const BlockQ8K, nb: usize) -> f32 {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut sumf = 0.0f32;

    for bi in 0..nb {
        if bi + 2 < nb {
            _mm_prefetch(w.add(bi + 2) as *const i8, _MM_HINT_T0);
        }
        let wb = &*w.add(bi);
        let xb = &*x.add(bi);
        let d = wb.d * xb.d;
        let dmin = wb.dmin * xb.d;

        let mut sumi = _mm256_setzero_si256();
        let mut sum_m = 0i32;

        let qptr = wb.qs.as_ptr();
        let xptr = xb.qs.as_ptr();

        for j in 0..4 {
            let sc1 = wb.scales[2 * j] as i32;
            let sc2 = wb.scales[2 * j + 1] as i32;
            let m1 = wb.mins[2 * j] as i32;
            let m2 = wb.mins[2 * j + 1] as i32;

            let bs0 = xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32;
            let bs1 = xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32;
            sum_m += m1 * bs0 + m2 * bs1;

            let qv = _mm256_loadu_si256(qptr.add(j * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(qv, mask_lo);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask_lo);

            let x_lo = _mm256_loadu_si256(xptr.add(j * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(xptr.add(j * 64 + 32) as *const __m256i);

            let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_16);
            let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_16);

            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p_lo, _mm256_set1_epi32(sc1)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p_hi, _mm256_set1_epi32(sc2)));
        }

        sumf += d * (hsum_i32_avx2(sumi) as f32) - dmin * (sum_m as f32);
    }
    sumf
}

/// 4-row register-blocked AVX2+FMA matvec kernel: 4 rows of `BlockFwbQ4X` x `BlockQ8K`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot4_fwb_q4x_q8k_avx2(
    w0: *const BlockFwbQ4X,
    w1: *const BlockFwbQ4X,
    w2: *const BlockFwbQ4X,
    w3: *const BlockFwbQ4X,
    x: *const BlockQ8K,
    nb: usize,
) -> [f32; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = [0.0f32; 4];

    for bi in 0..nb {
        if bi + 2 < nb {
            _mm_prefetch(w0.add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w2.add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3.add(bi + 2) as *const i8, _MM_HINT_T0);
        }
        let xb = &*x.add(bi);
        let dx = xb.d;
        let xptr = xb.qs.as_ptr();

        let b0 = &*w0.add(bi);
        let b1 = &*w1.add(bi);
        let b2 = &*w2.add(bi);
        let b3 = &*w3.add(bi);

        let mut si0 = _mm256_setzero_si256();
        let mut si1 = _mm256_setzero_si256();
        let mut si2 = _mm256_setzero_si256();
        let mut si3 = _mm256_setzero_si256();
        let mut sm0 = 0i32;
        let mut sm1 = 0i32;
        let mut sm2 = 0i32;
        let mut sm3 = 0i32;

        for j in 0..4 {
            let x_lo = _mm256_loadu_si256(xptr.add(j * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(xptr.add(j * 64 + 32) as *const __m256i);
            let bs0 = xb.bsums[4 * j] as i32 + xb.bsums[4 * j + 1] as i32;
            let bs1 = xb.bsums[4 * j + 2] as i32 + xb.bsums[4 * j + 3] as i32;

            macro_rules! step_fwb {
                ($b:expr, $si:expr, $sm:expr) => {{
                    let sc1 = $b.scales[2 * j] as i32;
                    let sc2 = $b.scales[2 * j + 1] as i32;
                    $sm += ($b.mins[2 * j] as i32) * bs0 + ($b.mins[2 * j + 1] as i32) * bs1;
                    let qv = _mm256_loadu_si256($b.qs.as_ptr().add(j * 32) as *const __m256i);
                    let q_lo = _mm256_and_si256(qv, mask_lo);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask_lo);
                    let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_16);
                    let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_16);
                    $si = _mm256_add_epi32($si, _mm256_mullo_epi32(p_lo, _mm256_set1_epi32(sc1)));
                    $si = _mm256_add_epi32($si, _mm256_mullo_epi32(p_hi, _mm256_set1_epi32(sc2)));
                }};
            }
            step_fwb!(b0, si0, sm0);
            step_fwb!(b1, si1, sm1);
            step_fwb!(b2, si2, sm2);
            step_fwb!(b3, si3, sm3);
        }

        acc[0] += (b0.d * dx) * (hsum_i32_avx2(si0) as f32) - (b0.dmin * dx) * (sm0 as f32);
        acc[1] += (b1.d * dx) * (hsum_i32_avx2(si1) as f32) - (b1.dmin * dx) * (sm1 as f32);
        acc[2] += (b2.d * dx) * (hsum_i32_avx2(si2) as f32) - (b2.dmin * dx) * (sm2 as f32);
        acc[3] += (b3.d * dx) * (hsum_i32_avx2(si3) as f32) - (b3.dmin * dx) * (sm3 as f32);
    }
    acc
}

/// 4x2 zero-register-spill AVX2+FMA micro-kernel for MatMul (M>1):
/// 4 rows of `BlockFwbQ4X` x 2 batch columns of `BlockQ8K` (fits in 16 YMM registers).
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matmul_4x2_fwb_q4x_avx2(
    w: [*const BlockFwbQ4X; 4],
    x: [*const BlockQ8K; 2],
    nb: usize,
) -> [[f32; 2]; 4] {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = [[0.0f32; 2]; 4]; // [row][col]

    for bi in 0..nb {
        if bi + 2 < nb {
            _mm_prefetch(w[0].add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w[1].add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w[2].add(bi + 2) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w[3].add(bi + 2) as *const i8, _MM_HINT_T0);
        }
        let wb = [&*w[0].add(bi), &*w[1].add(bi), &*w[2].add(bi), &*w[3].add(bi)];
        let xb0 = &*x[0].add(bi);
        let xb1 = &*x[1].add(bi);

        let mut si = [[_mm256_setzero_si256(); 2]; 4];
        let mut sm = [[0i32; 2]; 4];

        for j in 0..4 {
            let x_lo0 = _mm256_loadu_si256(xb0.qs.as_ptr().add(j * 64) as *const __m256i);
            let x_hi0 = _mm256_loadu_si256(xb0.qs.as_ptr().add(j * 64 + 32) as *const __m256i);
            let x_lo1 = _mm256_loadu_si256(xb1.qs.as_ptr().add(j * 64) as *const __m256i);
            let x_hi1 = _mm256_loadu_si256(xb1.qs.as_ptr().add(j * 64 + 32) as *const __m256i);

            let bs0_0 = xb0.bsums[4 * j] as i32 + xb0.bsums[4 * j + 1] as i32;
            let bs1_0 = xb0.bsums[4 * j + 2] as i32 + xb0.bsums[4 * j + 3] as i32;
            let bs0_1 = xb1.bsums[4 * j] as i32 + xb1.bsums[4 * j + 1] as i32;
            let bs1_1 = xb1.bsums[4 * j + 2] as i32 + xb1.bsums[4 * j + 3] as i32;

            for r in 0..4 {
                let vsc1 = _mm256_set1_epi32(wb[r].scales[2 * j] as i32);
                let vsc2 = _mm256_set1_epi32(wb[r].scales[2 * j + 1] as i32);
                let m1 = wb[r].mins[2 * j] as i32;
                let m2 = wb[r].mins[2 * j + 1] as i32;
                sm[r][0] += m1 * bs0_0 + m2 * bs1_0;
                sm[r][1] += m1 * bs0_1 + m2 * bs1_1;

                let qv = _mm256_loadu_si256(wb[r].qs.as_ptr().add(j * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(qv, mask_lo);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask_lo);

                let p_lo0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo0), ones_16);
                let p_hi0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi0), ones_16);
                si[r][0] = _mm256_add_epi32(si[r][0], _mm256_mullo_epi32(p_lo0, vsc1));
                si[r][0] = _mm256_add_epi32(si[r][0], _mm256_mullo_epi32(p_hi0, vsc2));

                let p_lo1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo1), ones_16);
                let p_hi1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi1), ones_16);
                si[r][1] = _mm256_add_epi32(si[r][1], _mm256_mullo_epi32(p_lo1, vsc1));
                si[r][1] = _mm256_add_epi32(si[r][1], _mm256_mullo_epi32(p_hi1, vsc2));
            }
        }

        for r in 0..4 {
            acc[r][0] += (wb[r].d * xb0.d) * (hsum_i32_avx2(si[r][0]) as f32)
                - (wb[r].dmin * xb0.d) * (sm[r][0] as f32);
            acc[r][1] += (wb[r].d * xb1.d) * (hsum_i32_avx2(si[r][1]) as f32)
                - (wb[r].dmin * xb1.d) * (sm[r][1] as f32);
        }
    }
    acc
}

/// Single-row AVX2+FMA+F16C dot product: Q6_K x Q8_K.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6k_q8k_avx2(w: *const BlockQ6K, x: *const BlockQ8K, nb: usize) -> f32 {
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_qh = _mm256_set1_epi8(0x03);
    let mut sumf = 0.0f32;

    for bi in 0..nb {
        if bi + 2 < nb {
            _mm_prefetch(w.add(bi + 2) as *const i8, _MM_HINT_T0);
        }
        let wb = &*w.add(bi);
        let xb = &*x.add(bi);
        let d = f16_to_f32_f16c(wb.d) * xb.d;

        let mut sumi = _mm256_setzero_si256();
        let mut sum_m = 0i32;

        for n in 0..2 {
            let ql_ptr = wb.ql.as_ptr().add(n * 64);
            let qh_ptr = wb.qh.as_ptr().add(n * 32);
            let sc_ptr = wb.scales.as_ptr().add(n * 8);
            let x_ptr = xb.qs.as_ptr().add(n * 128);
            let b_base = n * 8;

            let ql_lo = _mm256_loadu_si256(ql_ptr as *const __m256i);
            let ql_hi = _mm256_loadu_si256(ql_ptr.add(32) as *const __m256i);
            let qh_v = _mm256_loadu_si256(qh_ptr as *const __m256i);

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql_lo, mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(qh_v, mask_qh)),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql_hi, mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qh_v), mask_qh)),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qh_v), mask_qh)),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), mask_lo),
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qh_v), mask_qh)),
            );

            let x1 = _mm256_loadu_si256(x_ptr as *const __m256i);
            let x2 = _mm256_loadu_si256(x_ptr.add(32) as *const __m256i);
            let x3 = _mm256_loadu_si256(x_ptr.add(64) as *const __m256i);
            let x4 = _mm256_loadu_si256(x_ptr.add(96) as *const __m256i);

            // Each 32-element q_k has sc[2*k] for low 128-bit lane and sc[2*k+1] for high 128-bit lane.
            macro_rules! acc_q6 {
                ($q:expr, $x:expr, $s0:expr, $s1:expr, $b0:expr, $b1:expr) => {{
                    let sc0 = *sc_ptr.add($s0) as i32;
                    let sc1 = *sc_ptr.add($s1) as i32;
                    sum_m += sc0 * (xb.bsums[b_base + $b0] as i32)
                        + sc1 * (xb.bsums[b_base + $b1] as i32);
                    let sc_vec = _mm256_set_m128i(
                        _mm_set1_epi16(sc1 as i16),
                        _mm_set1_epi16(sc0 as i16),
                    );
                    let p = _mm256_maddubs_epi16($q, $x);
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, sc_vec));
                }};
            }

            acc_q6!(q1, x1, 0, 1, 0, 1);
            acc_q6!(q2, x2, 2, 3, 2, 3);
            acc_q6!(q3, x3, 4, 5, 4, 5);
            acc_q6!(q4, x4, 6, 7, 6, 7);
        }

        let isum = hsum_i32_avx2(sumi) - 32 * sum_m;
        sumf += d * (isum as f32);
    }
    sumf
}

/// Single-row AVX2+FMA+F16C dot product: Q8_0 x Q8_0.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0_q8_0_avx2(w: *const BlockQ8_0, x: *const BlockQ8_0, nb: usize) -> f32 {
    let ones_16 = _mm256_set1_epi16(1);
    let mut sumf = 0.0f32;

    for bi in 0..nb {
        if bi + 4 < nb {
            _mm_prefetch(w.add(bi + 4) as *const i8, _MM_HINT_T0);
        }
        let wb = &*w.add(bi);
        let xb = &*x.add(bi);
        let d = f16_to_f32_f16c(wb.d) * f16_to_f32_f16c(xb.d);

        let wq = _mm256_loadu_si256(std::ptr::addr_of!(wb.qs) as *const __m256i);
        let xq = _mm256_loadu_si256(std::ptr::addr_of!(xb.qs) as *const __m256i);
        let aw = _mm256_abs_epi8(wq);
        let sx = _mm256_sign_epi8(xq, wq);
        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones_16);
        sumf += d * (hsum_i32_avx2(p) as f32);
    }
    sumf
}

/// 4-row register-blocked AVX2+FMA+F16C dot product: 4 rows of Q8_0 x 1 row of Q8_0.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot4_q8_0_q8_0_avx2(
    w0: *const BlockQ8_0,
    w1: *const BlockQ8_0,
    w2: *const BlockQ8_0,
    w3: *const BlockQ8_0,
    x: *const BlockQ8_0,
    nb: usize,
) -> [f32; 4] {
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = [0.0f32; 4];

    for bi in 0..nb {
        if bi + 4 < nb {
            _mm_prefetch(w0.add(bi + 4) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add(bi + 4) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w2.add(bi + 4) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3.add(bi + 4) as *const i8, _MM_HINT_T0);
        }
        let xb = &*x.add(bi);
        let dx = f16_to_f32_f16c(xb.d);
        let xq = _mm256_loadu_si256(std::ptr::addr_of!(xb.qs) as *const __m256i);

        let b0 = &*w0.add(bi);
        let b1 = &*w1.add(bi);
        let b2 = &*w2.add(bi);
        let b3 = &*w3.add(bi);

        macro_rules! step_q8 {
            ($b:expr) => {{
                let wq = _mm256_loadu_si256(std::ptr::addr_of!($b.qs) as *const __m256i);
                let aw = _mm256_abs_epi8(wq);
                let sx = _mm256_sign_epi8(xq, wq);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones_16);
                (f16_to_f32_f16c($b.d) * dx) * (hsum_i32_avx2(p) as f32)
            }};
        }
        acc[0] += step_q8!(b0);
        acc[1] += step_q8!(b1);
        acc[2] += step_q8!(b2);
        acc[3] += step_q8!(b3);
    }
    acc
}

/// Scalar fallback wrapper for non-AVX2 CPUs.
pub fn quantize_row_q8k(x: &[f32], out: &mut [BlockQ8K]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { quantize_row_q8k_avx2(x, out) };
        return;
    }
    crate::blocks::quantize_row_q8k_scalar(x, out);
}

pub fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { quantize_row_q8_0_avx2(x, out) };
        return;
    }
    crate::blocks::quantize_row_q8_0_scalar(x, out);
}

#[allow(dead_code)]
fn _keep_f16_scalar() -> f32 {
    f16_to_f32_scalar(0)
}
