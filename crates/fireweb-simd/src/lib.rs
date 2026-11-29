//! FireWeb SIMD Compute Kernels (`fireweb_simd`)
//!
//! Multi-threaded AVX2+FMA+F16C quantized matvec & cache-blocked matmul kernels
//! for Q4_K, Q6_K, Q8_0, and 32-byte aligned `.fwb` (`BlockFwbQ4X`) weights.

pub mod blocks;
pub mod pool;
pub mod simd_avx2;

use std::cell::RefCell;

use blocks::{
    repack_q4k_to_fwb_q4x, BlockFwbQ4X, BlockQ4K, BlockQ6K, BlockQ8K, BlockQ8_0, QK8_0, QK_K,
};
use pool::global_pool;
use simd_avx2::{
    dot4_fwb_q4x_q8k_avx2, dot4_q4k_q8k_avx2, dot4_q8_0_q8_0_avx2, dot_fwb_q4x_q8k_avx2,
    dot_q4k_q8k_avx2, dot_q6k_q8k_avx2, dot_q8_0_q8_0_avx2, matmul_4x2_fwb_q4x_avx2,
    quantize_row_q8_0, quantize_row_q8k,
};

thread_local! {
    static SCRATCH_Q8K: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
    static SCRATCH_Q8_0: RefCell<Vec<BlockQ8_0>> = const { RefCell::new(Vec::new()) };
}

fn with_q8k_scratch<R>(len: usize, f: impl FnOnce(&mut [BlockQ8K]) -> R) -> R {
    SCRATCH_Q8K.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(
                len,
                BlockQ8K {
                    d: 0.0,
                    _pad: [0; 7],
                    bsums: [0; 16],
                    qs: [0; 256],
                },
            );
        }
        f(&mut buf[..len])
    })
}

fn with_q8_0_scratch<R>(len: usize, f: impl FnOnce(&mut [BlockQ8_0]) -> R) -> R {
    SCRATCH_Q8_0.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, BlockQ8_0 { d: 0, qs: [0; 32] });
        }
        f(&mut buf[..len])
    })
}

// ============================================================================
// Multi-threaded MatVec (M = 1)
// ============================================================================

struct MatvecCtx<W, X> {
    w: *const W,
    x: *const X,
    y: *mut f32,
    rows: usize,
    nb: usize,
}
unsafe impl<W, X> Sync for MatvecCtx<W, X> {}

pub fn matvec_q4k(w: &[BlockQ4K], x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    assert_eq!(cols % QK_K, 0);
    let nb = cols / QK_K;
    assert_eq!(w.len(), rows * nb);
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);

    with_q8k_scratch(nb, |xq| {
        quantize_row_q8k(x, xq);
        let ctx = MatvecCtx {
            w: w.as_ptr(),
            x: xq.as_ptr(),
            y: y.as_mut_ptr(),
            rows,
            nb,
        };
        let row_groups = (rows + 3) / 4;
        global_pool().parallel_for(row_groups, &ctx, |cptr, g_start, g_end| unsafe {
            let ctx = &*(cptr as *const MatvecCtx<BlockQ4K, BlockQ8K>);
            let r_start = g_start * 4;
            let r_end = (g_end * 4).min(ctx.rows);
            let mut r = r_start;
            while r + 4 <= r_end {
                let res = dot4_q4k_q8k_avx2(
                    ctx.w.add(r * ctx.nb),
                    ctx.w.add((r + 1) * ctx.nb),
                    ctx.w.add((r + 2) * ctx.nb),
                    ctx.w.add((r + 3) * ctx.nb),
                    ctx.x,
                    ctx.nb,
                );
                *ctx.y.add(r) = res[0];
                *ctx.y.add(r + 1) = res[1];
                *ctx.y.add(r + 2) = res[2];
                *ctx.y.add(r + 3) = res[3];
                r += 4;
            }
            while r < r_end {
                *ctx.y.add(r) = dot_q4k_q8k_avx2(ctx.w.add(r * ctx.nb), ctx.x, ctx.nb);
                r += 1;
            }
        });
    });
}

pub fn matvec_fwb_q4x(w: &[BlockFwbQ4X], x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    assert_eq!(cols % QK_K, 0);
    let nb = cols / QK_K;
    assert_eq!(w.len(), rows * nb);
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);

    with_q8k_scratch(nb, |xq| {
        quantize_row_q8k(x, xq);
        let ctx = MatvecCtx {
            w: w.as_ptr(),
            x: xq.as_ptr(),
            y: y.as_mut_ptr(),
            rows,
            nb,
        };
        let row_groups = (rows + 3) / 4;
        global_pool().parallel_for(row_groups, &ctx, |cptr, g_start, g_end| unsafe {
            let ctx = &*(cptr as *const MatvecCtx<BlockFwbQ4X, BlockQ8K>);
            let r_start = g_start * 4;
            let r_end = (g_end * 4).min(ctx.rows);
            let mut r = r_start;
            while r + 4 <= r_end {
                let res = dot4_fwb_q4x_q8k_avx2(
                    ctx.w.add(r * ctx.nb),
                    ctx.w.add((r + 1) * ctx.nb),
                    ctx.w.add((r + 2) * ctx.nb),
                    ctx.w.add((r + 3) * ctx.nb),
                    ctx.x,
                    ctx.nb,
                );
                *ctx.y.add(r) = res[0];
                *ctx.y.add(r + 1) = res[1];
                *ctx.y.add(r + 2) = res[2];
                *ctx.y.add(r + 3) = res[3];
                r += 4;
            }
            while r < r_end {
                *ctx.y.add(r) = dot_fwb_q4x_q8k_avx2(ctx.w.add(r * ctx.nb), ctx.x, ctx.nb);
                r += 1;
            }
        });
    });
}

pub fn matvec_q6k(w: &[BlockQ6K], x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    assert_eq!(cols % QK_K, 0);
    let nb = cols / QK_K;
    assert_eq!(w.len(), rows * nb);
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);

    with_q8k_scratch(nb, |xq| {
        quantize_row_q8k(x, xq);
        let ctx = MatvecCtx {
            w: w.as_ptr(),
            x: xq.as_ptr(),
            y: y.as_mut_ptr(),
            rows,
            nb,
        };
        global_pool().parallel_for(rows, &ctx, |cptr, r_start, r_end| unsafe {
            let ctx = &*(cptr as *const MatvecCtx<BlockQ6K, BlockQ8K>);
            for r in r_start..r_end {
                *ctx.y.add(r) = dot_q6k_q8k_avx2(ctx.w.add(r * ctx.nb), ctx.x, ctx.nb);
            }
        });
    });
}

pub fn matvec_q8_0(w: &[BlockQ8_0], x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    assert_eq!(cols % QK8_0, 0);
    let nb = cols / QK8_0;
    assert_eq!(w.len(), rows * nb);
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);

    with_q8_0_scratch(nb, |xq| {
        quantize_row_q8_0(x, xq);
        let ctx = MatvecCtx {
            w: w.as_ptr(),
            x: xq.as_ptr(),
            y: y.as_mut_ptr(),
            rows,
            nb,
        };
        let row_groups = (rows + 3) / 4;
        global_pool().parallel_for(row_groups, &ctx, |cptr, g_start, g_end| unsafe {
            let ctx = &*(cptr as *const MatvecCtx<BlockQ8_0, BlockQ8_0>);
            let r_start = g_start * 4;
            let r_end = (g_end * 4).min(ctx.rows);
            let mut r = r_start;
            while r + 4 <= r_end {
                let res = dot4_q8_0_q8_0_avx2(
                    ctx.w.add(r * ctx.nb),
                    ctx.w.add((r + 1) * ctx.nb),
                    ctx.w.add((r + 2) * ctx.nb),
                    ctx.w.add((r + 3) * ctx.nb),
                    ctx.x,
                    ctx.nb,
                );
                *ctx.y.add(r) = res[0];
                *ctx.y.add(r + 1) = res[1];
                *ctx.y.add(r + 2) = res[2];
                *ctx.y.add(r + 3) = res[3];
                r += 4;
            }
            while r < r_end {
                *ctx.y.add(r) = dot_q8_0_q8_0_avx2(ctx.w.add(r * ctx.nb), ctx.x, ctx.nb);
                r += 1;
            }
        });
    });
}

// ============================================================================
// Multi-threaded Cache-Blocked MatMul (M > 1): C[M, N] = A[M, K] * W[N, K]^T
// ============================================================================

struct MatmulCtx<W, X> {
    w: *const W,
    aq: *const X,
    c: *mut f32,
    m: usize,
    n: usize,
    nb: usize,
}
unsafe impl<W, X> Sync for MatmulCtx<W, X> {}

/// Cache-blocked 4x4 MatMul for `BlockFwbQ4X`: C[M, N] = A[M, K] * W[N, K]^T.
pub fn matmul_fwb_q4x(
    w: &[BlockFwbQ4X],
    a: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    assert_eq!(k % QK_K, 0);
    let nb = k / QK_K;
    assert_eq!(w.len(), n * nb);
    assert_eq!(a.len(), m * k);
    assert_eq!(c.len(), m * n);

    if m == 1 {
        matvec_fwb_q4x(w, a, c, n, k);
        return;
    }

    with_q8k_scratch(m * nb, |aq| {
        for row in 0..m {
            quantize_row_q8k(&a[row * k..(row + 1) * k], &mut aq[row * nb..(row + 1) * nb]);
        }

        let ctx = MatmulCtx {
            w: w.as_ptr(),
            aq: aq.as_ptr(),
            c: c.as_mut_ptr(),
            m,
            n,
            nb,
        };
        let row_groups = (n + 3) / 4;
        global_pool().parallel_for(row_groups, &ctx, |cptr, g_start, g_end| unsafe {
            let ctx = &*(cptr as *const MatmulCtx<BlockFwbQ4X, BlockQ8K>);
            let r_start = g_start * 4;
            let r_end = (g_end * 4).min(ctx.n);
            let mut r = r_start;
            while r + 4 <= r_end {
                let w_ptrs = [
                    ctx.w.add(r * ctx.nb),
                    ctx.w.add((r + 1) * ctx.nb),
                    ctx.w.add((r + 2) * ctx.nb),
                    ctx.w.add((r + 3) * ctx.nb),
                ];
                let mut col = 0usize;
                while col + 2 <= ctx.m {
                    let x_ptrs = [ctx.aq.add(col * ctx.nb), ctx.aq.add((col + 1) * ctx.nb)];
                    let tile = matmul_4x2_fwb_q4x_avx2(w_ptrs, x_ptrs, ctx.nb);
                    for dr in 0..4 {
                        for dc in 0..2 {
                            *ctx.c.add((col + dc) * ctx.n + (r + dr)) = tile[dr][dc];
                        }
                    }
                    col += 2;
                }
                while col < ctx.m {
                    let res = dot4_fwb_q4x_q8k_avx2(
                        w_ptrs[0],
                        w_ptrs[1],
                        w_ptrs[2],
                        w_ptrs[3],
                        ctx.aq.add(col * ctx.nb),
                        ctx.nb,
                    );
                    for dr in 0..4 {
                        *ctx.c.add(col * ctx.n + (r + dr)) = res[dr];
                    }
                    col += 1;
                }
                r += 4;
            }
            while r < r_end {
                let wp = ctx.w.add(r * ctx.nb);
                for col in 0..ctx.m {
                    *ctx.c.add(col * ctx.n + r) =
                        dot_fwb_q4x_q8k_avx2(wp, ctx.aq.add(col * ctx.nb), ctx.nb);
                }
                r += 1;
            }
        });
    });
}

pub fn matmul_q4k(w: &[BlockQ4K], a: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    assert_eq!(k % QK_K, 0);
    let nb = k / QK_K;
    if m == 1 {
        matvec_q4k(w, a, c, n, k);
        return;
    }
    with_q8k_scratch(m * nb, |aq| {
        for row in 0..m {
            quantize_row_q8k(&a[row * k..(row + 1) * k], &mut aq[row * nb..(row + 1) * nb]);
        }
        let ctx = MatmulCtx {
            w: w.as_ptr(),
            aq: aq.as_ptr(),
            c: c.as_mut_ptr(),
            m,
            n,
            nb,
        };
        let row_groups = (n + 3) / 4;
        global_pool().parallel_for(row_groups, &ctx, |cptr, g_start, g_end| unsafe {
            let ctx = &*(cptr as *const MatmulCtx<BlockQ4K, BlockQ8K>);
            let r_start = g_start * 4;
            let r_end = (g_end * 4).min(ctx.n);
            let mut r = r_start;
            while r + 4 <= r_end {
                for col in 0..ctx.m {
                    let res = dot4_q4k_q8k_avx2(
                        ctx.w.add(r * ctx.nb),
                        ctx.w.add((r + 1) * ctx.nb),
                        ctx.w.add((r + 2) * ctx.nb),
                        ctx.w.add((r + 3) * ctx.nb),
                        ctx.aq.add(col * ctx.nb),
                        ctx.nb,
                    );
                    for dr in 0..4 {
                        *ctx.c.add(col * ctx.n + (r + dr)) = res[dr];
                    }
                }
                r += 4;
            }
            while r < r_end {
                for col in 0..ctx.m {
                    *ctx.c.add(col * ctx.n + r) =
                        dot_q4k_q8k_avx2(ctx.w.add(r * ctx.nb), ctx.aq.add(col * ctx.nb), ctx.nb);
                }
                r += 1;
            }
        });
    });
}

pub fn matmul_q6k(w: &[BlockQ6K], a: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    assert_eq!(k % QK_K, 0);
    let nb = k / QK_K;
    if m == 1 {
        matvec_q6k(w, a, c, n, k);
        return;
    }
    with_q8k_scratch(m * nb, |aq| {
        for row in 0..m {
            quantize_row_q8k(&a[row * k..(row + 1) * k], &mut aq[row * nb..(row + 1) * nb]);
        }
        let ctx = MatmulCtx {
            w: w.as_ptr(),
            aq: aq.as_ptr(),
            c: c.as_mut_ptr(),
            m,
            n,
            nb,
        };
        global_pool().parallel_for(n, &ctx, |cptr, r_start, r_end| unsafe {
            let ctx = &*(cptr as *const MatmulCtx<BlockQ6K, BlockQ8K>);
            for r in r_start..r_end {
                let wp = ctx.w.add(r * ctx.nb);
                for col in 0..ctx.m {
                    *ctx.c.add(col * ctx.n + r) =
                        dot_q6k_q8k_avx2(wp, ctx.aq.add(col * ctx.nb), ctx.nb);
                }
            }
        });
    });
}

pub fn matmul_q8_0(w: &[BlockQ8_0], a: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    assert_eq!(k % QK8_0, 0);
    let nb = k / QK8_0;
    if m == 1 {
        matvec_q8_0(w, a, c, n, k);
        return;
    }
    with_q8_0_scratch(m * nb, |aq| {
        for row in 0..m {
            quantize_row_q8_0(&a[row * k..(row + 1) * k], &mut aq[row * nb..(row + 1) * nb]);
        }
        let ctx = MatmulCtx {
            w: w.as_ptr(),
            aq: aq.as_ptr(),
            c: c.as_mut_ptr(),
            m,
            n,
            nb,
        };
        let row_groups = (n + 3) / 4;
        global_pool().parallel_for(row_groups, &ctx, |cptr, g_start, g_end| unsafe {
            let ctx = &*(cptr as *const MatmulCtx<BlockQ8_0, BlockQ8_0>);
            let r_start = g_start * 4;
            let r_end = (g_end * 4).min(ctx.n);
            let mut r = r_start;
            while r + 4 <= r_end {
                for col in 0..ctx.m {
                    let res = dot4_q8_0_q8_0_avx2(
                        ctx.w.add(r * ctx.nb),
                        ctx.w.add((r + 1) * ctx.nb),
                        ctx.w.add((r + 2) * ctx.nb),
                        ctx.w.add((r + 3) * ctx.nb),
                        ctx.aq.add(col * ctx.nb),
                        ctx.nb,
                    );
                    for dr in 0..4 {
                        *ctx.c.add(col * ctx.n + (r + dr)) = res[dr];
                    }
                }
                r += 4;
            }
            while r < r_end {
                for col in 0..ctx.m {
                    *ctx.c.add(col * ctx.n + r) =
                        dot_q8_0_q8_0_avx2(ctx.w.add(r * ctx.nb), ctx.aq.add(col * ctx.nb), ctx.nb);
                }
                r += 1;
            }
        });
    });
}

// ============================================================================
// C-ABI Exports for Python ctypes / FFI
// ============================================================================

#[no_mangle]
pub extern "C" fn fw_set_num_threads(n: usize) {
    global_pool().set_num_threads(n);
}

#[no_mangle]
pub extern "C" fn fw_get_num_threads() -> usize {
    global_pool().num_threads()
}

#[no_mangle]
pub unsafe extern "C" fn fw_repack_q4k_to_fwb_q4x(
    src: *const u8,
    dst: *mut u8,
    n_blocks: usize,
) {
    let s = std::slice::from_raw_parts(src as *const BlockQ4K, n_blocks);
    let d = std::slice::from_raw_parts_mut(dst as *mut BlockFwbQ4X, n_blocks);
    repack_q4k_to_fwb_q4x(s, d);
}

#[no_mangle]
pub unsafe extern "C" fn fw_matvec_q4k(
    w: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: usize,
    cols: usize,
) {
    let nb = cols / QK_K;
    matvec_q4k(
        std::slice::from_raw_parts(w as *const BlockQ4K, rows * nb),
        std::slice::from_raw_parts(x, cols),
        std::slice::from_raw_parts_mut(y, rows),
        rows,
        cols,
    );
}

#[no_mangle]
pub unsafe extern "C" fn fw_matvec_fwb_q4x(
    w: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: usize,
    cols: usize,
) {
    let nb = cols / QK_K;
    matvec_fwb_q4x(
        std::slice::from_raw_parts(w as *const BlockFwbQ4X, rows * nb),
        std::slice::from_raw_parts(x, cols),
        std::slice::from_raw_parts_mut(y, rows),
        rows,
        cols,
    );
}

#[no_mangle]
pub unsafe extern "C" fn fw_matvec_q6k(
    w: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: usize,
    cols: usize,
) {
    let nb = cols / QK_K;
    matvec_q6k(
        std::slice::from_raw_parts(w as *const BlockQ6K, rows * nb),
        std::slice::from_raw_parts(x, cols),
        std::slice::from_raw_parts_mut(y, rows),
        rows,
        cols,
    );
}

#[no_mangle]
pub unsafe extern "C" fn fw_matvec_q8_0(
    w: *const u8,
    x: *const f32,
    y: *mut f32,
    rows: usize,
    cols: usize,
) {
    let nb = cols / QK8_0;
    matvec_q8_0(
        std::slice::from_raw_parts(w as *const BlockQ8_0, rows * nb),
        std::slice::from_raw_parts(x, cols),
        std::slice::from_raw_parts_mut(y, rows),
        rows,
        cols,
    );
}

#[no_mangle]
pub unsafe extern "C" fn fw_matmul_fwb_q4x(
    w: *const u8,
    a: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) {
    let nb = k / QK_K;
    matmul_fwb_q4x(
        std::slice::from_raw_parts(w as *const BlockFwbQ4X, n * nb),
        std::slice::from_raw_parts(a, m * k),
        std::slice::from_raw_parts_mut(c, m * n),
        m,
        n,
        k,
    );
}

#[no_mangle]
pub unsafe extern "C" fn fw_matmul_q4k(
    w: *const u8,
    a: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) {
    let nb = k / QK_K;
    matmul_q4k(
        std::slice::from_raw_parts(w as *const BlockQ4K, n * nb),
        std::slice::from_raw_parts(a, m * k),
        std::slice::from_raw_parts_mut(c, m * n),
        m,
        n,
        k,
    );
}

#[no_mangle]
pub unsafe extern "C" fn fw_matmul_q6k(
    w: *const u8,
    a: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) {
    let nb = k / QK_K;
    matmul_q6k(
        std::slice::from_raw_parts(w as *const BlockQ6K, n * nb),
        std::slice::from_raw_parts(a, m * k),
        std::slice::from_raw_parts_mut(c, m * n),
        m,
        n,
        k,
    );
}

#[no_mangle]
pub unsafe extern "C" fn fw_matmul_q8_0(
    w: *const u8,
    a: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
) {
    let nb = k / QK8_0;
    matmul_q8_0(
        std::slice::from_raw_parts(w as *const BlockQ8_0, n * nb),
        std::slice::from_raw_parts(a, m * k),
        std::slice::from_raw_parts_mut(c, m * n),
        m,
        n,
        k,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use blocks::{
        dot_fwb_q4x_f32_scalar, dot_q4k_f32_scalar, dot_q6k_f32_scalar, dot_q8_0_f32_scalar,
        f32_to_f16_scalar,
    };

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed
    }

    fn gen_f32(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| ((lcg(seed) >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0)
            .collect()
    }

    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y) as f64;
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        (num.sqrt() / (den.sqrt() + 1e-12)) as f32
    }

    #[test]
    fn test_q4k_and_fwb_q4x_accuracy() {
        let rows = 32;
        let cols = 1024;
        let nb = cols / QK_K;
        let mut seed = 42u64;
        let x = gen_f32(cols, &mut seed);

        let mut w_q4k = Vec::with_capacity(rows * nb);
        for _ in 0..rows * nb {
            let mut scales = [0u8; 12];
            for s in &mut scales {
                *s = (lcg(&mut seed) >> 56) as u8;
            }
            let mut qs = [0u8; 128];
            for q in &mut qs {
                *q = (lcg(&mut seed) >> 56) as u8;
            }
            w_q4k.push(BlockQ4K {
                d: f32_to_f16_scalar(0.05),
                dmin: f32_to_f16_scalar(0.02),
                scales,
                qs,
            });
        }

        let mut w_fwb = vec![
            BlockFwbQ4X {
                d: 0.0,
                dmin: 0.0,
                scales: [0; 8],
                mins: [0; 8],
                _pad: [0; 8],
                qs: [0; 128],
            };
            rows * nb
        ];
        repack_q4k_to_fwb_q4x(&w_q4k, &mut w_fwb);

        let mut y_ref = vec![0.0f32; rows];
        let mut y_ref_fwb = vec![0.0f32; rows];
        for r in 0..rows {
            y_ref[r] = dot_q4k_f32_scalar(&w_q4k[r * nb..(r + 1) * nb], &x);
            y_ref_fwb[r] = dot_fwb_q4x_f32_scalar(&w_fwb[r * nb..(r + 1) * nb], &x);
        }

        let mut y_q4k = vec![0.0f32; rows];
        let mut y_fwb = vec![0.0f32; rows];
        matvec_q4k(&w_q4k, &x, &mut y_q4k, rows, cols);
        matvec_fwb_q4x(&w_fwb, &x, &mut y_fwb, rows, cols);

        assert!(rel_err(&y_ref, &y_ref_fwb) < 1e-6);
        let e1 = rel_err(&y_q4k, &y_ref);
        let e2 = rel_err(&y_fwb, &y_ref);
        assert!(e1 < 0.015, "q4k rel_err too high: {}", e1);
        assert!(e2 < 0.015, "fwb_q4x rel_err too high: {}", e2);
    }

    #[test]
    fn test_q6k_accuracy() {
        let rows = 16;
        let cols = 1024;
        let nb = cols / QK_K;
        let mut seed = 1337u64;
        let x = gen_f32(cols, &mut seed);

        let mut w = Vec::with_capacity(rows * nb);
        for _ in 0..rows * nb {
            let mut ql = [0u8; 128];
            let mut qh = [0u8; 64];
            let mut scales = [0i8; 16];
            for v in &mut ql {
                *v = (lcg(&mut seed) >> 56) as u8;
            }
            for v in &mut qh {
                *v = (lcg(&mut seed) >> 56) as u8;
            }
            for v in &mut scales {
                *v = ((lcg(&mut seed) >> 56) as i8).clamp(-64, 63);
            }
            w.push(BlockQ6K {
                ql,
                qh,
                scales,
                d: f32_to_f16_scalar(0.03),
            });
        }

        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            y_ref[r] = dot_q6k_f32_scalar(&w[r * nb..(r + 1) * nb], &x);
        }
        let mut y_simd = vec![0.0f32; rows];
        matvec_q6k(&w, &x, &mut y_simd, rows, cols);

        let err = rel_err(&y_simd, &y_ref);
        assert!(err < 0.015, "q6k rel_err too high: {}", err);
    }

    #[test]
    fn test_q8_0_accuracy() {
        let rows = 32;
        let cols = 1024;
        let nb = cols / QK8_0;
        let mut seed = 999u64;
        let x = gen_f32(cols, &mut seed);

        let mut w = Vec::with_capacity(rows * nb);
        for _ in 0..rows * nb {
            let mut qs = [0i8; 32];
            for v in &mut qs {
                *v = ((lcg(&mut seed) >> 56) as i8).clamp(-127, 127);
            }
            w.push(BlockQ8_0 {
                d: f32_to_f16_scalar(0.04),
                qs,
            });
        }

        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            y_ref[r] = dot_q8_0_f32_scalar(&w[r * nb..(r + 1) * nb], &x);
        }
        let mut y_simd = vec![0.0f32; rows];
        matvec_q8_0(&w, &x, &mut y_simd, rows, cols);

        let err = rel_err(&y_simd, &y_ref);
        assert!(err < 0.015, "q8_0 rel_err too high: {}", err);
    }

    #[test]
    fn test_matmul_4x4_fwb_q4x() {
        let m = 7;
        let n = 19;
        let k = 512;
        let nb = k / QK_K;
        let mut seed = 2026u64;
        let a = gen_f32(m * k, &mut seed);

        let mut w = Vec::with_capacity(n * nb);
        for _ in 0..n * nb {
            let mut scales = [0u8; 8];
            let mut mins = [0u8; 8];
            let mut qs = [0u8; 128];
            for s in &mut scales {
                *s = ((lcg(&mut seed) >> 56) as u8) & 63;
            }
            for mv in &mut mins {
                *mv = ((lcg(&mut seed) >> 56) as u8) & 63;
            }
            for q in &mut qs {
                *q = (lcg(&mut seed) >> 56) as u8;
            }
            w.push(BlockFwbQ4X {
                d: 0.05,
                dmin: 0.02,
                scales,
                mins,
                _pad: [0; 8],
                qs,
            });
        }

        let mut c_ref = vec![0.0f32; m * n];
        for col in 0..m {
            for r in 0..n {
                c_ref[col * n + r] =
                    dot_fwb_q4x_f32_scalar(&w[r * nb..(r + 1) * nb], &a[col * k..(col + 1) * k]);
            }
        }
        let mut c_simd = vec![0.0f32; m * n];
        matmul_fwb_q4x(&w, &a, &mut c_simd, m, n, k);

        let err = rel_err(&c_simd, &c_ref);
        assert!(err < 0.015, "matmul_fwb_q4x rel_err too high: {}", err);
    }
}
