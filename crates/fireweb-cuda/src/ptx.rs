//! Hand-crafted CUDA PTX kernels targeting NVIDIA Ampere (`sm_86`, RTX 3050).
//!
//! Compiled at runtime by the NVIDIA driver (`cuModuleLoadDataEx`) directly to SASS,
//! requiring zero `nvcc` or external toolchain.

pub const PTX_KERNELS: &str = r#"
.version 7.5
.target sm_86
.address_size 64

// ============================================================================
// 1. Fused RMSNorm: out[i] = (x[i] * rsqrt(mean(x^2) + eps)) * weight[i]
//    Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry rmsnorm_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f32 p_eps
)
{
    .shared .f32 smem[8];
    .shared .align 16 .f32 s_x[4096];
    .reg .u64 %out, %x, %w, %addr, %ax, %aw, %ao;
    .reg .u32 %r_tid, %n, %nv4, %tc, %i, %j, %lane, %warp, %mask;
    .reg .u32 %sbase32, %saddr32, %off32;
    .reg .f32 %eps, %sum, %a, %b, %c, %d, %other, %inv_rms;
    .reg .f32 %x0, %x1, %x2, %x3, %w0, %w1, %w2, %w3;
    .reg .f32 %o0, %o1, %o2, %o3, %val, %wt, %fn;
    .reg .pred %p, %p_smem;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %w, [p_w];
    ld.param.u32 %n, [p_n];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %mask, 0xffffffff;
    mov.f32 %sum, 0.0;

    shr.u32 %nv4, %n, 2;          // full float4 count
    and.b32 %tc, %n, 3;           // scalar tail count (0..3)
    setp.le.u32 %p_smem, %n, 4096;
    mov.u32 %sbase32, s_x;

    // ---- pass 1: sum of squares over float4 chunks, stride 256 (+ stage x in SMEM if n<=4096) ----
    mov.u32 %j, %r_tid;
RMS4_SUM:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra RMS4_TAIL;
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %ax, %x, %addr;
    ld.global.nc.v4.f32 {%a, %b, %c, %d}, [%ax];
    @%p_smem shl.b32 %off32, %j, 4;
    @%p_smem add.u32 %saddr32, %sbase32, %off32;
    @%p_smem st.shared.v4.f32 [%saddr32], {%a, %b, %c, %d};
    fma.rn.f32 %sum, %a, %a, %sum;
    fma.rn.f32 %sum, %b, %b, %sum;
    fma.rn.f32 %sum, %c, %c, %sum;
    fma.rn.f32 %sum, %d, %d, %sum;
    add.u32 %j, %j, 256;
    bra RMS4_SUM;

RMS4_TAIL:
    setp.lt.u32 %p, %r_tid, %tc;
    @!%p bra RMS_REDUCE;
    shl.b32 %i, %nv4, 2;
    add.u32 %i, %i, %r_tid;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %ax, %x, %addr;
    ld.global.nc.f32 %a, [%ax];
    fma.rn.f32 %sum, %a, %a, %sum;

RMS_REDUCE:
    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    setp.eq.u32 %p, %lane, 0;
    @%p bra RMS_STORE_WARP;
    bra RMS_WAIT_WARPS;

RMS_STORE_WARP:
    mov.u32 %saddr32, smem;
    shl.b32 %off32, %warp, 2;
    add.u32 %saddr32, %saddr32, %off32;
    st.shared.f32 [%saddr32], %sum;

RMS_WAIT_WARPS:
    bar.sync 0;
    setp.lt.u32 %p, %r_tid, 32;
    @!%p bra RMS_WAIT_INV;
    mov.f32 %sum, 0.0;
    setp.lt.u32 %p, %r_tid, 8;
    @!%p bra RMS_WARP0_SHFL;
    mov.u32 %saddr32, smem;
    shl.b32 %off32, %r_tid, 2;
    add.u32 %saddr32, %saddr32, %off32;
    ld.shared.f32 %sum, [%saddr32];
RMS_WARP0_SHFL:
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra RMS_WAIT_INV;
    cvt.rn.f32.u32 %fn, %n;
    div.rn.f32 %val, %sum, %fn;
    add.f32 %val, %val, %eps;
    rsqrt.approx.f32 %inv_rms, %val;
    st.shared.f32 [smem], %inv_rms;

RMS_WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %inv_rms, [smem];

    mov.u32 %j, %r_tid;
    @!%p_smem bra RMS4_WRITE_GLOB;
RMS4_WRITE_SMEM:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra RMS4_WTAIL;
    shl.b32 %off32, %j, 4;
    add.u32 %saddr32, %sbase32, %off32;
    ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%saddr32];
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %aw, %w, %addr;
    add.u64 %ao, %out, %addr;
    ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%aw];
    mul.f32 %o0, %x0, %inv_rms;
    mul.f32 %o0, %o0, %w0;
    mul.f32 %o1, %x1, %inv_rms;
    mul.f32 %o1, %o1, %w1;
    mul.f32 %o2, %x2, %inv_rms;
    mul.f32 %o2, %o2, %w2;
    mul.f32 %o3, %x3, %inv_rms;
    mul.f32 %o3, %o3, %w3;
    st.global.cs.v4.f32 [%ao], {%o0, %o1, %o2, %o3};
    add.u32 %j, %j, 256;
    bra RMS4_WRITE_SMEM;

RMS4_WRITE_GLOB:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra RMS4_WTAIL;
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %ax, %x, %addr;
    add.u64 %aw, %w, %addr;
    add.u64 %ao, %out, %addr;
    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];
    ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%aw];
    mul.f32 %o0, %x0, %inv_rms;
    mul.f32 %o0, %o0, %w0;
    mul.f32 %o1, %x1, %inv_rms;
    mul.f32 %o1, %o1, %w1;
    mul.f32 %o2, %x2, %inv_rms;
    mul.f32 %o2, %o2, %w2;
    mul.f32 %o3, %x3, %inv_rms;
    mul.f32 %o3, %o3, %w3;
    st.global.cs.v4.f32 [%ao], {%o0, %o1, %o2, %o3};
    add.u32 %j, %j, 256;
    bra RMS4_WRITE_GLOB;

RMS4_WTAIL:
    setp.lt.u32 %p, %r_tid, %tc;
    @!%p bra RMS_DONE;
    shl.b32 %i, %nv4, 2;
    add.u32 %i, %i, %r_tid;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %ax, %x, %addr;
    add.u64 %aw, %w, %addr;
    add.u64 %ao, %out, %addr;
    ld.global.nc.f32 %val, [%ax];
    ld.global.nc.f32 %wt, [%aw];
    mul.f32 %val, %val, %inv_rms;
    mul.f32 %val, %val, %wt;
    st.global.cs.f32 [%ao], %val;

RMS_DONE:
    ret;
}

// ============================================================================
// 2. Rotary Position Embedding (RoPE) for Q and K heads
//    Grid: (n_q_heads + n_k_heads, 1, 1), Block: (head_dim / 2, 1, 1)
// ============================================================================
.visible .entry rope_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u32 p_nq,
    .param .u32 p_nk,
    .param .u32 p_head_dim,
    .param .u64 p_iop,
    .param .f32 p_theta
)
{
    .reg .u64 %q, %k, %base, %a0, %a1, %off, %iop;
    .reg .u32 %r_bid, %r_tid, %nq, %nk, %hd, %half, %pos, %hidx;
    .reg .f32 %theta, %ftid, %fhd, %fpos, %exp, %lgt, %freq, %angle, %c, %s, %x0, %x1, %y0, %y1;
    .reg .pred %is_q, %p_in;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %k, [p_k];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nk, [p_nk];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u64 %iop, [p_iop];
    ld.global.nc.u32 %pos, [%iop];
    ld.param.f32 %theta, [p_theta];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %half, %hd, 1;
    setp.lt.u32 %p_in, %r_tid, %half;
    @!%p_in bra ROPE_DONE;

    setp.lt.u32 %is_q, %r_bid, %nq;
    @%is_q bra ROPE_Q;
    sub.u32 %hidx, %r_bid, %nq;
    mov.u64 %base, %k;
    bra ROPE_CALC;
ROPE_Q:
    mov.u32 %hidx, %r_bid;
    mov.u64 %base, %q;

ROPE_CALC:
    mul.wide.u32 %off, %hidx, %hd;
    cvt.u64.u32 %a0, %r_tid;
    add.u64 %a0, %off, %a0;
    shl.b64 %a0, %a0, 2;
    add.u64 %a0, %base, %a0;
    cvt.u64.u32 %a1, %half;
    shl.b64 %a1, %a1, 2;
    add.u64 %a1, %a0, %a1;

    cvt.rn.f32.u32 %ftid, %r_tid;
    cvt.rn.f32.u32 %fhd, %hd;
    rcp.approx.f32 %fhd, %fhd;
    mul.f32 %fhd, %fhd, -2.0;
    mul.f32 %exp, %ftid, %fhd;
    lg2.approx.f32 %lgt, %theta;
    mul.f32 %exp, %exp, %lgt;
    ex2.approx.f32 %freq, %exp;
    cvt.rn.f32.u32 %fpos, %pos;
    mul.f32 %angle, %fpos, %freq;
    cos.approx.f32 %c, %angle;
    sin.approx.f32 %s, %angle;

    ld.global.f32 %x0, [%a0];
    ld.global.f32 %x1, [%a1];

    // y0 = x0 * c - x1 * s
    mul.f32 %y0, %x0, %c;
    neg.f32 %y1, %x1;
    fma.rn.f32 %y0, %y1, %s, %y0;

    // y1 = x0 * s + x1 * c
    mul.f32 %y1, %x0, %s;
    fma.rn.f32 %y1, %x1, %c, %y1;

    st.global.cs.f32 [%a0], %y0;
    st.global.cs.f32 [%a1], %y1;

ROPE_DONE:
    ret;
}

// ============================================================================
// 3. Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
//    Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry swiglu_f32(
    .param .u64 p_out,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_n
)
{
    .reg .u64 %out, %gate, %up, %off, %ag, %au, %ao;
    .reg .u32 %r_bid, %r_tid, %idx, %n, %nv, %tail0;
    .reg .f32 %g, %u, %ng, %e, %denom, %sig, %res;
    .reg .f32 %g0, %g1, %g2, %g3, %u0, %u1, %u2, %u3;
    .reg .f32 %r0, %r1, %r2, %r3;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %gate, [p_gate];
    ld.param.u64 %up, [p_up];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %nv, %n, 2;          // vec element count = floor(n/4)
    mad.lo.u32 %idx, %r_bid, 256, %r_tid;

    // ---- v4 fast path: 4 consecutive elements per thread ----
    setp.ge.u32 %p, %idx, %nv;
    @%p bra SWI_TAIL;
    mad.lo.u32 %idx, %idx, 4, 0;  // element index
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %ag, %gate, %off;
    add.u64 %au, %up, %off;
    add.u64 %ao, %out, %off;
    ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%ag];
    ld.global.nc.v4.f32 {%u0, %u1, %u2, %u3}, [%au];

    mov.f32 %g, %g0;
    neg.f32 %ng, %g;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %e, %ng;
    add.f32 %denom, %e, 1.0;
    rcp.approx.f32 %sig, %denom;
    mul.f32 %res, %g, %sig;
    mul.f32 %r0, %res, %u0;

    mov.f32 %g, %g1;
    neg.f32 %ng, %g;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %e, %ng;
    add.f32 %denom, %e, 1.0;
    rcp.approx.f32 %sig, %denom;
    mul.f32 %res, %g, %sig;
    mul.f32 %r1, %res, %u1;

    mov.f32 %g, %g2;
    neg.f32 %ng, %g;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %e, %ng;
    add.f32 %denom, %e, 1.0;
    rcp.approx.f32 %sig, %denom;
    mul.f32 %res, %g, %sig;
    mul.f32 %r2, %res, %u2;

    mov.f32 %g, %g3;
    neg.f32 %ng, %g;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %e, %ng;
    add.f32 %denom, %e, 1.0;
    rcp.approx.f32 %sig, %denom;
    mul.f32 %res, %g, %sig;
    mul.f32 %r3, %res, %u3;

    st.global.cs.v4.f32 [%ao], {%r0, %r1, %r2, %r3};

SWI_TAIL:
    // scalar tail: elements nv*4 .. n-1 handled by block 0, tid < n&3
    setp.ne.u32 %p, %r_bid, 0;
    @%p bra SWI_DONE;
    and.b32 %tail0, %n, 3;
    setp.ge.u32 %p, %r_tid, %tail0;
    @%p bra SWI_DONE;
    mad.lo.u32 %idx, %nv, 4, %r_tid;
    setp.ge.u32 %p, %idx, %n;
    @%p bra SWI_DONE;

    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %ag, %gate, %off;
    add.u64 %au, %up, %off;
    add.u64 %ao, %out, %off;

    ld.global.f32 %g, [%ag];
    ld.global.f32 %u, [%au];

    neg.f32 %ng, %g;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %e, %ng;
    add.f32 %denom, %e, 1.0;
    rcp.approx.f32 %sig, %denom;
    mul.f32 %res, %g, %sig;
    mul.f32 %res, %res, %u;
    st.global.cs.f32 [%ao], %res;

SWI_DONE:
    ret;
}

// ============================================================================
// 4. Vector Add: out[i] = a[i] + b[i]
// ============================================================================
.visible .entry vec_add_f32(
    .param .u64 p_out,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u32 p_n
)
{
    .reg .u64 %out, %a, %b, %off, %aa, %ab, %ao;
    .reg .u32 %r_bid, %r_tid, %idx, %n, %nv4, %tail0;
    .reg .f32 %va, %vb, %vr;
    .reg .f32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;
    .reg .f32 %r0, %r1, %r2, %r3;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %a, [p_a];
    ld.param.u64 %b, [p_b];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %nv4, %n, 2;          // full float4 count
    and.b32 %tail0, %n, 3;        // scalar tail count (0..3)
    mad.lo.u32 %idx, %r_bid, 256, %r_tid;

    // ---- v4 fast path: 4 consecutive elements per thread ----
    setp.ge.u32 %p, %idx, %nv4;
    @%p bra VADD_TAIL;
    mad.lo.u32 %idx, %idx, 4, 0;  // element index
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %aa, %a, %off;
    add.u64 %ab, %b, %off;
    add.u64 %ao, %out, %off;
    ld.global.nc.v4.f32 {%a0, %a1, %a2, %a3}, [%aa];
    ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%ab];
    add.f32 %r0, %a0, %b0;
    add.f32 %r1, %a1, %b1;
    add.f32 %r2, %a2, %b2;
    add.f32 %r3, %a3, %b3;
    st.global.v4.f32 [%ao], {%r0, %r1, %r2, %r3};

VADD_TAIL:
    // scalar tail: elements nv4*4 .. n-1 handled by block 0, tid < n&3
    setp.ne.u32 %p, %r_bid, 0;
    @%p bra ADD_DONE;
    setp.ge.u32 %p, %r_tid, %tail0;
    @%p bra ADD_DONE;
    mad.lo.u32 %idx, %nv4, 4, %r_tid;
    setp.ge.u32 %p, %idx, %n;
    @%p bra ADD_DONE;

    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %aa, %a, %off;
    add.u64 %ab, %b, %off;
    add.u64 %ao, %out, %off;
    ld.global.f32 %va, [%aa];
    ld.global.f32 %vb, [%ab];
    add.f32 %vr, %va, %vb;
    st.global.f32 [%ao], %vr;

ADD_DONE:
    ret;
}

// ============================================================================
// 5. Quantized Q4_0 GEMV (4 warps/block, 1 warp/row)
//    y[row] = dot(W_q4[row, :], x[:])
//    Q4_0 block = 18 bytes (2-byte f16 scale + 16 bytes packed nibbles)
//    Grid: ((rows + 3) / 4, 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry quant_gemv_q4_0(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_blocks
)
{
    .reg .u64 %y, %w, %x, %row_base, %blk_addr, %x_addr, %y_addr, %off;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %row, %rows, %n_blocks, %b, %i, %packed, %q0, %q1, %mask, %xi;
    .reg .f16 %scale_h;
    .reg .f32 %acc, %blk_sum, %scale, %fq0, %fq1, %x0, %x1, %other;
    .reg .pred %p;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_blocks, [p_n_blocks];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %row, %r_bid, 4, %warp;

    setp.lt.u32 %p, %row, %rows;
    @!%p bra Q4_DONE;

    mul.wide.u32 %off, %row, %n_blocks;
    mul.lo.u64 %off, %off, 18;
    add.u64 %row_base, %w, %off;

    mov.f32 %acc, 0.0;
    mov.u32 %b, %lane;

Q4_BLK_LOOP:
    setp.lt.u32 %p, %b, %n_blocks;
    @!%p bra Q4_REDUCE;

    mul.wide.u32 %off, %b, 18;
    add.u64 %blk_addr, %row_base, %off;
    ld.global.b16 %scale_h, [%blk_addr];
    cvt.f32.f16 %scale, %scale_h;

    shl.b32 %xi, %b, 5;
    cvt.u64.u32 %off, %xi;
    shl.b64 %off, %off, 2;
    add.u64 %x_addr, %x, %off;

    mov.f32 %blk_sum, 0.0;
    mov.u32 %i, 0;
Q4_INNER:
    setp.lt.u32 %p, %i, 16;
    @!%p bra Q4_INNER_END;

    cvt.u64.u32 %off, %i;
    add.u64 %off, %blk_addr, %off;
    add.u64 %off, %off, 2;
    ld.global.u16 %packed, [%off];

    // Byte 0 -> elem i (lo), elem i+16 (hi)
    and.b32 %q0, %packed, 0x0f;
    bfe.u32 %q1, %packed, 4, 4;
    cvt.rn.f32.u32 %fq0, %q0;
    cvt.rn.f32.u32 %fq1, %q1;
    sub.f32 %fq0, %fq0, 8.0;
    sub.f32 %fq1, %fq1, 8.0;

    cvt.u64.u32 %off, %i;
    shl.b64 %off, %off, 2;
    add.u64 %off, %x_addr, %off;
    ld.global.f32 %x0, [%off];
    ld.global.f32 %x1, [%off + 64];
    fma.rn.f32 %blk_sum, %fq0, %x0, %blk_sum;
    fma.rn.f32 %blk_sum, %fq1, %x1, %blk_sum;

    // Byte 1 -> elem i+1 (lo), elem i+17 (hi)
    bfe.u32 %q0, %packed, 8, 4;
    bfe.u32 %q1, %packed, 12, 4;
    cvt.rn.f32.u32 %fq0, %q0;
    cvt.rn.f32.u32 %fq1, %q1;
    sub.f32 %fq0, %fq0, 8.0;
    sub.f32 %fq1, %fq1, 8.0;

    ld.global.f32 %x0, [%off + 4];
    ld.global.f32 %x1, [%off + 68];
    fma.rn.f32 %blk_sum, %fq0, %x0, %blk_sum;
    fma.rn.f32 %blk_sum, %fq1, %x1, %blk_sum;

    add.u32 %i, %i, 2;
    bra Q4_INNER;

Q4_INNER_END:
    fma.rn.f32 %acc, %blk_sum, %scale, %acc;
    add.u32 %b, %b, 32;
    bra Q4_BLK_LOOP;

Q4_REDUCE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra Q4_DONE;
    cvt.u64.u32 %off, %row;
    shl.b64 %off, %off, 2;
    add.u64 %y_addr, %y, %off;
    st.global.f32 [%y_addr], %acc;

Q4_DONE:
    ret;
}

// ============================================================================
// 6. Quantized Q8_0 GEMV (4 warps/block, 1 warp/row)
//    Q8_0 block = 36 bytes (4-byte f32 scale + 32 i8 weights)
//    Grid: ((rows + 3) / 4, 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry quant_gemv_q8_0(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_blocks
)
{
    .reg .u64 %y, %w, %x, %row_base, %blk_addr, %x_addr, %y_addr, %off;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %row, %rows, %n_blocks, %b, %i, %packed, %mask, %xi;
    .reg .s32 %s0, %s1, %s2, %s3;
    .reg .f32 %acc, %blk_sum, %scale, %f0, %f1, %f2, %f3, %x0, %x1, %x2, %x3, %other;
    .reg .pred %p;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_blocks, [p_n_blocks];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %row, %r_bid, 4, %warp;

    setp.lt.u32 %p, %row, %rows;
    @!%p bra Q8_DONE;

    mul.wide.u32 %off, %row, %n_blocks;
    mul.lo.u64 %off, %off, 36;
    add.u64 %row_base, %w, %off;

    mov.f32 %acc, 0.0;
    mov.u32 %b, %lane;

Q8_BLK_LOOP:
    setp.lt.u32 %p, %b, %n_blocks;
    @!%p bra Q8_REDUCE;

    mul.wide.u32 %off, %b, 36;
    add.u64 %blk_addr, %row_base, %off;
    ld.global.f32 %scale, [%blk_addr];

    shl.b32 %xi, %b, 5;
    cvt.u64.u32 %off, %xi;
    shl.b64 %off, %off, 2;
    add.u64 %x_addr, %x, %off;

    mov.f32 %blk_sum, 0.0;
    mov.u32 %i, 0;
Q8_INNER:
    setp.lt.u32 %p, %i, 32;
    @!%p bra Q8_INNER_END;

    cvt.u64.u32 %off, %i;
    add.u64 %off, %blk_addr, %off;
    add.u64 %off, %off, 4;
    ld.global.u32 %packed, [%off];

    bfe.s32 %s0, %packed, 0, 8;
    bfe.s32 %s1, %packed, 8, 8;
    bfe.s32 %s2, %packed, 16, 8;
    bfe.s32 %s3, %packed, 24, 8;
    cvt.rn.f32.s32 %f0, %s0;
    cvt.rn.f32.s32 %f1, %s1;
    cvt.rn.f32.s32 %f2, %s2;
    cvt.rn.f32.s32 %f3, %s3;

    cvt.u64.u32 %off, %i;
    shl.b64 %off, %off, 2;
    add.u64 %off, %x_addr, %off;
    ld.global.f32 %x0, [%off];
    ld.global.f32 %x1, [%off + 4];
    ld.global.f32 %x2, [%off + 8];
    ld.global.f32 %x3, [%off + 12];

    fma.rn.f32 %blk_sum, %f0, %x0, %blk_sum;
    fma.rn.f32 %blk_sum, %f1, %x1, %blk_sum;
    fma.rn.f32 %blk_sum, %f2, %x2, %blk_sum;
    fma.rn.f32 %blk_sum, %f3, %x3, %blk_sum;

    add.u32 %i, %i, 4;
    bra Q8_INNER;

Q8_INNER_END:
    fma.rn.f32 %acc, %blk_sum, %scale, %acc;
    add.u32 %b, %b, 32;
    bra Q8_BLK_LOOP;

Q8_REDUCE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra Q8_DONE;
    cvt.u64.u32 %off, %row;
    shl.b64 %off, %off, 2;
    add.u64 %y_addr, %y, %off;
    st.global.f32 [%y_addr], %acc;

Q8_DONE:
    ret;
}

// ============================================================================
// 7. KV-Cache Write: copies K[kv_h, d] -> K_cache[kv_h, pos, d] (and V)
//    Grid: (n_kv_heads, 1, 1), Block: (head_dim, 1, 1)
// ============================================================================
.visible .entry kv_cache_write_f16(
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_max_seq,
    .param .u32 p_head_dim,
    .param .u64 p_iop
)
{
    .reg .u64 %kc, %vc, %k, %v, %src_off, %dst_off, %ak, %av, %akc, %avc, %iop;
    .reg .u32 %h, %d, %max_seq, %hd, %pos, %tmp;
    .reg .f32 %vk, %vv;
    .reg .b16 %hk, %hv;
    .reg .pred %p;

    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %v, [p_v];
    ld.param.u32 %max_seq, [p_max_seq];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u64 %iop, [p_iop];
    ld.global.u32 %pos, [%iop];

    // Context exhausted: never write past the KV cache allocation.
    setp.ge.u32 %p, %pos, %max_seq;
    @%p bra KVW_DONE;

    mov.u32 %h, %ctaid.x;
    mov.u32 %d, %tid.x;
    setp.lt.u32 %p, %d, %hd;
    @!%p bra KVW_DONE;

    mul.lo.u32 %tmp, %h, %hd;
    add.u32 %tmp, %tmp, %d;
    cvt.u64.u32 %src_off, %tmp;
    shl.b64 %src_off, %src_off, 2;

    mul.lo.u32 %tmp, %h, %max_seq;
    add.u32 %tmp, %tmp, %pos;
    mul.lo.u32 %tmp, %tmp, %hd;
    add.u32 %tmp, %tmp, %d;
    cvt.u64.u32 %dst_off, %tmp;
    shl.b64 %dst_off, %dst_off, 1;   // f16 cache: 2 bytes per element

    add.u64 %ak, %k, %src_off;
    add.u64 %av, %v, %src_off;
    add.u64 %akc, %kc, %dst_off;
    add.u64 %avc, %vc, %dst_off;

    ld.global.f32 %vk, [%ak];
    ld.global.f32 %vv, [%av];
    cvt.rn.f16.f32 %hk, %vk;
    cvt.rn.f16.f32 %hv, %vv;
    st.global.u16 [%akc], %hk;
    st.global.u16 [%avc], %hv;

KVW_DONE:
    ret;
}

// ============================================================================
// 8. Flash-style Online-Softmax GQA Attention (single-token decode)
//    1 block per Q head, 256 threads (8 warps). Supports head_dim <= 256, any seq_len.
//    Grid: (n_q_heads, 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry gqa_attention_f16(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_head_dim,
    .param .u32 p_max_seq,
    .param .u64 p_iop,
    .param .f32 p_inv_sqrt_d
)
{
    .shared .f32 s_q[256];
    .shared .f32 s_acc[256];
    .shared .f32 s_scores[64];
    .shared .f32 s_meta[4]; // [0]=running_max, [1]=running_sum, [2]=alpha
    .shared .f32 s_red[16]; // warp partials + broadcast slots for parallel softmax

    .reg .u64 %out, %q, %kc, %vc, %kv_base, %addr, %saddr, %sbase, %gaddr, %iop;
    .reg .u32 %r_tid, %warp, %lane, %qh, %kvh, %nq, %nkv, %hd, %max_seq, %seq_len;
    .reg .u32 %t_base, %tile_len, %j, %t, %d, %tmp, %mask;
    .reg .f32 %inv_sd, %dot, %vq, %vk, %vv, %other, %m_old, %m_tile, %m_new, %alpha;
    .reg .f32 %s_old, %s_tile, %s_new, %val, %acc, %p_val;
    .reg .b16 %hkv, %hvv;
    .reg .pred %p, %p2;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %q, [p_q];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u32 %max_seq, [p_max_seq];
    ld.param.u64 %iop, [p_iop];
    ld.global.u32 %seq_len, [%iop + 4];
    min.u32 %seq_len, %seq_len, %max_seq;
    ld.param.f32 %inv_sd, [p_inv_sqrt_d];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %qh, %ctaid.x;
    mov.u32 %mask, 0xffffffff;

    mul.lo.u32 %tmp, %qh, %nkv;
    div.u32 %kvh, %tmp, %nq;

    setp.lt.u32 %p, %r_tid, %hd;
    @!%p bra GQA_INIT_META;
    mul.lo.u32 %tmp, %qh, %hd;
    add.u32 %tmp, %tmp, %r_tid;
    cvt.u64.u32 %addr, %tmp;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %q, %addr;
    ld.global.f32 %vq, [%addr];

    cvt.u64.u32 %saddr, %r_tid;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_q;
    add.u64 %sbase, %sbase, %saddr;
    st.shared.f32 [%sbase], %vq;

    mov.f32 %val, 0.0;
    mov.u64 %sbase, s_acc;
    add.u64 %sbase, %sbase, %saddr;
    st.shared.f32 [%sbase], %val;

GQA_INIT_META:
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra GQA_SYNC0;
    mov.f32 %val, -1.0e30;
    st.shared.f32 [s_meta], %val;
    mov.f32 %val, 0.0;
    st.shared.f32 [s_meta + 4], %val;

GQA_SYNC0:
    bar.sync 0;

    mul.lo.u32 %tmp, %kvh, %max_seq;
    mul.lo.u32 %tmp, %tmp, %hd;
    cvt.u64.u32 %kv_base, %tmp;
    shl.b64 %kv_base, %kv_base, 1;   // f16 cache: 2 bytes per element

    mov.u32 %t_base, 0;
GQA_TILE_LOOP:
    setp.lt.u32 %p, %t_base, %seq_len;
    @!%p bra GQA_FINALIZE;

    sub.u32 %tile_len, %seq_len, %t_base;
    min.u32 %tile_len, %tile_len, 64;

    mov.u32 %j, %warp;
GQA_SCORE_LOOP:
    setp.lt.u32 %p, %j, %tile_len;
    @!%p bra GQA_SCORE_DONE;

    add.u32 %t, %t_base, %j;
    mul.wide.u32 %addr, %t, %hd;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %kc, %addr;
    add.u64 %addr, %addr, %kv_base;

    mov.f32 %dot, 0.0;
    mov.u32 %d, %lane;
GQA_DOT_LOOP:
    setp.lt.u32 %p2, %d, %hd;
    @!%p2 bra GQA_DOT_REDUCE;
    cvt.u64.u32 %saddr, %d;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_q;
    add.u64 %sbase, %sbase, %saddr;
    ld.shared.f32 %vq, [%sbase];

    cvt.u64.u32 %gaddr, %d;
    shl.b64 %gaddr, %gaddr, 1;      // f16 element offset = d*2 bytes
    add.u64 %gaddr, %addr, %gaddr;
    ld.global.u16 %hkv, [%gaddr];
    cvt.f32.f16 %vk, %hkv;
    fma.rn.f32 %dot, %vq, %vk, %dot;
    add.u32 %d, %d, 32;
    bra GQA_DOT_LOOP;

GQA_DOT_REDUCE:
    shfl.sync.bfly.b32 %other, %dot, 16, 31, %mask;
    add.f32 %dot, %dot, %other;
    shfl.sync.bfly.b32 %other, %dot, 8, 31, %mask;
    add.f32 %dot, %dot, %other;
    shfl.sync.bfly.b32 %other, %dot, 4, 31, %mask;
    add.f32 %dot, %dot, %other;
    shfl.sync.bfly.b32 %other, %dot, 2, 31, %mask;
    add.f32 %dot, %dot, %other;
    shfl.sync.bfly.b32 %other, %dot, 1, 31, %mask;
    add.f32 %dot, %dot, %other;

    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra GQA_SCORE_NEXT;
    mul.f32 %dot, %dot, %inv_sd;
    cvt.u64.u32 %saddr, %j;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_scores;
    add.u64 %sbase, %sbase, %saddr;
    st.shared.f32 [%sbase], %dot;

GQA_SCORE_NEXT:
    add.u32 %j, %j, 8;
    bra GQA_SCORE_LOOP;

GQA_SCORE_DONE:
    bar.sync 0;

    // ---- Parallel block max over s_scores[0..tile_len): all 256 threads ----
    mov.f32 %m_tile, -1.0e30;
    mov.u32 %j, %r_tid;
GQA_MAX_P_LOOP:
    setp.lt.u32 %p2, %j, %tile_len;
    @!%p2 bra GQA_MAX_P_DONE;
    cvt.u64.u32 %saddr, %j;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_scores;
    add.u64 %sbase, %sbase, %saddr;
    ld.shared.f32 %val, [%sbase];
    max.f32 %m_tile, %m_tile, %val;
    add.u32 %j, %j, 256;
    bra GQA_MAX_P_LOOP;

GQA_MAX_P_DONE:
    shfl.sync.bfly.b32 %other, %m_tile, 16, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 8, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 4, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 2, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 1, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra GQA_MAX_P_WAIT;
    cvt.u64.u32 %saddr, %warp;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_red;
    add.u64 %sbase, %sbase, %saddr;
    st.shared.f32 [%sbase], %m_tile;
GQA_MAX_P_WAIT:
    bar.sync 0;

    // Warp 0 reduces the 8 warp partials and broadcasts via s_red[8]
    mov.f32 %m_tile, -1.0e30;
    setp.lt.u32 %p, %r_tid, 8;
    @!%p bra GQA_MAX_BCAST;
    cvt.u64.u32 %saddr, %r_tid;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_red;
    add.u64 %sbase, %sbase, %saddr;
    ld.shared.f32 %val, [%sbase];
    max.f32 %m_tile, %m_tile, %val;
GQA_MAX_BCAST:
    shfl.sync.bfly.b32 %other, %m_tile, 16, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 8, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 4, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 2, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 1, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;

    setp.eq.u32 %p, %warp, 0;
    @!%p bra GQA_MAX_RDY;
    setp.ne.u32 %p, %lane, 0;
    @%p bra GQA_MAX_RDY;
    st.shared.f32 [s_red + 32], %m_tile;
GQA_MAX_RDY:
    bar.sync 0;
    ld.shared.f32 %m_tile, [s_red + 32];

    // Online-softmax combine (all threads compute identically)
    ld.shared.f32 %m_old, [s_meta];
    max.f32 %m_new, %m_old, %m_tile;
    sub.f32 %val, %m_old, %m_new;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %alpha, %val;

    // ---- Parallel exp + writeback of probabilities + partial sums ----
    mov.f32 %s_tile, 0.0;
    mov.u32 %j, %r_tid;
GQA_EXP_P_LOOP:
    setp.lt.u32 %p2, %j, %tile_len;
    @!%p2 bra GQA_EXP_P_DONE;
    cvt.u64.u32 %saddr, %j;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_scores;
    add.u64 %sbase, %sbase, %saddr;
    ld.shared.f32 %val, [%sbase];
    sub.f32 %val, %val, %m_new;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %p_val, %val;
    st.shared.f32 [%sbase], %p_val;
    add.f32 %s_tile, %s_tile, %p_val;
    add.u32 %j, %j, 256;
    bra GQA_EXP_P_LOOP;

GQA_EXP_P_DONE:
    shfl.sync.bfly.b32 %other, %s_tile, 16, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;
    shfl.sync.bfly.b32 %other, %s_tile, 8, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;
    shfl.sync.bfly.b32 %other, %s_tile, 4, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;
    shfl.sync.bfly.b32 %other, %s_tile, 2, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;
    shfl.sync.bfly.b32 %other, %s_tile, 1, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra GQA_EXP_P_WAIT;
    cvt.u64.u32 %saddr, %warp;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_red;
    add.u64 %sbase, %sbase, %saddr;
    st.shared.f32 [%sbase], %s_tile;
GQA_EXP_P_WAIT:
    bar.sync 0;

    // Warp 0 reduces partial sums and broadcasts via s_red[8]
    mov.f32 %s_tile, 0.0;
    setp.lt.u32 %p, %r_tid, 8;
    @!%p bra GQA_SUM_BCAST;
    cvt.u64.u32 %saddr, %r_tid;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_red;
    add.u64 %sbase, %sbase, %saddr;
    ld.shared.f32 %val, [%sbase];
    add.f32 %s_tile, %s_tile, %val;
GQA_SUM_BCAST:
    shfl.sync.bfly.b32 %other, %s_tile, 16, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;
    shfl.sync.bfly.b32 %other, %s_tile, 8, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;
    shfl.sync.bfly.b32 %other, %s_tile, 4, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;
    shfl.sync.bfly.b32 %other, %s_tile, 2, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;
    shfl.sync.bfly.b32 %other, %s_tile, 1, 31, %mask;
    add.f32 %s_tile, %s_tile, %other;

    setp.eq.u32 %p, %warp, 0;
    @!%p bra GQA_SUM_RDY;
    setp.ne.u32 %p, %lane, 0;
    @%p bra GQA_SUM_RDY;
    st.shared.f32 [s_red + 32], %s_tile;
GQA_SUM_RDY:
    bar.sync 0;

    // Thread 0 commits running max/sum/alpha to shared meta
    setp.ne.u32 %p, %r_tid, 0;
    @%p bra GQA_WAIT_SOFTMAX;
    ld.shared.f32 %s_tile, [s_red + 32];
    ld.shared.f32 %s_old, [s_meta + 4];
    mul.f32 %s_new, %s_old, %alpha;
    add.f32 %s_new, %s_new, %s_tile;
    st.shared.f32 [s_meta], %m_new;
    st.shared.f32 [s_meta + 4], %s_new;
    st.shared.f32 [s_meta + 8], %alpha;

GQA_WAIT_SOFTMAX:
    bar.sync 0;

    setp.lt.u32 %p, %r_tid, %hd;
    @!%p bra GQA_NEXT_TILE;

    ld.shared.f32 %alpha, [s_meta + 8];
    cvt.u64.u32 %saddr, %r_tid;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_acc;
    add.u64 %sbase, %sbase, %saddr;
    ld.shared.f32 %acc, [%sbase];
    mul.f32 %acc, %acc, %alpha;

    mov.u32 %j, 0;
GQA_V_LOOP:
    setp.lt.u32 %p2, %j, %tile_len;
    @!%p2 bra GQA_V_DONE;
    cvt.u64.u32 %saddr, %j;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_scores;
    add.u64 %sbase, %sbase, %saddr;
    ld.shared.f32 %p_val, [%sbase];

    add.u32 %t, %t_base, %j;
    mul.wide.u32 %addr, %t, %hd;
    cvt.u64.u32 %saddr, %r_tid;
    add.u64 %addr, %addr, %saddr;
    shl.b64 %addr, %addr, 1;        // f16 byte offset
    add.u64 %addr, %vc, %addr;
    add.u64 %addr, %addr, %kv_base;
    ld.global.u16 %hvv, [%addr];
    cvt.f32.f16 %vv, %hvv;

    fma.rn.f32 %acc, %p_val, %vv, %acc;
    add.u32 %j, %j, 1;
    bra GQA_V_LOOP;

GQA_V_DONE:
    cvt.u64.u32 %saddr, %r_tid;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_acc;
    add.u64 %sbase, %sbase, %saddr;
    st.shared.f32 [%sbase], %acc;

GQA_NEXT_TILE:
    bar.sync 0;
    add.u32 %t_base, %t_base, 64;
    bra GQA_TILE_LOOP;

GQA_FINALIZE:
    setp.lt.u32 %p, %r_tid, %hd;
    @!%p bra GQA_DONE;
    ld.shared.f32 %s_new, [s_meta + 4];
    rcp.rn.f32 %val, %s_new;
    cvt.u64.u32 %saddr, %r_tid;
    shl.b64 %saddr, %saddr, 2;
    mov.u64 %sbase, s_acc;
    add.u64 %sbase, %sbase, %saddr;
    ld.shared.f32 %acc, [%sbase];
    mul.f32 %acc, %acc, %val;

    mul.lo.u32 %tmp, %qh, %hd;
    add.u32 %tmp, %tmp, %r_tid;
    cvt.u64.u32 %addr, %tmp;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %out, %addr;
    st.global.f32 [%addr], %acc;

GQA_DONE:
    ret;
}

// ============================================================================
// 9. MoE Top-K Softmax Router (1 block, 1 thread for small n_experts <= 64)
// ============================================================================
.visible .entry moe_topk_softmax_f32(
    .param .u64 p_indices,
    .param .u64 p_weights,
    .param .u64 p_logits,
    .param .u32 p_n_experts,
    .param .u32 p_top_k
)
{
    .shared .f32 s_probs[256];
    .reg .u64 %indices, %weights, %logits, %addr, %ai, %aw;
    .reg .u32 %r_tid, %n_exp, %topk, %i, %k, %best_i, %sbase32, %saddr32, %soff32;
    .reg .f32 %max_v, %val, %sum, %best_v, %inv_sum;
    .reg .pred %p, %p2;

    mov.u32 %r_tid, %tid.x;
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra MOE_DONE;

    ld.param.u64 %indices, [p_indices];
    ld.param.u64 %weights, [p_weights];
    ld.param.u64 %logits, [p_logits];
    ld.param.u32 %n_exp, [p_n_experts];
    ld.param.u32 %topk, [p_top_k];
    mov.u32 %sbase32, s_probs;

    mov.f32 %max_v, -1.0e30;
    mov.u32 %i, 0;
MOE_MAX:
    setp.lt.u32 %p, %i, %n_exp;
    @!%p bra MOE_EXP;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %logits, %addr;
    ld.global.f32 %val, [%addr];
    max.f32 %max_v, %max_v, %val;
    add.u32 %i, %i, 1;
    bra MOE_MAX;

MOE_EXP:
    mov.f32 %sum, 0.0;
    mov.u32 %i, 0;
MOE_EXP_LOOP:
    setp.lt.u32 %p, %i, %n_exp;
    @!%p bra MOE_NORM;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %logits, %addr;
    ld.global.f32 %val, [%addr];
    sub.f32 %val, %val, %max_v;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %val, %val;
    shl.b32 %soff32, %i, 2;
    add.u32 %saddr32, %sbase32, %soff32;
    st.shared.f32 [%saddr32], %val;
    add.f32 %sum, %sum, %val;
    add.u32 %i, %i, 1;
    bra MOE_EXP_LOOP;

MOE_NORM:
    rcp.approx.f32 %inv_sum, %sum;
    mov.u32 %i, 0;
MOE_NORM_LOOP:
    setp.lt.u32 %p, %i, %n_exp;
    @!%p bra MOE_TOPK;
    shl.b32 %soff32, %i, 2;
    add.u32 %saddr32, %sbase32, %soff32;
    ld.shared.f32 %val, [%saddr32];
    mul.f32 %val, %val, %inv_sum;
    st.shared.f32 [%saddr32], %val;
    add.u32 %i, %i, 1;
    bra MOE_NORM_LOOP;

MOE_TOPK:
    mov.f32 %sum, 0.0;
    mov.u32 %k, 0;
MOE_TOPK_LOOP:
    setp.lt.u32 %p, %k, %topk;
    @!%p bra MOE_RENORM;

    mov.f32 %best_v, -1.0;
    mov.u32 %best_i, 0;
    mov.u32 %i, 0;
MOE_ARGMAX:
    setp.lt.u32 %p2, %i, %n_exp;
    @!%p2 bra MOE_ARGMAX_DONE;
    shl.b32 %soff32, %i, 2;
    add.u32 %saddr32, %sbase32, %soff32;
    ld.shared.f32 %val, [%saddr32];
    setp.gt.f32 %p2, %val, %best_v;
    @%p2 mov.f32 %best_v, %val;
    @%p2 mov.u32 %best_i, %i;
    add.u32 %i, %i, 1;
    bra MOE_ARGMAX;

MOE_ARGMAX_DONE:
    shl.b32 %soff32, %best_i, 2;
    add.u32 %saddr32, %sbase32, %soff32;
    mov.f32 %val, -2.0;
    st.shared.f32 [%saddr32], %val;

    cvt.u64.u32 %addr, %k;
    shl.b64 %addr, %addr, 2;
    add.u64 %ai, %indices, %addr;
    add.u64 %aw, %weights, %addr;
    st.global.u32 [%ai], %best_i;
    st.global.f32 [%aw], %best_v;
    add.f32 %sum, %sum, %best_v;

    add.u32 %k, %k, 1;
    bra MOE_TOPK_LOOP;

MOE_RENORM:
    rcp.approx.f32 %inv_sum, %sum;
    mov.u32 %k, 0;
MOE_RENORM_LOOP:
    setp.lt.u32 %p, %k, %topk;
    @!%p bra MOE_DONE;
    cvt.u64.u32 %addr, %k;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %weights, %addr;
    ld.global.f32 %val, [%addr];
    mul.f32 %val, %val, %inv_sum;
    st.global.f32 [%addr], %val;
    add.u32 %k, %k, 1;
    bra MOE_RENORM_LOOP;

MOE_DONE:
    ret;
}

// ============================================================================
// 10. Weighted Accumulate: out[i] += weight * src[i]
// ============================================================================
.visible .entry weighted_add_f32(
    .param .u64 p_out,
    .param .u64 p_src,
    .param .f32 p_weight,
    .param .u32 p_n
)
{
    .reg .u64 %out, %src, %off, %ao, %as;
    .reg .u32 %r_bid, %r_tid, %idx, %n, %nv4, %tail0;
    .reg .f32 %w, %vo, %vs;
    .reg .f32 %o0, %o1, %o2, %o3, %s0, %s1, %s2, %s3;
    .reg .f32 %r0, %r1, %r2, %r3;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %src, [p_src];
    ld.param.f32 %w, [p_weight];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %nv4, %n, 2;          // full float4 count
    and.b32 %tail0, %n, 3;        // scalar tail count (0..3)
    mad.lo.u32 %idx, %r_bid, 256, %r_tid;

    // ---- v4 fast path: out[i..i+3] += w * src[i..i+3] (in-place safe) ----
    setp.ge.u32 %p, %idx, %nv4;
    @%p bra WA_TAIL;
    mad.lo.u32 %idx, %idx, 4, 0;  // element index
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %ao, %out, %off;
    add.u64 %as, %src, %off;
    ld.global.nc.v4.f32 {%o0, %o1, %o2, %o3}, [%ao];
    ld.global.nc.v4.f32 {%s0, %s1, %s2, %s3}, [%as];
    fma.rn.f32 %r0, %w, %s0, %o0;
    fma.rn.f32 %r1, %w, %s1, %o1;
    fma.rn.f32 %r2, %w, %s2, %o2;
    fma.rn.f32 %r3, %w, %s3, %o3;
    st.global.v4.f32 [%ao], {%r0, %r1, %r2, %r3};

WA_TAIL:
    // scalar tail: elements nv4*4 .. n-1 handled by block 0, tid < n&3
    setp.ne.u32 %p, %r_bid, 0;
    @%p bra WA_DONE;
    setp.ge.u32 %p, %r_tid, %tail0;
    @%p bra WA_DONE;
    mad.lo.u32 %idx, %nv4, 4, %r_tid;
    setp.ge.u32 %p, %idx, %n;
    @%p bra WA_DONE;

    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %ao, %out, %off;
    add.u64 %as, %src, %off;
    ld.global.f32 %vo, [%ao];
    ld.global.f32 %vs, [%as];
    fma.rn.f32 %vo, %w, %vs, %vo;
    st.global.f32 [%ao], %vo;

WA_DONE:
    ret;
}
// ============================================================================
// 11. FireWeb (.fwb) GPU-Coalesced Q4 Superblock GEMV (4 warps/block, 1 warp/row)
//     Superblock = 256 weights = 144 bytes (16B scales + 128B coalesced u32x32)
//     All 32 warp lanes issue ONE coalesced 128-byte ld.global.u32 + v4.f32 loads!
//     Grid: ((rows + 3) / 4, 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry quant_gemv_q4_fwb(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_super
)
{
    .reg .u64 %y, %w, %x, %row_base, %blk_addr, %x_addr, %y_addr, %off, %naddr;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %row, %rows, %n_super, %s, %sn, %packed, %pn, %q, %mask, %xi, %sb;
    .reg .f16 %scale_h;
    .reg .f32 %acc, %blk_sum, %scale, %scln, %scale_lane, %scl_lane_n, %fq, %x0, %x1, %x2, %x3, %other;
    .reg .pred %p, %p2, %p3;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %row, %r_bid, 4, %warp;

    setp.lt.u32 %p, %row, %rows;
    @!%p bra FWB_DONE;

    mul.wide.u32 %off, %row, %n_super;
    mul.lo.u64 %off, %off, 144;
    add.u64 %row_base, %w, %off;

    mov.u32 %mask, 0xffffffff;
    shr.u32 %sb, %lane, 2; // sub-block index 0..7
    mov.f32 %acc, 0.0;
    mov.u32 %s, 0;

    // ---- prologue: issue weight loads for superblock s = 0 ----
    mul.wide.u32 %off, %s, 144;
    add.u64 %blk_addr, %row_base, %off;
    cvt.u64.u32 %off, %lane;
    shl.b64 %off, %off, 2;
    add.u64 %off, %blk_addr, %off;
    add.u64 %off, %off, 16;
    ld.global.u32 %packed, [%off];
    mov.f32 %scale_lane, 0.0;
    setp.lt.u32 %p, %lane, 8;
    @!%p bra FWB_P0_NS;
    cvt.u64.u32 %off, %lane;
    shl.b64 %off, %off, 1;
    add.u64 %off, %blk_addr, %off;
    ld.global.b16 %scale_h, [%off];
    cvt.f32.f16 %scale_lane, %scale_h;
FWB_P0_NS:
    shfl.sync.idx.b32 %scale, %scale_lane, %sb, 31, %mask;

FWB_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @!%p bra FWB_BODY;
    bra FWB_REDUCE;
FWB_BODY:

    // ---- prefetch superblock s+1 (uniform across warp) ----
    add.u32 %sn, %s, 1;
    setp.lt.u32 %p3, %sn, %n_super;
    @!%p3 bra FWB_NO_PF;
    mul.wide.u32 %off, %sn, 144;
    add.u64 %naddr, %row_base, %off;
    cvt.u64.u32 %off, %lane;
    shl.b64 %off, %off, 2;
    add.u64 %off, %naddr, %off;
    add.u64 %off, %off, 16;
    ld.global.u32 %pn, [%off];
    mov.f32 %scl_lane_n, 0.0;
    setp.lt.u32 %p3, %lane, 8;
    @!%p3 bra FWB_PF_NS;
    cvt.u64.u32 %off, %lane;
    shl.b64 %off, %off, 1;
    add.u64 %off, %naddr, %off;
    ld.global.b16 %scale_h, [%off];
    cvt.f32.f16 %scl_lane_n, %scale_h;
FWB_PF_NS:
    shfl.sync.idx.b32 %scln, %scl_lane_n, %sb, 31, %mask;
FWB_NO_PF:

    // x_addr = x + (s * 256 + lane * 8) * 4
    shl.b32 %xi, %s, 8;
    mad.lo.u32 %xi, %lane, 8, %xi;
    cvt.u64.u32 %off, %xi;
    shl.b64 %off, %off, 2;
    add.u64 %x_addr, %x, %off;

    // First 4 weights (v4.f32 coalesced load)
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr];
    mov.f32 %blk_sum, 0.0;

    and.b32 %q, %packed, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk_sum, %fq, %x0, %blk_sum;

    bfe.u32 %q, %packed, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk_sum, %fq, %x1, %blk_sum;

    bfe.u32 %q, %packed, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk_sum, %fq, %x2, %blk_sum;

    bfe.u32 %q, %packed, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk_sum, %fq, %x3, %blk_sum;

    // Next 4 weights (v4.f32 coalesced load)
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr + 16];

    bfe.u32 %q, %packed, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk_sum, %fq, %x0, %blk_sum;

    bfe.u32 %q, %packed, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk_sum, %fq, %x1, %blk_sum;

    bfe.u32 %q, %packed, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk_sum, %fq, %x2, %blk_sum;

    bfe.u32 %q, %packed, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk_sum, %fq, %x3, %blk_sum;

    fma.rn.f32 %acc, %blk_sum, %scale, %acc;
    add.u32 %s, %s, 1;
    mov.u32 %packed, %pn;
    mov.f32 %scale, %scln;
    bra FWB_LOOP;

FWB_REDUCE:
    shfl.sync.bfly.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWB_DONE;
    cvt.u64.u32 %off, %row;
    shl.b64 %off, %off, 2;
    add.u64 %y_addr, %y, %off;
    st.global.f32 [%y_addr], %acc;

FWB_DONE:
    ret;
}


// ============================================================================
// 11b. Q4_FWB GEMV multi-row: 4 rows per warp.
//     Warp covers rows [wg*4, wg*4+4). Per superblock each lane issues 4
//     coalesced u32 weight loads (one per row) -> 4x128B in flight per warp,
//     while x is loaded ONCE (v1's 8-line pattern) and shared by all rows.
//     Scales: one cooperative b16 load per lane (lane -> row l>>3, sub l&7)
//     plus 4 shfl broadcasts. Grid: (ceil(rows/16),1,1), Block: (128,1,1)
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mr(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_super
)
{
    .reg .u64 %y, %w, %x, %rb0, %rb1, %rb2, %rb3, %a0, %a1, %a2, %a3;
    .reg .u64 %x_addr, %y_addr, %off, %saddr, %rs64, %s144, %laneoff, %t64, %off32u;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %s;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3, %q, %sb, %xi, %suboff;
    .reg .u32 %off32, %mask;
    .reg .f16 %scale_h;
    .reg .f32 %scal, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3;
    .reg .f32 %blk, %fq, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %other;
    .reg .pred %p, %pv0, %pv1, %pv2, %pv3;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    mad.lo.u32 %row0, %wg, 4, 0;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra FWBMR_DONE;

    // row_stride_bytes = n_super * 144 (u64)
    mul.wide.u32 %rs64, %n_super, 144;
    // row bases: rb_r = w + (row0 + r) * rs64
    mov.u32 %off32, %row0;
    cvt.u64.u32 %t64, %off32;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %t64, %off32;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb1, %w, %off;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %t64, %off32;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb2, %w, %off;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %t64, %off32;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb3, %w, %off;

    // validity preds (warp-uniform)
    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    // lane-derived constants
    shr.u32 %sb, %lane, 2;          // sub-block group 0..7
    and.b32 %suboff, %lane, 7;      // scale-load sub index 0..7
    shl.b32 %suboff, %suboff, 1;    // *2 bytes for b16
    cvt.u64.u32 %laneoff, %lane;
    shl.b64 %laneoff, %laneoff, 2;  // lane*4 bytes for packed u32
    mov.u64 %s144, 0;
    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;

    // row index used by cooperative scale load: wg*4 + (lane>>3)
    shr.u32 %row_s, %lane, 3;
    add.u32 %row_s, %row_s, %row0;

FWBMR_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra FWBMR_REDUCE;

    // ---- packed weight loads: 4 rows, each fully coalesced 128B ----
    add.u64 %a0, %rb0, %s144;
    add.u64 %a0, %a0, %laneoff;
    add.u64 %a0, %a0, 16;
    @%pv0 ld.global.cg.u32 %pk0, [%a0];

    add.u64 %a1, %rb1, %s144;
    add.u64 %a1, %a1, %laneoff;
    add.u64 %a1, %a1, 16;
    @%pv1 ld.global.cg.u32 %pk1, [%a1];

    add.u64 %a2, %rb2, %s144;
    add.u64 %a2, %a2, %laneoff;
    add.u64 %a2, %a2, 16;
    @%pv2 ld.global.cg.u32 %pk2, [%a2];

    add.u64 %a3, %rb3, %s144;
    add.u64 %a3, %a3, %laneoff;
    add.u64 %a3, %a3, 16;
    @%pv3 ld.global.cg.u32 %pk3, [%a3];

    // ---- cooperative scale load: lane -> (row_s=row0+lane>>3, sub=lane&7) ----
    cvt.u64.u32 %t64, %row_s;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %saddr, %w, %off;
    add.u64 %saddr, %saddr, %s144;
    cvt.u64.u32 %off32u, %suboff;
    add.u64 %saddr, %saddr, %off32u;
    setp.lt.u32 %p, %row_s, %rows;
    mov.f32 %scal, 0.0;
    @%p ld.global.cg.b16 %scale_h, [%saddr];
    @%p cvt.f32.f16 %scal, %scale_h;

    // broadcast scale for each row: src lane = row_r_group*8 + sb
    mov.u32 %mask, 0xffffffff;
    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    // ---- x loads (shared by all 4 rows): xi = s*256 + lane*8 ----
    shl.b32 %xi, %s, 8;
    mad.lo.u32 %xi, %lane, 8, %xi;
    cvt.u64.u32 %off32u, %xi;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %x_addr, %x, %off32u;
    ld.global.nc.L2::128B.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr];
    ld.global.nc.L2::128B.v4.f32 {%x4, %x5, %x6, %x7}, [%x_addr + 16];

    // ================= row 0 unpack =================
    @!%pv0 bra FWBMR_R1;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk0, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    fma.rn.f32 %acc0, %blk, %sc0, %acc0;
FWBMR_R1:
    // ================= row 1 unpack =================
    @!%pv1 bra FWBMR_R2;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk1, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    fma.rn.f32 %acc1, %blk, %sc1, %acc1;
FWBMR_R2:
    // ================= row 2 unpack =================
    @!%pv2 bra FWBMR_R3;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk2, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk2, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk2, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk2, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk2, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk2, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk2, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk2, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    fma.rn.f32 %acc2, %blk, %sc2, %acc2;
FWBMR_R3:
    // ================= row 3 unpack =================
    @!%pv3 bra FWBMR_NEXT;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk3, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk3, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk3, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk3, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk3, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk3, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk3, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk3, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    sub.f32 %fq, %fq, 8.0;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    fma.rn.f32 %acc3, %blk, %sc3, %acc3;
FWBMR_NEXT:
    add.u32 %s, %s, 1;
    add.u64 %s144, %s144, 144;
    bra FWBMR_LOOP;

FWBMR_REDUCE:
    mov.u32 %mask, 0xffffffff;
    // row 0
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMR_R1D;
    @!%pv0 bra FWBMR_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    st.global.f32 [%y_addr], %acc0;
FWBMR_R1D:
    // row 1
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMR_R2D;
    @!%pv1 bra FWBMR_R2D;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    st.global.f32 [%y_addr], %acc1;
FWBMR_R2D:
    // row 2
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMR_R3D;
    @!%pv2 bra FWBMR_R3D;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    st.global.f32 [%y_addr], %acc2;
FWBMR_R3D:
    // row 3
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMR_DONE;
    @!%pv3 bra FWBMR_DONE;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    st.global.f32 [%y_addr], %acc3;

FWBMR_DONE:
    ret;
}

// ============================================================================
// 11c. Q4_FWB GEMV warp-packed layout (mrp).
//     Weights repacked at load: per warp-group of 4 rows and per superblock,
//     512B lane-major packed nibbles ([32x16B]: lane l's chunk = rows 0..3 u32s)
//     + 4x16B scales = 576B contiguous -> each warp issues ONE 512B
//     ld.global.v4.u32 + 64B scale burst per superblock.
//     Grid/Block identical to mr: (ceil(rows/16),1,1), (128,1,1)
// ============================================================================
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mrp(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_res
)
{
    .reg .u64 %y, %w, %x, %res, %rb0, %a0, %saddr, %x_addr, %y_addr, %off, %rs64, %t64, %off32u;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %s;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3;
    .reg .u32 %pk0n, %pk1n, %pk2n, %pk3n;
    .reg .u32 %pk0nn, %pk1nn, %pk2nn, %pk3nn;
    .reg .u32 %pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn;
    .reg .u32 %q, %sb, %suboff, %off32, %mask;
    .reg .f16 %scale_h, %scale_hn, %scale_hnn;
    .reg .f32 %scal, %scaln, %scalnn, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3;
    .reg .f32 %blk, %fq, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %other;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3, %pn;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %res, [p_res];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    mad.lo.u32 %row0, %wg, 4, 0;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra FWBMRP_DONE;

    // group base: rb0 = w + wg * (n_pairs * 1152), n_pairs = ceil(n_super/2)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;

    // validity preds (warp-uniform)
    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    // lane-derived invariants & running pointers
    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %rb0, %t64;

    shl.b32 %q, %lane, 3;
    cvt.u64.u32 %t64, %q;
    shl.b64 %t64, %t64, 2;
    add.u64 %x_addr, %x, %t64;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.u32 %mask, 0xffffffff;

    // Prime iteration-0..2 weight/scale loads (depth-3 pipeline) so three
    // superblocks of DRAM traffic are in flight.
    // Pair-packed: a0/saddr advance by a virtual 576 per s; packed addr for
    // superblock t is a0_t - (t&1)*64, scale addr is saddr_t + 512 - (t&1)*512.
    setp.lt.u32 %pn, %s, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%a0];
    @%pn ld.global.cs.b16 %scale_h, [%saddr + 512];
    mov.f32 %scal, 0.0;
    @%ps cvt.f32.f16 %scal, %scale_h;

    add.u32 %off32, %s, 1;
    setp.lt.u32 %pn, %off32, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0n, %pk1n, %pk2n, %pk3n}, [%a0 + 512];
    @%pn ld.global.cs.b16 %scale_hn, [%saddr + 576];
    mov.f32 %scaln, 0.0;
    @%ps cvt.f32.f16 %scaln, %scale_hn;

    add.u32 %off32, %s, 2;
    setp.lt.u32 %pn, %off32, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0nn, %pk1nn, %pk2nn, %pk3nn}, [%a0 + 1152];
    @%pn ld.global.cs.b16 %scale_hnn, [%saddr + 1664];
    mov.f32 %scalnn, 0.0;
    @%ps cvt.f32.f16 %scalnn, %scale_hnn;

FWBMRP_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra FWBMRP_REDUCE;

    // Software prefetch depth-3: issue superblock s+3's weights + scale now.
    add.u32 %off32, %s, 3;
    setp.lt.u32 %pn, %off32, %n_super;
    and.b32 %off32, %off32, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %a0, 1728;
    sub.u64 %off, %off, %t64;
    @%pn ld.global.cs.v4.u32 {%pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 2240;
    sub.u64 %off, %off, %t64;
    @%pn ld.global.cs.b16 %scale_hnn, [%off];

    ld.global.nc.L2::128B.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr];
    ld.global.nc.L2::128B.v4.f32 {%x4, %x5, %x6, %x7}, [%x_addr + 16];

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    // balanced-tree sum_x: m8 = -8 * sum(x0..x7)
    add.f32 %scal, %x0, %x1;
    add.f32 %blk, %x2, %x3;
    add.f32 %fq, %x4, %x5;
    add.f32 %other, %x6, %x7;
    add.f32 %scal, %scal, %blk;
    add.f32 %fq, %fq, %other;
    add.f32 %scal, %scal, %fq;
    mul.f32 %other, %scal, -8.0;

    // ================= row 0 unpack =================
    @!%pv0 bra FWBMRP_R1;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk0, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc0, %fq, %sc0, %acc0;
FWBMRP_R1:
    // ================= row 1 unpack =================
    @!%pv1 bra FWBMRP_R2;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk1, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc1, %fq, %sc1, %acc1;
FWBMRP_R2:
    // ================= row 2 unpack =================
    @!%pv2 bra FWBMRP_R3;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk2, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk2, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk2, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk2, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk2, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk2, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk2, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk2, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc2, %fq, %sc2, %acc2;
FWBMRP_R3:
    // ================= row 3 unpack =================
    @!%pv3 bra FWBMRP_NEXT;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk3, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk3, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk3, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk3, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk3, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk3, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk3, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk3, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc3, %fq, %sc3, %acc3;
FWBMRP_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 1024;
    add.u32 %s, %s, 1;
    // Rotate depth-3 pipeline: cur<-nxt<-nn<-nnn.
    mov.u32 %pk0, %pk0n;
    mov.u32 %pk1, %pk1n;
    mov.u32 %pk2, %pk2n;
    mov.u32 %pk3, %pk3n;
    mov.u32 %pk0n, %pk0nn;
    mov.u32 %pk1n, %pk1nn;
    mov.u32 %pk2n, %pk2nn;
    mov.u32 %pk3n, %pk3nn;
    mov.u32 %pk0nn, %pk0nnn;
    mov.u32 %pk1nn, %pk1nnn;
    mov.u32 %pk2nn, %pk2nnn;
    mov.u32 %pk3nn, %pk3nnn;
    mov.f32 %scal, %scaln;
    mov.f32 %scaln, %scalnn;
    mov.f32 %scalnn, 0.0;
    @%ps cvt.f32.f16 %scalnn, %scale_hnn;
    bra FWBMRP_LOOP;

FWBMRP_REDUCE:
    mov.u32 %mask, 0xffffffff;
    // row 0
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRP_R1D;
    @!%pv0 bra FWBMRP_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRP_R0S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc0, %acc0, %blk;
FWBMRP_R0S:
    st.global.f32 [%y_addr], %acc0;
FWBMRP_R1D:
    // row 1
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRP_R2D;
    @!%pv1 bra FWBMRP_R2D;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRP_R1S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc1, %acc1, %blk;
FWBMRP_R1S:
    st.global.f32 [%y_addr], %acc1;
FWBMRP_R2D:
    // row 2
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRP_R3D;
    @!%pv2 bra FWBMRP_R3D;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRP_R2S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc2, %acc2, %blk;
FWBMRP_R2S:
    st.global.f32 [%y_addr], %acc2;
FWBMRP_R3D:
    // row 3
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRP_DONE;
    @!%pv3 bra FWBMRP_DONE;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRP_R3S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc3, %acc3, %blk;
FWBMRP_R3S:
    st.global.f32 [%y_addr], %acc3;

FWBMRP_DONE:
    ret;
}

// ============================================================================
// 11d. Q4_FWB GEMV warp-packed (mrp) + fused SwiGLU x-path.
//     Identical weight math/reduction to quant_gemv_q4_fwb_mrp, but instead of
//     loading a precomputed f32 x vector it reads gate[]/up[] and computes
//     x[i] = silu(gate[i]) * up[i] on the fly — bit-identical to running
//     swiglu_f32 then quant_gemv_q4_fwb_mrp (same ex2.approx/rcp.approx ops in
//     the same order). Eliminates the swiglu launch + its 2*inter*4B
//     write+read round-trip per dense FFN layer.
//     Requires cols % 256 == 0 (n_super*256 == cols exactly).
//     Grid/Block identical to mrp: (ceil(rows/16),1,1), (128,1,1)
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mrp_swiglu(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_g,
    .param .u64 p_u,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_res
)
{
    .reg .u64 %y, %w, %g, %u, %res, %rb0, %a0, %saddr, %x_addr, %u_addr, %y_addr, %off, %rs64, %t64, %off32u;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %s;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3;
    .reg .u32 %pk0n, %pk1n, %pk2n, %pk3n;
    .reg .u32 %pk0nn, %pk1nn, %pk2nn, %pk3nn;
    .reg .u32 %pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn;
    .reg .u32 %q, %sb, %suboff, %off32, %mask;
    .reg .f16 %scale_h, %scale_hn, %scale_hnn;
    .reg .f32 %scal, %scaln, %scalnn, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3;
    .reg .f32 %blk, %fq, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %other;
    .reg .f32 %g0, %g1, %g2, %g3, %u0, %u1, %u2, %u3, %gt, %ut, %st;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3, %pn;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %g, [p_g];
    ld.param.u64 %u, [p_u];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %res, [p_res];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    mad.lo.u32 %row0, %wg, 4, 0;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra FWBMRS_DONE;

    // group base: rb0 = w + wg * (n_pairs * 1152), n_pairs = ceil(n_super/2)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;

    // validity preds (warp-uniform)
    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    // lane-derived invariants & running pointers
    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %rb0, %t64;

    // x-path base addresses: lane covers 8 consecutive f32 per superblock
    // (elements [s*256 + lane*8, +8)); gate and up use the same indexing.
    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 5;           // lane * 32 bytes = lane * 8 f32
    add.u64 %x_addr, %g, %t64;
    add.u64 %u_addr, %u, %t64;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.u32 %mask, 0xffffffff;

    // Prime iteration-0..2 weight/scale loads (depth-3 pipeline).
    // Pair-packed: packed addr for superblock t = a0_t - (t&1)*64,
    // scale addr = saddr_t + 512 - (t&1)*512.
    setp.lt.u32 %pn, %s, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%a0];
    @%pn ld.global.cs.b16 %scale_h, [%saddr + 512];
    mov.f32 %scal, 0.0;
    @%ps cvt.f32.f16 %scal, %scale_h;

    add.u32 %off32, %s, 1;
    setp.lt.u32 %pn, %off32, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0n, %pk1n, %pk2n, %pk3n}, [%a0 + 512];
    @%pn ld.global.cs.b16 %scale_hn, [%saddr + 576];
    mov.f32 %scaln, 0.0;
    @%ps cvt.f32.f16 %scaln, %scale_hn;

    add.u32 %off32, %s, 2;
    setp.lt.u32 %pn, %off32, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0nn, %pk1nn, %pk2nn, %pk3nn}, [%a0 + 1152];
    @%pn ld.global.cs.b16 %scale_hnn, [%saddr + 1664];
    mov.f32 %scalnn, 0.0;
    @%ps cvt.f32.f16 %scalnn, %scale_hnn;

FWBMRS_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra FWBMRS_REDUCE;

    // Software prefetch depth-3: issue superblock s+3's weights + scale now.
    add.u32 %off32, %s, 3;
    setp.lt.u32 %pn, %off32, %n_super;
    and.b32 %off32, %off32, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %a0, 1728;
    sub.u64 %off, %off, %t64;
    @%pn ld.global.cs.v4.u32 {%pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 2240;
    sub.u64 %off, %off, %t64;
    @%pn ld.global.cs.b16 %scale_hnn, [%off];

    // ---- fused SwiGLU x-path: x[i] = silu(gate[i]) * up[i] ----
    // Two 128-bit loads per buffer cover this lane's 8 elements; the swiglu
    // math replicates swiglu_f32 exactly (neg, *log2e, ex2.approx, +1,
    // rcp.approx, g*sig, *u — same op order => bit-identical x).
    ld.global.nc.L2::128B.v4.f32 {%g0, %g1, %g2, %g3}, [%x_addr];
    ld.global.nc.L2::128B.v4.f32 {%u0, %u1, %u2, %u3}, [%u_addr];
    mov.f32 %gt, %g0;
    neg.f32 %st, %gt;
    mul.f32 %st, %st, 1.44269504;
    ex2.approx.f32 %st, %st;
    add.f32 %st, %st, 1.0;
    rcp.approx.f32 %st, %st;
    mul.f32 %gt, %gt, %st;
    mul.f32 %x0, %gt, %u0;
    mov.f32 %gt, %g1;
    neg.f32 %st, %gt;
    mul.f32 %st, %st, 1.44269504;
    ex2.approx.f32 %st, %st;
    add.f32 %st, %st, 1.0;
    rcp.approx.f32 %st, %st;
    mul.f32 %gt, %gt, %st;
    mul.f32 %x1, %gt, %u1;
    mov.f32 %gt, %g2;
    neg.f32 %st, %gt;
    mul.f32 %st, %st, 1.44269504;
    ex2.approx.f32 %st, %st;
    add.f32 %st, %st, 1.0;
    rcp.approx.f32 %st, %st;
    mul.f32 %gt, %gt, %st;
    mul.f32 %x2, %gt, %u2;
    mov.f32 %gt, %g3;
    neg.f32 %st, %gt;
    mul.f32 %st, %st, 1.44269504;
    ex2.approx.f32 %st, %st;
    add.f32 %st, %st, 1.0;
    rcp.approx.f32 %st, %st;
    mul.f32 %gt, %gt, %st;
    mul.f32 %x3, %gt, %u3;

    ld.global.nc.L2::128B.v4.f32 {%g0, %g1, %g2, %g3}, [%x_addr + 16];
    ld.global.nc.L2::128B.v4.f32 {%u0, %u1, %u2, %u3}, [%u_addr + 16];
    mov.f32 %gt, %g0;
    neg.f32 %st, %gt;
    mul.f32 %st, %st, 1.44269504;
    ex2.approx.f32 %st, %st;
    add.f32 %st, %st, 1.0;
    rcp.approx.f32 %st, %st;
    mul.f32 %gt, %gt, %st;
    mul.f32 %x4, %gt, %u0;
    mov.f32 %gt, %g1;
    neg.f32 %st, %gt;
    mul.f32 %st, %st, 1.44269504;
    ex2.approx.f32 %st, %st;
    add.f32 %st, %st, 1.0;
    rcp.approx.f32 %st, %st;
    mul.f32 %gt, %gt, %st;
    mul.f32 %x5, %gt, %u1;
    mov.f32 %gt, %g2;
    neg.f32 %st, %gt;
    mul.f32 %st, %st, 1.44269504;
    ex2.approx.f32 %st, %st;
    add.f32 %st, %st, 1.0;
    rcp.approx.f32 %st, %st;
    mul.f32 %gt, %gt, %st;
    mul.f32 %x6, %gt, %u2;
    mov.f32 %gt, %g3;
    neg.f32 %st, %gt;
    mul.f32 %st, %st, 1.44269504;
    ex2.approx.f32 %st, %st;
    add.f32 %st, %st, 1.0;
    rcp.approx.f32 %st, %st;
    mul.f32 %gt, %gt, %st;
    mul.f32 %x7, %gt, %u3;

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    // balanced-tree sum_x: m8 = -8 * sum(x0..x7)
    add.f32 %scal, %x0, %x1;
    add.f32 %blk, %x2, %x3;
    add.f32 %fq, %x4, %x5;
    add.f32 %other, %x6, %x7;
    add.f32 %scal, %scal, %blk;
    add.f32 %fq, %fq, %other;
    add.f32 %scal, %scal, %fq;
    mul.f32 %other, %scal, -8.0;

    // ================= row 0 unpack =================
    @!%pv0 bra FWBMRS_R1;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk0, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc0, %fq, %sc0, %acc0;
FWBMRS_R1:
    // ================= row 1 unpack =================
    @!%pv1 bra FWBMRS_R2;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk1, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc1, %fq, %sc1, %acc1;
FWBMRS_R2:
    // ================= row 2 unpack =================
    @!%pv2 bra FWBMRS_R3;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk2, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk2, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk2, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk2, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk2, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk2, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk2, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk2, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc2, %fq, %sc2, %acc2;
FWBMRS_R3:
    // ================= row 3 unpack =================
    @!%pv3 bra FWBMRS_NEXT;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk3, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk3, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk3, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk3, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk3, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk3, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk3, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk3, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc3, %fq, %sc3, %acc3;
FWBMRS_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 1024;
    add.u64 %u_addr, %u_addr, 1024;
    add.u32 %s, %s, 1;
    // Rotate depth-3 pipeline: cur<-nxt<-nn<-nnn.
    mov.u32 %pk0, %pk0n;
    mov.u32 %pk1, %pk1n;
    mov.u32 %pk2, %pk2n;
    mov.u32 %pk3, %pk3n;
    mov.u32 %pk0n, %pk0nn;
    mov.u32 %pk1n, %pk1nn;
    mov.u32 %pk2n, %pk2nn;
    mov.u32 %pk3n, %pk3nn;
    mov.u32 %pk0nn, %pk0nnn;
    mov.u32 %pk1nn, %pk1nnn;
    mov.u32 %pk2nn, %pk2nnn;
    mov.u32 %pk3nn, %pk3nnn;
    mov.f32 %scal, %scaln;
    mov.f32 %scaln, %scalnn;
    mov.f32 %scalnn, 0.0;
    @%ps cvt.f32.f16 %scalnn, %scale_hnn;
    bra FWBMRS_LOOP;

FWBMRS_REDUCE:
    mov.u32 %mask, 0xffffffff;
    // row 0
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRS_R1D;
    @!%pv0 bra FWBMRS_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRS_R0S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc0, %acc0, %blk;
FWBMRS_R0S:
    st.global.f32 [%y_addr], %acc0;
FWBMRS_R1D:
    // row 1
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRS_R2D;
    @!%pv1 bra FWBMRS_R2D;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRS_R1S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc1, %acc1, %blk;
FWBMRS_R1S:
    st.global.f32 [%y_addr], %acc1;
FWBMRS_R2D:
    // row 2
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRS_R3D;
    @!%pv2 bra FWBMRS_R3D;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRS_R2S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc2, %acc2, %blk;
FWBMRS_R2S:
    st.global.f32 [%y_addr], %acc2;
FWBMRS_R3D:
    // row 3
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRS_DONE;
    @!%pv3 bra FWBMRS_DONE;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRS_R3S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc3, %acc3, %blk;
FWBMRS_R3S:
    st.global.f32 [%y_addr], %acc3;

FWBMRS_DONE:
    ret;
}

// ============================================================================
// Per-head RMSNorm (in-place) for Qwen3-style attn_q_norm / attn_k_norm.
//    Grid: (n_heads, 1, 1), Block: (head_dim, 1, 1)   [head_dim % 32 == 0]
//    x[h, i] = x[h, i] * rsqrt(mean(x[h,:]^2) + eps) * w[i]
// ============================================================================
.visible .entry qk_rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_nh,
    .param .u32 p_hd,
    .param .f32 p_eps
)
{
    .shared .f32 smem[8];
    .reg .u64 %x, %w, %addr, %sbase, %ax, %aw;
    .reg .u32 %r_bid, %r_tid, %hd, %i, %lane, %warp, %mask, %nwarps;
    .reg .f32 %eps, %sum, %val, %other, %inv_rms, %wt;
    .reg .pred %p;

    ld.param.u64 %x, [p_x];
    ld.param.u64 %w, [p_w];
    ld.param.u32 %hd, [p_hd];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %mask, 0xffffffff;
    mov.f32 %sum, 0.0;

    // i = bid * hd + tid ; addr = x + i*4
    mul.lo.u32 %i, %r_bid, %hd;
    add.u32 %i, %i, %r_tid;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %ax, %x, %addr;
    ld.global.f32 %val, [%ax];
    fma.rn.f32 %sum, %val, %val, %sum;

    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    shr.u32 %nwarps, %hd, 5;
    setp.eq.u32 %p, %lane, 0;
    @%p bra QRMS_STORE_WARP;
    bra QRMS_WAIT_WARPS;

QRMS_STORE_WARP:
    cvt.u64.u32 %addr, %warp;
    shl.b64 %addr, %addr, 2;
    mov.u64 %sbase, smem;
    add.u64 %sbase, %sbase, %addr;
    st.shared.f32 [%sbase], %sum;

QRMS_WAIT_WARPS:
    bar.sync 0;
    setp.lt.u32 %p, %r_tid, 32;
    @!%p bra QRMS_WAIT_INV;
    mov.f32 %sum, 0.0;
    setp.lt.u32 %p, %r_tid, %nwarps;
    @!%p bra QRMS_WARP0_SHFL;
    cvt.u64.u32 %addr, %r_tid;
    shl.b64 %addr, %addr, 2;
    mov.u64 %sbase, smem;
    add.u64 %sbase, %sbase, %addr;
    ld.shared.f32 %sum, [%sbase];
QRMS_WARP0_SHFL:
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra QRMS_WAIT_INV;
    cvt.rn.f32.u32 %other, %hd;
    div.rn.f32 %val, %sum, %other;
    add.f32 %val, %val, %eps;
    rsqrt.approx.f32 %inv_rms, %val;
    st.shared.f32 [smem + 28], %inv_rms;

QRMS_WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %inv_rms, [smem + 28];

    ld.global.f32 %val, [%ax];
    cvt.u64.u32 %addr, %r_tid;
    shl.b64 %addr, %addr, 2;
    add.u64 %aw, %w, %addr;
    ld.global.f32 %wt, [%aw];
    mul.f32 %val, %val, %inv_rms;
    mul.f32 %val, %val, %wt;
    st.global.cs.f32 [%ax], %val;

    ret;
}

// ============================================================================
// 12. GQA Group Attention (single-token decode, seq-parallel)
//     One block per (kv_head, seq_split). All ng = nq/nkv query heads that
//     share a KV head are processed together: each K/V tile of 32 positions
//     is staged in padded shared memory ONCE and reused for every head, so
//     global KV traffic is divided by ng versus the per-q-head kernel.
//     Online softmax is maintained independently per query head; partial
//     results (m, l, acc[hd]) are written to p_part for gqa_merge_f32.
//     Requires: nq % nkv == 0, 1 <= nq/nkv <= 4, head_dim % 64 == 0,
//     64 <= head_dim <= 128 (head_dim power of two).
//     Grid: (nkv, n_splits), Block: (256, 1, 1)
// ============================================================================
.visible .entry gqa_attn_gqa_f16(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_part,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_head_dim,
    .param .u32 p_max_seq,
    .param .u64 p_iop,
    .param .u32 p_n_splits,
    .param .f32 p_inv_sqrt_d
)
{
    // K/V are staged as raw packed f16 (u32 words, 8 elems per 16B chunk)
    // and converted to f32 on read — lossless since the source cache is f16.
    // Row pitch 136 f16 = 272B keeps every row 16B-aligned for v4 accesses
    // (132 f16 = 264B would misalign odd rows). s_k+s_v smem drops from
    // ~33.8KB to ~17KB, roughly doubling blocks/SM headroom.
    // s_q stays f32 pitch 132: 16B-aligned rows enable ld.shared.v4.f32 in
    // the score dot; 132 mod 32 = 4 keeps row-strided access conflict-free.
    .shared .align 16 .u32 s_k[2176]; // [32][136] f16 rows (272B pitch)
    .shared .align 16 .u32 s_v[2176]; // [32][136] f16 rows (272B pitch)
    .shared .align 16 .f32 s_q[528];  // [4][132] padded rows
    .shared .f32 s_acc[516];   // [4][129] padded rows (scalar access only)
    .shared .f32 s_scores[128];// [4][32]
    .shared .align 16 .f32 s_dot[256]; // [4][2][32] partial dots (dim-half split)
    .shared .f32 s_meta[12];   // [4][3]: running m, l, alpha
    .shared .f32 s_red[8];

    .reg .u64 %q, %kc, %vc, %part, %gaddr, %kaddr, %vaddr, %paddr;
    .reg .u64 %sbase, %sbase2, %sb, %iop;
    .reg .u64 %gbase, %qp, %kp, %vp, %sp;
    .reg .u32 %r_tid, %warp, %lane, %kvh, %split, %nq, %nkv, %hd, %ng, %max_seq;
    .reg .u32 %seq_len, %nsplit, %chunk, %t0, %t1, %t, %j, %d, %d0, %d1, %dpb, %dh;
    .reg .u32 %dhalf, %dend;
    .reg .u32 %e, %r, %idx, %tmp, %tmp2, %tmp3, %t2, %g, %is_v, %qsz, %nsc, %kvb_e, %hdm;
    .reg .u32 %qo, %ko, %mask;
    .reg .u32 %c, %g8, %nch, %kcc, %lgc, %cpr1, %w0, %w1, %w2, %w3;
    .reg .f32 %inv_sd, %dot, %other, %val, %vv, %pv, %acc0, %acc1;
    .reg .f32 %fq0, %fq1, %fq2, %fq3, %fk0, %fk1, %fk2, %fk3;
    .reg .f32 %m_old, %m_new, %alpha, %s_old, %s_new, %m_tile, %s_tile;
    .reg .f32 %f0, %f1;
    .reg .b16 %hlf, %h0, %h1;
    .reg .pred %p, %p2;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %part, [p_part];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u32 %max_seq, [p_max_seq];
    ld.param.u64 %iop, [p_iop];
    ld.global.u32 %seq_len, [%iop + 4];
    min.u32 %seq_len, %seq_len, %max_seq;
    ld.param.u32 %nsplit, [p_n_splits];
    ld.param.f32 %inv_sd, [p_inv_sqrt_d];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %kvh, %ctaid.x;
    mov.u32 %split, %ctaid.y;
    mov.u32 %mask, 0xffffffff;

    div.u32 %ng, %nq, %nkv;          // query heads per kv head (1..4)
    mov.u32 %hdm, %hd;
    sub.u32 %hdm, %hdm, 1;           // hd-1 (hd is power of two)
    mul.lo.u32 %kvb_e, %kvh, %max_seq;
    mul.lo.u32 %kvb_e, %kvb_e, %hd;  // kv cache element offset of this kvh

    // ---- load this group's query heads into s_q ----
    // q layout [qh][hd]; group starts at qh0 = kvh*ng -> elem base kvh*ng*hd
    mul.lo.u32 %qsz, %ng, %hd;
    mov.u32 %idx, %r_tid;
GA_Q_LOOP:
    setp.ge.u32 %p, %idx, %qsz;
    @%p bra GA_Q_DONE;
    mul.lo.u32 %tmp, %kvh, %ng;
    mul.lo.u32 %tmp, %tmp, %hd;
    add.u32 %tmp, %tmp, %idx;        // global q elem offset
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %gaddr, %q, %gaddr;
    ld.global.f32 %val, [%gaddr];
    div.u32 %g, %idx, %hd;
    rem.u32 %d, %idx, %hd;
    mul.lo.u32 %t2, %g, 132;
    add.u32 %t2, %t2, %d;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_q;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %val;
    add.u32 %idx, %idx, 256;
    bra GA_Q_LOOP;
GA_Q_DONE:

    // ---- zero accumulators and per-head softmax state ----
    mov.u32 %idx, %r_tid;
GA_ACC_INIT:
    setp.ge.u32 %p, %idx, %qsz;
    @%p bra GA_ACC_DONE;
    div.u32 %g, %idx, %hd;
    rem.u32 %d, %idx, %hd;
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_acc;
    add.u64 %sbase, %sbase, %sb;
    mov.f32 %val, 0.0;
    st.shared.f32 [%sbase], %val;
    add.u32 %idx, %idx, 256;
    bra GA_ACC_INIT;
GA_ACC_DONE:

    mul.lo.u32 %tmp, %ng, 3;
    mov.u32 %idx, %r_tid;
GA_META_INIT:
    setp.ge.u32 %p, %idx, %tmp;
    @%p bra GA_META_DONE;
    div.u32 %g, %idx, 3;
    rem.u32 %d, %idx, 3;            // field: 0=m, 1=l, 2=alpha
    mul.lo.u32 %t2, %g, 3;
    add.u32 %t2, %t2, %d;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_meta;
    add.u64 %sbase, %sbase, %sb;
    setp.ne.u32 %p2, %d, 0;
    @%p2 bra GA_MI_L;
    mov.f32 %val, -1.0e30;
    bra GA_MI_ST;
GA_MI_L:
    setp.ne.u32 %p2, %d, 1;
    @%p2 bra GA_MI_A;
    mov.f32 %val, 0.0;
    bra GA_MI_ST;
GA_MI_A:
    mov.f32 %val, 0.0;
GA_MI_ST:
    st.shared.f32 [%sbase], %val;
    add.u32 %idx, %idx, 256;
    bra GA_META_INIT;
GA_META_DONE:
    bar.sync 0;

    // ---- this split's position range [t0, t1) ----
    // chunk = ceil(seq_len / nsplit); t0 = split*chunk; t1 = min(t0+chunk, seq_len)
    add.u32 %tmp, %seq_len, %nsplit;
    sub.u32 %tmp, %tmp, 1;
    div.u32 %chunk, %tmp, %nsplit;
    mul.lo.u32 %t0, %split, %chunk;
    add.u32 %tmp, %t0, %chunk;
    min.u32 %t1, %tmp, %seq_len;

    mul.lo.u32 %nsc, %ng, 32;        // active score entries = ng*32

    // Vectorized staging geometry: one chunk = 8 consecutive f16 (16B).
    // chunks_per_row = hd/8 (8 for hd=64, 16 for hd=128); K chunks = 4*hd,
    // V chunks = 4*hd, grand total = 8*hd.
    mul.lo.u32 %nch, %hd, 8;
    mul.lo.u32 %kcc, %hd, 4;
    mov.u32 %lgc, 3;
    setp.eq.u32 %p, %hd, 128;
    @%p mov.u32 %lgc, 4;             // log2(chunks_per_row)
    shr.u32 %cpr1, %hd, 3;
    sub.u32 %cpr1, %cpr1, 1;         // chunks_per_row - 1 (bitmask)

GA_TILE_LOOP:
    setp.ge.u32 %p, %t0, %t1;
    @%p bra GA_PART_WRITE;

    // ---- stage K/V tile -> shared (once for all heads) ----
    // Each thread moves one 16B chunk (8 f16) per iteration: 4 iters for
    // hd=128, 2 for hd=64 (vs 32/16 scalar u16 iterations before).
    mov.u32 %e, %r_tid;
GA_STAGE_LOOP:
    setp.ge.u32 %p, %e, %nch;
    @%p bra GA_STAGE_DONE;
    mov.u32 %is_v, 0;
    mov.u32 %c, %e;
    setp.ge.u32 %p2, %e, %kcc;
    @%p2 mov.u32 %is_v, 1;
    @%p2 sub.u32 %c, %e, %kcc;
    shr.u32 %j, %c, %lgc;            // tile row (0..31)
    and.b32 %g8, %c, %cpr1;          // chunk col group
    shl.b32 %d, %g8, 3;              // first dim of chunk (multiple of 8)
    add.u32 %t, %t0, %j;
    mul.lo.u32 %tmp, %t, %hd;
    add.u32 %tmp, %tmp, %d;          // elem offset within cache row-block
    add.u32 %tmp, %tmp, %kvb_e;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 1;       // f16 cache: 2 bytes per element
    mov.u64 %gbase, %kc;
    setp.ne.u32 %p2, %is_v, 0;
    @%p2 mov.u64 %gbase, %vc;
    add.u64 %gaddr, %gbase, %gaddr;
    mov.u32 %w0, 0;
    mov.u32 %w1, 0;
    mov.u32 %w2, 0;
    mov.u32 %w3, 0;
    setp.lt.u32 %p, %t, %t1;
    // K/V tile is read exactly once per block (staged to smem, reused across
    // the group's heads there) — .cg keeps it in L2 only, no L1 pollution.
    @%p ld.global.cg.v4.u32 {%w0, %w1, %w2, %w3}, [%gaddr];
    // smem byte offset = (j*136 + d) * 2  (f16 elems, 272B row pitch;
    // d is a multiple of 8 so the offset stays 16B-aligned for v4 stores)
    mul.lo.u32 %t2, %j, 136;
    add.u32 %t2, %t2, %d;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 1;
    mov.u64 %sbase, s_k;
    setp.ne.u32 %p2, %is_v, 0;
    @%p2 mov.u64 %sbase, s_v;
    add.u64 %sbase, %sbase, %sb;
    // store the 8 packed f16 raw (w0..w3 already zero-filled when OOB);
    // f16->f32 conversion happens on read in the score/V phases
    st.shared.v4.u32 [%sbase], {%w0, %w1, %w2, %w3};
    add.u32 %e, %e, 256;
    bra GA_STAGE_LOOP;
GA_STAGE_DONE:
    bar.sync 0;

    // ---- scores: warp pair -> head g=warp>>1, dim half dh=warp&1 ----
    // All warps with g<ng compute score dots (previously only warps<ng did,
    // leaving warps ng..7 idle at the barrier). Each warp covers half of
    // head_dim ([dh*hd/2, dh*hd/2+hd/2)) for its head; lane -> position
    // j=lane as before. Partial dots are staged through s_dot and summed in
    // fixed order (low half + high half) after one barrier; only the even
    // warps (dh==0) then run the online-softmax reduce below.
    // NOTE: the final dot is a sum of two independent fma chains, i.e. a
    // reassociation of the previous single d-ordered chain (~ulp-level
    // per dot; absorbed by verify tolerance).
    shr.u32 %g, %warp, 1;
    and.b32 %dh, %warp, 1;
    setp.ge.u32 %p, %g, %ng;
    @%p bra GA_SCORE_BAR;
    mov.u32 %j, %lane;
    add.u32 %t, %t0, %j;
    mov.f32 %dot, -1.0e30;
    setp.lt.u32 %p2, %t, %t1;
    @!%p2 bra GA_SCORE_STORE;
    mov.f32 %dot, 0.0;
    // Dim range for this half. hd is a multiple of 64, so d_start and
    // d_end stay multiples of 8 and the x8-dim loop below stays exact.
    shr.u32 %dhalf, %hd, 1;          // hd/2
    mul.lo.u32 %d1, %dh, %dhalf;     // d_start = dh*hd/2
    add.u32 %dend, %d1, %dhalf;      // d_end   = d_start + hd/2
    // Hoist row pointers once; unroll x8 dims with 128-bit shared loads.
    // Rows are pitch-132 (16B aligned); all lanes share the same q row and
    // d offset, so both v4 loads are conflict-free. Within each half the
    // fma chain stays in strict d order.
    mul.lo.u32 %t2, %g, 132;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %qp, s_q;
    add.u64 %qp, %qp, %sb;
    cvt.u64.u32 %sb, %d1;
    shl.b64 %sb, %sb, 2;             // q is f32: d_start byte offset = d1*4
    add.u64 %qp, %qp, %sb;
    // k row is packed f16 pitch 136: byte offset = (j*136 + d_start) * 2
    mul.lo.u32 %t2, %j, 136;
    add.u32 %t2, %t2, %d1;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 1;
    mov.u64 %kp, s_k;
    add.u64 %kp, %kp, %sb;
    mov.u32 %d, %d1;
GA_SCORE_DOT:
    setp.ge.u32 %p, %d, %dend;
    @%p bra GA_SCORE_STORE;
    ld.shared.v4.f32 {%fq0, %fq1, %fq2, %fq3}, [%qp];
    ld.shared.v4.u32 {%w0, %w1, %w2, %w3}, [%kp];
    // unpack 8 packed f16 -> f32 (lossless; source cache is f16)
    mov.b32 {%h0, %h1}, %w0;
    cvt.f32.f16 %fk0, %h0;
    cvt.f32.f16 %fk1, %h1;
    mov.b32 {%h0, %h1}, %w1;
    cvt.f32.f16 %fk2, %h0;
    cvt.f32.f16 %fk3, %h1;
    fma.rn.f32 %dot, %fq0, %fk0, %dot;
    fma.rn.f32 %dot, %fq1, %fk1, %dot;
    fma.rn.f32 %dot, %fq2, %fk2, %dot;
    fma.rn.f32 %dot, %fq3, %fk3, %dot;
    ld.shared.v4.f32 {%fq0, %fq1, %fq2, %fq3}, [%qp + 16];
    mov.b32 {%h0, %h1}, %w2;
    cvt.f32.f16 %fk0, %h0;
    cvt.f32.f16 %fk1, %h1;
    mov.b32 {%h0, %h1}, %w3;
    cvt.f32.f16 %fk2, %h0;
    cvt.f32.f16 %fk3, %h1;
    fma.rn.f32 %dot, %fq0, %fk0, %dot;
    fma.rn.f32 %dot, %fq1, %fk1, %dot;
    fma.rn.f32 %dot, %fq2, %fk2, %dot;
    fma.rn.f32 %dot, %fq3, %fk3, %dot;
    add.u64 %qp, %qp, 32;
    add.u64 %kp, %kp, 16;             // 8 f16 = 16B per iter (q f32 = 32B)
    add.u32 %d, %d, 8;
    bra GA_SCORE_DOT;
GA_SCORE_STORE:
    // s_dot[g*64 + dh*32 + lane] = this half's partial dot (-1e30 if OOB)
    mul.lo.u32 %t2, %g, 64;
    mul.lo.u32 %tmp3, %dh, 32;
    add.u32 %t2, %t2, %tmp3;
    add.u32 %t2, %t2, %lane;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_dot;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %dot;
GA_SCORE_BAR:
    bar.sync 0;
    // Only even warps (dh==0) of valid heads run the softmax reduce; all
    // other warps (odd halves, g>=ng) wait for the pre-V barrier.
    setp.ge.u32 %p, %g, %ng;
    @%p bra GA_SCORE_WAIT;
    setp.ne.u32 %p, %dh, 0;
    @%p bra GA_SCORE_WAIT;
    // dot = low-half partial + high-half partial (fixed order)
    mul.lo.u32 %t2, %g, 64;
    add.u32 %t2, %t2, %lane;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_dot;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %f0, [%sbase];
    add.u32 %tmp2, %t2, 32;
    cvt.u64.u32 %sb, %tmp2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_dot;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %f1, [%sbase];
    add.f32 %dot, %f0, %f1;
GA_SCORE_REDUCE:
    // Each warp w<ng holds all 32 position dots in registers (one per lane).
    // Reduce tile max, update running (m, l, alpha), compute exp2, and reduce tile sum
    // completely inside the warp — eliminates 4 bar.sync 0 barriers per tile!
    mul.f32 %dot, %dot, %inv_sd;
    mov.f32 %m_tile, %dot;
    shfl.sync.bfly.b32 %other, %m_tile, 16, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 8, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 4, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 2, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 1, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;

    mul.lo.u32 %t2, %g, 3;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase2, s_meta;
    add.u64 %sbase2, %sbase2, %sb;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra GA_BCAST_MNEW;
    ld.shared.f32 %m_old, [%sbase2];
    max.f32 %m_new, %m_old, %m_tile;
    sub.f32 %val, %m_old, %m_new;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %alpha, %val;
    st.shared.f32 [%sbase2], %m_new;
    st.shared.f32 [%sbase2 + 8], %alpha;
GA_BCAST_MNEW:
    shfl.sync.idx.b32 %m_new, %m_new, 0, 31, %mask;

    // exp2(dot - m_new) -> store s_scores[g*32 + lane] & reduce tile sum in-warp
    sub.f32 %val, %dot, %m_new;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %pv, %val;
    mul.lo.u32 %tmp2, %g, 32;
    add.u32 %tmp2, %tmp2, %lane;
    cvt.u64.u32 %sb, %tmp2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_scores;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %pv;

    shfl.sync.bfly.b32 %other, %pv, 16, 31, %mask;
    add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 8, 31, %mask;
    add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 4, 31, %mask;
    add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 2, 31, %mask;
    add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 1, 31, %mask;
    add.f32 %pv, %pv, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra GA_SCORE_WAIT;
    ld.shared.f32 %s_old, [%sbase2 + 4];
    mul.f32 %s_new, %s_old, %alpha;
    add.f32 %s_new, %s_new, %pv;
    st.shared.f32 [%sbase2 + 4], %s_new;
GA_SCORE_WAIT:
    bar.sync 0;
GA_V_PHASE:

    // ---- V accumulation: warp -> g=warp>>1, dh=warp&1; 2 warps per head ----
    shr.u32 %g, %warp, 1;
    and.b32 %dh, %warp, 1;
    setp.ge.u32 %p, %g, %ng;
    @%p bra GA_V_BAR;
    shr.u32 %dpb, %hd, 6;            // hd/64: 1 (hd=64) or 2 (hd=128)
    // alpha = s_meta[g*3+2]
    mul.lo.u32 %t2, %g, 3;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_meta;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %alpha, [%sbase + 8];
    setp.ne.u32 %p2, %dpb, 2;
    @%p2 bra GA_V_DPB1;
    // ---- dpb==2 (hd=128): lane owns the adjacent dim pair
    //      {dh*(hd/2) + 2*lane, +1}; one ld.shared.u32 covers both f16 elems.
    //      d0 is even -> vp stays 4B aligned; consecutive lanes read
    //      consecutive u32s (conflict-free). Fma order per accumulator
    //      stays j-ascending -> bit-identical to the u16 path.
    shr.u32 %tmp, %hd, 1;
    mul.lo.u32 %tmp, %tmp, %dh;      // dh * hd/2
    shl.b32 %d0, %lane, 1;
    add.u32 %d0, %tmp, %d0;
    add.u32 %d1, %d0, 1;
    // acc0 = s_acc[g*129 + d0] * alpha ; acc1 = s_acc[g*129 + d1] * alpha
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d0;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase2, s_acc;
    add.u64 %sbase2, %sbase2, %sb;
    ld.shared.f32 %acc0, [%sbase2];
    mul.f32 %acc0, %acc0, %alpha;
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d1;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase2, s_acc;
    add.u64 %sbase2, %sbase2, %sb;
    ld.shared.f32 %acc1, [%sbase2];
    mul.f32 %acc1, %acc1, %alpha;
    // Row pointers: sp -> s_scores[g*32], vp -> s_v byte (j*272 + d0*2).
    // Per j-pair: one u32 smem load per position yields dims {d0, d0+1}.
    // Row pitch is 136 f16 = 272B.
    mul.lo.u32 %t2, %g, 32;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sp, s_scores;
    add.u64 %sp, %sp, %sb;
    cvt.u64.u32 %sb, %d0;
    shl.b64 %sb, %sb, 1;             // f16: 2 bytes per element
    mov.u64 %vp, s_v;
    add.u64 %vp, %vp, %sb;
    mov.u32 %j, 0;
GA_V2_LOOP:
    setp.ge.u32 %p, %j, 32;
    @%p bra GA_V_STORE;
    ld.shared.f32 %pv, [%sp];
    ld.shared.u32 %w0, [%vp];
    mov.b32 {%h0, %h1}, %w0;
    cvt.f32.f16 %fk0, %h0;
    cvt.f32.f16 %fk1, %h1;
    fma.rn.f32 %acc0, %pv, %fk0, %acc0;
    fma.rn.f32 %acc1, %pv, %fk1, %acc1;
    ld.shared.f32 %pv, [%sp + 4];
    ld.shared.u32 %w0, [%vp + 272];  // next smem row: 136*2 = 272B
    mov.b32 {%h0, %h1}, %w0;
    cvt.f32.f16 %fk0, %h0;
    cvt.f32.f16 %fk1, %h1;
    fma.rn.f32 %acc0, %pv, %fk0, %acc0;
    fma.rn.f32 %acc1, %pv, %fk1, %acc1;
    add.u64 %vp, %vp, 544;           // 2 rows
    add.u64 %sp, %sp, 8;
    add.u32 %j, %j, 2;
    bra GA_V2_LOOP;
GA_V_DPB1:
    // ---- dpb==1 (hd=64): one dim per lane, d0 = dh*(hd/2) + lane.
    //      acc1 is dead (never stored); single u16 load per position.
    shr.u32 %tmp, %hd, 1;
    mul.lo.u32 %tmp, %tmp, %dh;
    add.u32 %d0, %tmp, %lane;
    mov.u32 %d1, %d0;
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d0;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase2, s_acc;
    add.u64 %sbase2, %sbase2, %sb;
    ld.shared.f32 %acc0, [%sbase2];
    mul.f32 %acc0, %acc0, %alpha;
    mov.f32 %acc1, 0.0;
    mul.lo.u32 %t2, %g, 32;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sp, s_scores;
    add.u64 %sp, %sp, %sb;
    cvt.u64.u32 %sb, %d0;
    shl.b64 %sb, %sb, 1;
    mov.u64 %vp, s_v;
    add.u64 %vp, %vp, %sb;
    mov.u32 %j, 0;
GA_V1_LOOP:
    setp.ge.u32 %p, %j, 32;
    @%p bra GA_V_STORE;
    ld.shared.f32 %pv, [%sp];
    ld.shared.u16 %hlf, [%vp];
    cvt.f32.f16 %vv, %hlf;
    fma.rn.f32 %acc0, %pv, %vv, %acc0;
    ld.shared.f32 %pv, [%sp + 4];
    ld.shared.u16 %hlf, [%vp + 272];
    cvt.f32.f16 %vv, %hlf;
    fma.rn.f32 %acc0, %pv, %vv, %acc0;
    add.u64 %vp, %vp, 544;
    add.u64 %sp, %sp, 8;
    add.u32 %j, %j, 2;
    bra GA_V1_LOOP;
GA_V_STORE:
    // store acc0 -> s_acc[g*129 + d0]
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d0;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase2, s_acc;
    add.u64 %sbase2, %sbase2, %sb;
    st.shared.f32 [%sbase2], %acc0;
    setp.ne.u32 %p2, %dpb, 2;
    @%p2 bra GA_V_BAR;
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d1;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase2, s_acc;
    add.u64 %sbase2, %sbase2, %sb;
    st.shared.f32 [%sbase2], %acc1;
GA_V_BAR:
    bar.sync 0;
    add.u32 %t0, %t0, 32;
    bra GA_TILE_LOOP;

    // ---- write partials: per g -> [m, l, acc[hd]] at (A+g)*(hd+2) ----
GA_PART_WRITE:
    mul.lo.u32 %tmp, %split, %nkv;
    add.u32 %tmp, %tmp, %kvh;
    mul.lo.u32 %tmp, %tmp, %ng;      // A = (split*nkv + kvh)*ng
    mov.u32 %tmp2, %hd;
    add.u32 %tmp2, %tmp2, 2;         // hd+2 stride in elements
    setp.ge.u32 %p, %r_tid, %ng;
    @%p bra GA_PA_ACC;
    mov.u32 %g, %r_tid;
    add.u32 %tmp3, %tmp, %g;
    mul.lo.u32 %tmp3, %tmp3, %tmp2;
    cvt.u64.u32 %gaddr, %tmp3;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;
    mul.lo.u32 %t2, %g, 3;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_meta;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %m_old, [%sbase];
    ld.shared.f32 %s_old, [%sbase + 4];
    st.global.f32 [%paddr], %m_old;
    add.u64 %paddr, %paddr, 4;
    st.global.f32 [%paddr], %s_old;
GA_PA_ACC:
    mov.u32 %idx, %r_tid;
GA_PA_LOOP:
    setp.ge.u32 %p, %idx, %qsz;
    @%p bra GA_DONE;
    div.u32 %g, %idx, %hd;
    rem.u32 %d, %idx, %hd;
    add.u32 %t2, %tmp, %g;
    mul.lo.u32 %t2, %t2, %tmp2;
    add.u32 %t2, %t2, %d;
    add.u32 %t2, %t2, 2;
    cvt.u64.u32 %gaddr, %t2;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;
    mul.lo.u32 %tmp3, %g, 129;
    add.u32 %tmp3, %tmp3, %d;
    cvt.u64.u32 %sb, %tmp3;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_acc;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %val, [%sbase];
    st.global.f32 [%paddr], %val;
    add.u32 %idx, %idx, 256;
    bra GA_PA_LOOP;
GA_DONE:
    ret;
}

// ============================================================================
// 13. GQA merge: combine n_splits partial (m, l, acc) results per query head.
//     Grid: (nq, 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry gqa_merge_f32(
    .param .u64 p_out,
    .param .u64 p_part,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_head_dim,
    .param .u32 p_n_splits
)
{
    .shared .f32 s_a[16];
    .shared .f32 s_den;

    .reg .u64 %out, %part, %gaddr, %paddr, %sstride;
    .reg .u32 %r_tid, %nq, %nkv, %hd, %ns, %qh, %ng, %kvh, %g, %s, %idx, %nt;
    .reg .u32 %pstride, %first_e, %tmp, %tmp2, %sbase32, %saddr32, %off32, %mask;
    .reg .f32 %best, %m_val, %l_val, %alpha, %den, %num, %vv, %other;
    .reg .f32 %l0, %l1, %l2, %l3, %l4, %l5, %l6, %l7;
    .reg .pred %p, %p2;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %part, [p_part];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u32 %ns, [p_n_splits];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %nt, %ntid.x;
    mov.u32 %qh, %ctaid.x;
    div.u32 %ng, %nq, %nkv;
    div.u32 %kvh, %qh, %ng;
    rem.u32 %g, %qh, %ng;

    // pstride = nkv*ng*(hd+2); first_e = (kvh*ng+g)*(hd+2)
    add.u32 %tmp2, %hd, 2;
    mul.lo.u32 %pstride, %nkv, %ng;
    mul.lo.u32 %pstride, %pstride, %tmp2;
    mul.lo.u32 %first_e, %kvh, %ng;
    add.u32 %first_e, %first_e, %g;
    mul.lo.u32 %first_e, %first_e, %tmp2;

    // ---- warp 0 (threads 0..31) computes max m_s, alpha_s, inv_den via shfl ----
    setp.ge.u32 %p, %r_tid, 32;
    @%p bra MG_WAIT0;

    mov.u32 %mask, 0xffffffff;
    mov.f32 %m_val, -1.0e30;
    mov.f32 %l_val, 0.0;
    setp.lt.u32 %p, %r_tid, %ns;
    @!%p bra MG_SHFL_M;
    mul.lo.u32 %tmp, %r_tid, %pstride;
    add.u32 %tmp, %tmp, %first_e;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;
    ld.global.f32 %m_val, [%paddr];
    ld.global.f32 %l_val, [%paddr + 4];

MG_SHFL_M:
    mov.f32 %best, %m_val;
    // ns > 8 needs one wider butterfly step first (uniform predicate: ns is
    // a kernel param, identical on all lanes). For ns <= 8 this is skipped
    // so the reduction order — and thus den's f32 sum — is unchanged.
    setp.gt.u32 %p2, %ns, 8;
    @%p2 shfl.sync.bfly.b32 %other, %best, 8, 31, %mask;
    @%p2 max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 4, 31, %mask;
    max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 2, 31, %mask;
    max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 1, 31, %mask;
    max.f32 %best, %best, %other;

    sub.f32 %alpha, %m_val, %best;
    mul.f32 %alpha, %alpha, 1.44269504;
    ex2.approx.f32 %alpha, %alpha;
    @!%p mov.f32 %alpha, 0.0;

    mov.u32 %sbase32, s_a;
    shl.b32 %off32, %r_tid, 2;
    add.u32 %saddr32, %sbase32, %off32;
    @%p st.shared.f32 [%saddr32], %alpha;

    mul.f32 %den, %l_val, %alpha;
    @%p2 shfl.sync.bfly.b32 %other, %den, 8, 31, %mask;
    @%p2 add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 4, 31, %mask;
    add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 2, 31, %mask;
    add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 1, 31, %mask;
    add.f32 %den, %den, %other;

    setp.eq.u32 %p, %r_tid, 0;
    @%p rcp.approx.f32 %den, %den;
    @%p st.shared.f32 [s_den], %den;

MG_WAIT0:
    bar.sync 0;
    ld.shared.f32 %den, [s_den];
    mov.u32 %sbase32, s_a;

    // ---- out[d] = sum_s acc_s[d]*alpha_s * inv_den ----
    // Issue all split-accumulator loads up-front (independent addresses) so the
    // warp pays ~one memory latency instead of ns serialized round-trips; the
    // fma accumulation order remains s = 0..ns-1 (bit-exact). A generic tail
    // loop covers ns > 8 (unreachable today: splits are clamped to <= 8).
    mov.u32 %idx, %r_tid;
MG_D_LOOP:
    setp.ge.u32 %p, %idx, %hd;
    @%p bra MG_DONE;
    add.u32 %tmp, %first_e, %idx;
    add.u32 %tmp, %tmp, 2;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;      // byte addr of acc[s=0][d]
    cvt.u64.u32 %gaddr, %pstride;
    shl.b64 %gaddr, %gaddr, 2;
    mov.u64 %sstride, %gaddr;           // byte stride between splits

    // preload phase: one predicated load per split slot
    setp.gt.u32 %p2, %ns, 0;
    @!%p2 bra MG_L0_N;
    ld.global.f32 %l0, [%paddr];
MG_L0_N:
    add.u64 %paddr, %paddr, %sstride;
    setp.gt.u32 %p2, %ns, 1;
    @!%p2 bra MG_L1_N;
    ld.global.f32 %l1, [%paddr];
MG_L1_N:
    add.u64 %paddr, %paddr, %sstride;
    setp.gt.u32 %p2, %ns, 2;
    @!%p2 bra MG_L2_N;
    ld.global.f32 %l2, [%paddr];
MG_L2_N:
    add.u64 %paddr, %paddr, %sstride;
    setp.gt.u32 %p2, %ns, 3;
    @!%p2 bra MG_L3_N;
    ld.global.f32 %l3, [%paddr];
MG_L3_N:
    add.u64 %paddr, %paddr, %sstride;
    setp.gt.u32 %p2, %ns, 4;
    @!%p2 bra MG_L4_N;
    ld.global.f32 %l4, [%paddr];
MG_L4_N:
    add.u64 %paddr, %paddr, %sstride;
    setp.gt.u32 %p2, %ns, 5;
    @!%p2 bra MG_L5_N;
    ld.global.f32 %l5, [%paddr];
MG_L5_N:
    add.u64 %paddr, %paddr, %sstride;
    setp.gt.u32 %p2, %ns, 6;
    @!%p2 bra MG_L6_N;
    ld.global.f32 %l6, [%paddr];
MG_L6_N:
    add.u64 %paddr, %paddr, %sstride;
    setp.gt.u32 %p2, %ns, 7;
    @!%p2 bra MG_L7_N;
    ld.global.f32 %l7, [%paddr];
MG_L7_N:

    // accumulate phase: same order as the old s = 0..ns-1 loop
    mov.u32 %saddr32, s_a;
    mov.f32 %num, 0.0;
    setp.gt.u32 %p2, %ns, 0;
    @!%p2 bra MG_F0_N;
    ld.shared.f32 %alpha, [%saddr32];
    fma.rn.f32 %num, %l0, %alpha, %num;
MG_F0_N:
    add.u32 %saddr32, %saddr32, 4;
    setp.gt.u32 %p2, %ns, 1;
    @!%p2 bra MG_F1_N;
    ld.shared.f32 %alpha, [%saddr32];
    fma.rn.f32 %num, %l1, %alpha, %num;
MG_F1_N:
    add.u32 %saddr32, %saddr32, 4;
    setp.gt.u32 %p2, %ns, 2;
    @!%p2 bra MG_F2_N;
    ld.shared.f32 %alpha, [%saddr32];
    fma.rn.f32 %num, %l2, %alpha, %num;
MG_F2_N:
    add.u32 %saddr32, %saddr32, 4;
    setp.gt.u32 %p2, %ns, 3;
    @!%p2 bra MG_F3_N;
    ld.shared.f32 %alpha, [%saddr32];
    fma.rn.f32 %num, %l3, %alpha, %num;
MG_F3_N:
    add.u32 %saddr32, %saddr32, 4;
    setp.gt.u32 %p2, %ns, 4;
    @!%p2 bra MG_F4_N;
    ld.shared.f32 %alpha, [%saddr32];
    fma.rn.f32 %num, %l4, %alpha, %num;
MG_F4_N:
    add.u32 %saddr32, %saddr32, 4;
    setp.gt.u32 %p2, %ns, 5;
    @!%p2 bra MG_F5_N;
    ld.shared.f32 %alpha, [%saddr32];
    fma.rn.f32 %num, %l5, %alpha, %num;
MG_F5_N:
    add.u32 %saddr32, %saddr32, 4;
    setp.gt.u32 %p2, %ns, 6;
    @!%p2 bra MG_F6_N;
    ld.shared.f32 %alpha, [%saddr32];
    fma.rn.f32 %num, %l6, %alpha, %num;
MG_F6_N:
    add.u32 %saddr32, %saddr32, 4;
    setp.gt.u32 %p2, %ns, 7;
    @!%p2 bra MG_F7_N;
    ld.shared.f32 %alpha, [%saddr32];
    fma.rn.f32 %num, %l7, %alpha, %num;
MG_F7_N:

    // generic tail for ns > 8: continue s = 8..ns-1 in order
    // paddr already advanced past s=7 slot? No: paddr stopped at s=7's slot
    // only when the k=7 add was skipped; recompute to be safe: it currently
    // points at acc[s=7] when ns>7, or past the last loaded slot otherwise.
    // Advance once more so it always denotes the next split slot (s=8).
    add.u64 %paddr, %paddr, %sstride;
    mov.u32 %s, 8;
    mov.u32 %off32, s_a;
    add.u32 %off32, %off32, 32;       // s_a[8]
MG_S_LOOP:
    setp.ge.u32 %p2, %s, %ns;
    @%p2 bra MG_S_DONE;
    ld.shared.f32 %alpha, [%off32];
    ld.global.f32 %vv, [%paddr];
    fma.rn.f32 %num, %vv, %alpha, %num;
    add.u64 %paddr, %paddr, %sstride;
    add.u32 %s, %s, 1;
    add.u32 %off32, %off32, 4;
    bra MG_S_LOOP;
MG_S_DONE:
    mul.f32 %num, %num, %den;
    mul.lo.u32 %tmp, %qh, %hd;
    add.u32 %tmp, %tmp, %idx;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %out, %gaddr;
    st.global.f32 [%paddr], %num;
    add.u32 %idx, %idx, %nt;
    bra MG_D_LOOP;
MG_DONE:
    ret;
}

// ============================================================================
// 14. Argmax over f32 array -> packed u64 (ordered_float<<32 | ~idx), with
//     optional repetition penalty and banned-token mask.
//       p_counts: u32[vocab] occurrence counts of generated tokens (or NULL-ish
//                 buffer; read unconditionally, pass a zeroed buffer if unused)
//       p_ban:    device u32[5] = [nban, ban0, ban1, ban2, ban3] (nban<=4)
//       p_penalty: repetition penalty (1.0 = disabled; count>0 -> v>0?v/p:v*p)
//     Banned tokens and penalized tokens compete on adjusted value; packed
//     ordering (float bits, then ~idx) is preserved because adjustment happens
//     before packing.
//     Grid: (ceil(n / 2048), 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry argmax_f32(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_counts,
    .param .u64 p_ban,
    .param .u32 p_n,
    .param .f32 p_penalty
)
{
    .shared .u32 s_ban[5];
    .shared .align 8 .u64 s_blk_best[8];
    .reg .u64 %in, %out, %counts, %ban, %addr, %packed, %cur, %prev, %cmp, %key, %caddr, %baddr;
    .reg .u32 %n, %thr, %i, %j, %nv4, %stride, %stride4, %lane, %warp, %bi, %ri, %bbits, %t1, %t2;
    .reg .u32 %ord, %mask, %cnt, %nban, %b0, %b1, %b2, %b3, %sbase32, %saddr32, %soff32, %r_bid;
    .reg .f32 %v, %v0, %v1, %v2, %v3, %bv, %ov, %pen;
    .reg .pred %p, %p2;

    ld.param.u64 %in, [p_in];
    ld.param.u64 %out, [p_out];
    ld.param.u64 %counts, [p_counts];
    ld.param.u64 %ban, [p_ban];
    ld.param.u32 %n, [p_n];
    ld.param.f32 %pen, [p_penalty];

    mov.u32 %thr, %tid.x;
    mov.u32 %lane, %thr;
    and.b32 %lane, %lane, 31;
    shr.u32 %warp, %thr, 5;
    mov.u32 %mask, 0xffffffff;
    mov.u32 %stride, %nctaid.x;
    shl.b32 %stride, %stride, 8;    // gridDim.x * 256
    mov.u32 %r_bid, %ctaid.x;

    // ban list -> shared, broadcast to whole block
    setp.ne.u32 %p, %thr, 0;
    @%p bra AM_BAN_SKIP;
    ld.global.u32 %nban, [%ban];
    mov.u64 %baddr, %ban;
    add.u64 %baddr, %baddr, 4;
    ld.global.u32 %b0, [%baddr];
    add.u64 %baddr, %baddr, 4;
    ld.global.u32 %b1, [%baddr];
    add.u64 %baddr, %baddr, 4;
    ld.global.u32 %b2, [%baddr];
    add.u64 %baddr, %baddr, 4;
    ld.global.u32 %b3, [%baddr];
    // store to shared: s_ban[0]=nban, [1..4]=ids (32-bit smem addr)
    mov.u32 %sbase32, s_ban;
    st.shared.u32 [%sbase32], %nban;
    st.shared.u32 [%sbase32 + 4], %b0;
    st.shared.u32 [%sbase32 + 8], %b1;
    st.shared.u32 [%sbase32 + 12], %b2;
    st.shared.u32 [%sbase32 + 16], %b3;
AM_BAN_SKIP:
    bar.sync 0;
    mov.u32 %sbase32, s_ban;
    ld.shared.u32 %nban, [%sbase32];
    ld.shared.u32 %b0, [%sbase32 + 4];
    ld.shared.u32 %b1, [%sbase32 + 8];
    ld.shared.u32 %b2, [%sbase32 + 12];
    ld.shared.u32 %b3, [%sbase32 + 16];

    // local argmax (strictly-greater keeps lowest index on ties)
    mov.f32 %bv, -1.0e30;
    mov.u32 %bi, 0;

    // Fast vectorized path when nban == 0 && pen == 1.0
    setp.eq.u32 %p, %nban, 0;
    setp.eq.f32 %p2, %pen, 1.0;
    and.pred %p, %p, %p2;
    @!%p bra AM_SCALAR_START;

    shr.u32 %nv4, %n, 2;
    mov.u32 %stride4, %stride;       // gridDim.x * 256 float4 chunks = gridDim.x * 1024 floats
    mad.lo.u32 %j, %r_bid, 256, %thr;
AM_V4_LOOP:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra AM_V4_TAIL;
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %addr, %in, %addr;
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    shl.b32 %t1, %j, 2;
    setp.gt.f32 %p, %v0, %bv;
    @%p mov.f32 %bv, %v0;
    @%p mov.u32 %bi, %t1;
    add.u32 %t2, %t1, 1;
    setp.gt.f32 %p, %v1, %bv;
    @%p mov.f32 %bv, %v1;
    @%p mov.u32 %bi, %t2;
    add.u32 %t2, %t1, 2;
    setp.gt.f32 %p, %v2, %bv;
    @%p mov.f32 %bv, %v2;
    @%p mov.u32 %bi, %t2;
    add.u32 %t2, %t1, 3;
    setp.gt.f32 %p, %v3, %bv;
    @%p mov.f32 %bv, %v3;
    @%p mov.u32 %bi, %t2;
    add.u32 %j, %j, %stride4;
    bra AM_V4_LOOP;

AM_V4_TAIL:
    shl.b32 %t1, %nv4, 2;
    mad.lo.u32 %t2, %r_bid, 256, %thr;
    add.u32 %i, %t1, %t2;
    bra AM_LOOP;

AM_SCALAR_START:
    mad.lo.u32 %i, %r_bid, 256, %thr;   // global thread id = blockIdx*256 + tid
AM_LOOP:
    setp.ge.u32 %p, %i, %n;
    @%p bra AM_WARP;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %in, %addr;
    ld.global.f32 %v, [%addr];

    // repetition penalty fast-path: skip counts load when pen == 1.0
    setp.eq.f32 %p2, %pen, 1.0;
    @%p2 bra AM_BAN_CHECK;
    // repetition penalty: count>0 -> v>0 ? v/pen : v*pen
    cvt.u64.u32 %caddr, %i;
    shl.b64 %caddr, %caddr, 2;
    add.u64 %caddr, %counts, %caddr;
    ld.global.u32 %cnt, [%caddr];
    setp.ne.u32 %p2, %cnt, 0;
    @%p2 bra AM_PEN_CHECK;
    bra AM_BAN_CHECK;
AM_PEN_CHECK:
    setp.gt.f32 %p2, %v, 0.0;
    @%p2 bra AM_PEN_POS;
    mul.f32 %v, %v, %pen;
    bra AM_BAN_CHECK;
AM_PEN_POS:
    div.rn.f32 %v, %v, %pen;
AM_BAN_CHECK:
    // banned? -> -inf. Branchless 4-way compare (or.pred chain + single
    // branch). NOTE: match.any.sync is NOT usable here — AM_LOOP lanes exit
    // at different iterations (i >= n -> AM_WARP), so the warp is not
    // converged inside the loop and a full-mask match.any would be UB.
    setp.eq.u32 %p2, %nban, 0;
    @%p2 bra AM_CMP;
    setp.eq.u32 %p2, %i, %b0;
    setp.eq.u32 %p, %i, %b1;
    or.pred %p2, %p2, %p;
    setp.eq.u32 %p, %i, %b2;
    or.pred %p2, %p2, %p;
    setp.eq.u32 %p, %i, %b3;
    or.pred %p2, %p2, %p;
    @%p2 bra AM_BAN_HIT;
    bra AM_CMP;
AM_BAN_HIT:
    mov.f32 %v, -1.0e30;
AM_CMP:
    setp.gt.f32 %p, %v, %bv;
    @%p mov.f32 %bv, %v;
    @%p mov.u32 %bi, %i;
    add.u32 %i, %i, %stride;
    bra AM_LOOP;
AM_WARP:
    // warp max-reduce on value
    mov.f32 %v, %bv;
    shfl.sync.bfly.b32 %ov, %v, 16, 31, %mask;
    max.f32 %v, %v, %ov;
    shfl.sync.bfly.b32 %ov, %v, 8, 31, %mask;
    max.f32 %v, %v, %ov;
    shfl.sync.bfly.b32 %ov, %v, 4, 31, %mask;
    max.f32 %v, %v, %ov;
    shfl.sync.bfly.b32 %ov, %v, 2, 31, %mask;
    max.f32 %v, %v, %ov;
    shfl.sync.bfly.b32 %ov, %v, 1, 31, %mask;
    max.f32 %v, %v, %ov;
    // winner lanes keep bi, losers -> INF; then min-reduce idx
    mov.u32 %ri, 0x7fffffff;
    setp.eq.f32 %p, %bv, %v;
    @%p mov.u32 %ri, %bi;
    shfl.sync.bfly.b32 %t1, %ri, 16, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 8, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 4, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 2, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 1, 31, %mask;
    min.u32 %ri, %ri, %t1;

    // Reduce 8 warps inside block via s_blk_best[8] so only tid 0 does global CAS
    setp.ne.u32 %p, %lane, 0;
    @%p bra AM_BLK_BAR;

    // order float bits -> u32
    mov.b32 %bbits, %v;
    shr.s32 %t1, %bbits, 31;
    or.b32 %t1, %t1, 0x80000000;
    xor.b32 %ord, %bbits, %t1;
    // packed = ord<<32 | (0xFFFFFFFF - ri)
    cvt.u64.u32 %key, %ord;
    shl.b64 %key, %key, 32;
    mov.u32 %t2, 0x7fffffff;
    sub.u32 %t2, %t2, %ri;
    add.u32 %t2, %t2, 0x80000000;  // == 0xFFFFFFFF - ri (mod 2^32)
    cvt.u64.u32 %packed, %t2;
    add.u64 %packed, %key, %packed;

    mov.u32 %sbase32, s_blk_best;
    shl.b32 %soff32, %warp, 3;
    add.u32 %saddr32, %sbase32, %soff32;
    st.shared.u64 [%saddr32], %packed;

AM_BLK_BAR:
    bar.sync 0;
    setp.ne.u32 %p, %thr, 0;
    @%p bra AM_DONE;

    mov.u32 %sbase32, s_blk_best;
    ld.shared.u64 %packed, [%sbase32];
    ld.shared.u64 %cur, [%sbase32 + 8];
    max.u64 %packed, %packed, %cur;
    ld.shared.u64 %cur, [%sbase32 + 16];
    max.u64 %packed, %packed, %cur;
    ld.shared.u64 %cur, [%sbase32 + 24];
    max.u64 %packed, %packed, %cur;
    ld.shared.u64 %cur, [%sbase32 + 32];
    max.u64 %packed, %packed, %cur;
    ld.shared.u64 %cur, [%sbase32 + 40];
    max.u64 %packed, %packed, %cur;
    ld.shared.u64 %cur, [%sbase32 + 48];
    max.u64 %packed, %packed, %cur;
    ld.shared.u64 %cur, [%sbase32 + 56];
    max.u64 %packed, %packed, %cur;

    // CAS-max loop: only overwrite while packed > *out
    ld.global.u64 %cur, [%out];
AM_CAS:
    setp.le.u64 %p, %packed, %cur;
    @%p bra AM_DONE;
    mov.u64 %cmp, %cur;
    atom.global.cas.b64 %prev, [%out], %cmp, %packed;
    mov.u64 %cur, %prev;
    setp.ne.u64 %p2, %prev, %cmp;
    @%p2 bra AM_CAS;
AM_DONE:
    ret;
}

// ============================================================================
// 15. Bump occurrence count for the token produced by argmax_f32.
//     Reads packed u64 from p_tok (low32 = 0xFFFFFFFF - idx), atomically
//     increments counts[idx]. Launch AFTER argmax on the same stream.
//     Grid: (1,1,1), Block: (32,1,1)
// ============================================================================
.visible .entry token_count_bump(
    .param .u64 p_counts,
    .param .u64 p_tok
)
{
    .reg .u64 %counts, %tok, %caddr, %pk;
    .reg .u32 %idx, %thr, %old;
    .reg .pred %p;

    ld.param.u64 %counts, [p_counts];
    ld.param.u64 %tok, [p_tok];
    mov.u32 %thr, %tid.x;
    setp.ne.u32 %p, %thr, 0;
    @%p ret;

    ld.global.u64 %pk, [%tok];
    cvt.u32.u64 %idx, %pk;          // low 32 bits = 0xFFFFFFFF - token_id
    not.b32 %idx, %idx;             // -> token_id
    cvt.u64.u32 %caddr, %idx;
    shl.b64 %caddr, %caddr, 2;
    add.u64 %caddr, %counts, %caddr;
    atom.global.add.u32 %old, [%caddr], 1;
    ret;
}

// ============================================================================
// 14. Fused QK-RMSNorm + RoPE + KV-cache-write (single-token decode)
//     One block per head: grid = nq + nkv, block = head_dim/2 threads.
//     Blocks [0, nq)      : Q head -> per-head RMSNorm + RoPE (in place).
//     Blocks [nq, nq+nkv) : K head -> RMSNorm + RoPE, then writes the roped K
//                           AND the (unmodified) V head to the f16 KV cache
//                           at position `pos` from the iop buffer.
//     Requires: even head_dim, head_dim/2 threads, hd/64 warps <= 8.
// ============================================================================
.visible .entry qk_rope_kv_f16(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qw,
    .param .u64 p_kw,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_iop,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_max_seq,
    .param .f32 p_theta,
    .param .f32 p_eps
)
{
    .shared .f32 smem[8];
    .shared .f32 sinv;
    .reg .u64 %q, %k, %v, %qw, %kw, %kc, %vc, %iop, %base, %w;
    .reg .u64 %a0, %a1, %aw0, %aw1, %av0, %av1, %sbase, %off, %tmp64;
    .reg .u64 %dst0, %dst1;
    .reg .u32 %bid, %r_tid, %nq, %nkv, %hd, %half, %pos, %hidx, %lane, %warp, %nwarps, %mask;
    .reg .u32 %g0, %g1, %tmp, %mseq, %u0, %u1;
    .reg .f32 %theta, %eps, %sum, %other, %inv, %wt0, %wt1, %v0, %v1, %val;
    .reg .f32 %ftid, %fhd, %fpos, %exp, %lgt, %freq, %angle, %c, %s, %y0, %y1;
    .reg .f32 %vv0, %vv1;
    .reg .b16 %hk0, %hk1, %hv0, %hv1;
    .reg .pred %pis_q, %p;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %v, [p_v];
    ld.param.u64 %qw, [p_qw];
    ld.param.u64 %kw, [p_kw];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %iop, [p_iop];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %mseq, [p_max_seq];
    ld.param.f32 %theta, [p_theta];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %mask, 0xffffffff;
    ld.global.nc.u32 %pos, [%iop];
    // Context exhausted: skip norm/rope/KV-write entirely (avoids OOB cache write).
    setp.ge.u32 %p, %pos, %mseq;
    @%p bra FQK_DONE;
    shr.u32 %half, %hd, 1;

    // head selection: bid < nq -> Q, else K head (bid - nq)
    setp.lt.u32 %pis_q, %bid, %nq;
    @%pis_q bra FQK_Q;
    sub.u32 %hidx, %bid, %nq;
    mov.u64 %base, %k;
    mov.u64 %w, %kw;
    bra FQK_SEL;
FQK_Q:
    mov.u32 %hidx, %bid;
    mov.u64 %base, %q;
    mov.u64 %w, %qw;
FQK_SEL:

    // global element indices: g0 = hidx*hd + tid, g1 = g0 + half
    mul.lo.u32 %tmp, %hidx, %hd;
    add.u32 %g0, %tmp, %r_tid;
    add.u32 %g1, %g0, %half;
    cvt.u64.u32 %off, %g0;
    shl.b64 %off, %off, 2;
    add.u64 %a0, %base, %off;
    cvt.u64.u32 %off, %g1;
    shl.b64 %off, %off, 2;
    add.u64 %a1, %base, %off;

    ld.global.f32 %v0, [%a0];
    ld.global.f32 %v1, [%a1];
    mov.f32 %sum, 0.0;
    fma.rn.f32 %sum, %v0, %v0, %sum;
    fma.rn.f32 %sum, %v1, %v1, %sum;

    // ---- warp reduce ----
    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    shr.u32 %nwarps, %half, 5;
    setp.eq.u32 %p, %lane, 0;
    @%p bra FQK_SW;
    bra FQK_WC;
FQK_SW:
    cvt.u64.u32 %off, %warp;
    shl.b64 %off, %off, 2;
    mov.u64 %sbase, smem;
    add.u64 %sbase, %sbase, %off;
    st.shared.f32 [%sbase], %sum;
FQK_WC:
    bar.sync 0;
    setp.lt.u32 %p, %r_tid, 32;
    @!%p bra FQK_WINV;
    mov.f32 %sum, 0.0;
    setp.lt.u32 %p, %r_tid, %nwarps;
    @!%p bra FQK_W0;
    cvt.u64.u32 %off, %r_tid;
    shl.b64 %off, %off, 2;
    mov.u64 %sbase, smem;
    add.u64 %sbase, %sbase, %off;
    ld.shared.f32 %sum, [%sbase];
FQK_W0:
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra FQK_WINV;
    cvt.rn.f32.u32 %val, %hd;
    div.rn.f32 %val, %sum, %val;
    add.f32 %val, %val, %eps;
    rsqrt.approx.f32 %inv, %val;
    st.shared.f32 [sinv], %inv;
FQK_WINV:
    bar.sync 0;
    ld.shared.f32 %inv, [sinv];

    // ---- apply norm: y = x * inv_rms * w (in-place) ----
    cvt.u64.u32 %off, %r_tid;
    shl.b64 %off, %off, 2;
    add.u64 %aw0, %w, %off;
    cvt.u64.u32 %off, %half;
    add.u32 %tmp, %r_tid, %half;
    cvt.u64.u32 %off, %tmp;
    shl.b64 %off, %off, 2;
    add.u64 %aw1, %w, %off;
    ld.global.f32 %wt0, [%aw0];
    ld.global.f32 %wt1, [%aw1];
    mul.f32 %y0, %v0, %inv;
    mul.f32 %y0, %y0, %wt0;
    mul.f32 %y1, %v1, %inv;
    mul.f32 %y1, %y1, %wt1;

    // ---- RoPE on pair (tid, tid+half) ----
    cvt.rn.f32.u32 %ftid, %r_tid;
    cvt.rn.f32.u32 %fhd, %hd;
    rcp.approx.f32 %fhd, %fhd;
    mul.f32 %fhd, %fhd, -2.0;
    mul.f32 %exp, %ftid, %fhd;
    lg2.approx.f32 %lgt, %theta;
    mul.f32 %exp, %exp, %lgt;
    ex2.approx.f32 %freq, %exp;
    cvt.rn.f32.u32 %fpos, %pos;
    mul.f32 %angle, %fpos, %freq;
    cos.approx.f32 %c, %angle;
    sin.approx.f32 %s, %angle;

    // keep normed pair, then rope: y0' = n0*c - n1*s ; y1' = n0*s + n1*c
    mov.f32 %vv0, %y0;
    mov.f32 %vv1, %y1;
    mul.f32 %y0, %vv0, %c;
    neg.f32 %val, %vv1;
    fma.rn.f32 %y0, %val, %s, %y0;
    mul.f32 %y1, %vv0, %s;
    fma.rn.f32 %y1, %vv1, %c, %y1;
    st.global.cs.f32 [%a0], %y0;
    st.global.cs.f32 [%a1], %y1;

    // Q heads done; K heads also write roped-K + raw-V to the f16 cache
    @%pis_q bra FQK_DONE;

    // cache elem idx: base = (hidx*max_seq + pos)*hd ; e0 = base+tid, e1 = e0+half
    mul.lo.u32 %tmp, %hidx, %mseq;
    add.u32 %tmp, %tmp, %pos;
    mul.lo.u32 %tmp, %tmp, %hd;
    add.u32 %u0, %tmp, %r_tid;
    add.u32 %u1, %u0, %half;

    // kc dst addrs (byte = idx*2)
    cvt.u64.u32 %off, %u0;
    shl.b64 %off, %off, 1;
    add.u64 %dst0, %kc, %off;
    cvt.u64.u32 %off, %u1;
    shl.b64 %off, %off, 1;
    add.u64 %dst1, %kc, %off;
    cvt.rn.f16.f32 %hk0, %y0;
    cvt.rn.f16.f32 %hk1, %y1;
    st.global.u16 [%dst0], %hk0;
    st.global.u16 [%dst1], %hk1;

    // v raw loads via original buffer indices g0/g1 (still intact)
    cvt.u64.u32 %off, %g0;
    shl.b64 %off, %off, 2;
    add.u64 %av0, %v, %off;
    cvt.u64.u32 %off, %g1;
    shl.b64 %off, %off, 2;
    add.u64 %av1, %v, %off;
    ld.global.f32 %vv0, [%av0];
    ld.global.f32 %vv1, [%av1];
    cvt.rn.f16.f32 %hv0, %vv0;
    cvt.rn.f16.f32 %hv1, %vv1;

    // vc dst addrs (reuse a0/a1)
    cvt.u64.u32 %off, %u0;
    shl.b64 %off, %off, 1;
    add.u64 %a0, %vc, %off;
    cvt.u64.u32 %off, %u1;
    shl.b64 %off, %off, 1;
    add.u64 %a1, %vc, %off;
    st.global.u16 [%a0], %hv0;
    st.global.u16 [%a1], %hv1;

FQK_DONE:
    ret;
}

// ============================================================================
// 20. GPU-side embed_q4_fwb_f32: dequantize row `tok_id = !(*p_tok_dev)` from
//     warp-packed Q4_FWB lm_head directly into `out[cols]`.
//     Grid: (cols / 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry embed_q4_fwb_f32(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_tok_dev,
    .param .u32 p_cols
)
{
    .reg .u64 %out, %w, %tdev, %base, %addr, %off;
    .reg .u32 %cols, %r_tid, %s, %tok, %g, %r, %nsup, %lane, %sub, %sb, %word, %q, %sh, %pr, %hf;
    .reg .b16 %sh16;
    .reg .f32 %sc, %qf, %val;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %tdev, [p_tok_dev];
    ld.param.u32 %cols, [p_cols];

    ld.global.u32 %tok, [%tdev];
    not.b32 %tok, %tok;
    shr.u32 %g, %tok, 2;
    and.b32 %r, %tok, 3;

    shr.u32 %nsup, %cols, 8;
    mov.u32 %s, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %sub, %r_tid, 5;

    // pair-packed: n_pairs = (nsup+1)>>1 ; pair = s>>1 ; half = s&1
    // pair-slot base = w + (g*npairs + pair) * 1152
    add.u32 %q, %nsup, 1;
    shr.u32 %q, %q, 1;
    shr.u32 %pr, %s, 1;
    and.b32 %hf, %s, 1;
    mad.lo.u32 %sh, %g, %q, %pr;
    cvt.u64.u32 %base, %sh;
    mul.lo.u64 %base, %base, 1152;
    add.u64 %base, %w, %base;

    // scale = *(u16*)(base + 1024 + h*64 + r*16 + sb*2), where sb = lane >> 2
    shr.u32 %sb, %lane, 2;
    shl.b32 %q, %sb, 1;
    shl.b32 %sh, %r, 4;
    add.u32 %sh, %sh, %q;
    shl.b32 %q, %hf, 6;
    add.u32 %sh, %sh, %q;
    add.u32 %sh, %sh, 1024;
    cvt.u64.u32 %off, %sh;
    add.u64 %addr, %base, %off;
    ld.global.u16 %sh16, [%addr];
    cvt.f32.f16 %sc, %sh16;

    // word = *(u32*)(base + h*512 + lane*16 + r*4)  (lane-major packed layout)
    shl.b32 %q, %lane, 4;
    shl.b32 %sh, %r, 2;
    add.u32 %sh, %sh, %q;
    shl.b32 %q, %hf, 9;
    add.u32 %sh, %sh, %q;
    cvt.u64.u32 %off, %sh;
    add.u64 %addr, %base, %off;
    ld.global.u32 %word, [%addr];

    shl.b32 %sh, %sub, 2;
    shr.u32 %q, %word, %sh;
    and.b32 %q, %q, 15;
    cvt.rn.f32.u32 %qf, %q;
    sub.f32 %qf, %qf, 8.0;
    mul.f32 %val, %qf, %sc;

    // out[s*256 + lane*8 + sub] = val
    shl.b32 %sh, %s, 8;
    shl.b32 %q, %lane, 3;
    add.u32 %sh, %sh, %q;
    add.u32 %sh, %sh, %sub;
    cvt.u64.u32 %off, %sh;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %out, %off;
    st.global.f32 [%addr], %val;
    ret;
}

// ============================================================================
// 21. Small F32 GEMV for MoE router: y[rows] = W[rows, cols] * x[cols]
//     Grid: (rows, 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry gemv_f32_f32(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
)
{
    .shared .f32 smem[4];
    .reg .u64 %y, %w, %x, %row_base, %wa, %xa, %off;
    .reg .u32 %rows, %cols, %r_tid, %row, %i, %lane, %warp, %mask;
    .reg .f32 %acc, %wv, %xv, %other;
    .reg .pred %p;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p, %row, %rows;
    @%p bra RF32_DONE;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %mask, 0xffffffff;
    mul.wide.u32 %off, %row, %cols;
    shl.b64 %off, %off, 2;
    add.u64 %row_base, %w, %off;

    mov.f32 %acc, 0.0;
    mov.u32 %i, %r_tid;
RF32_LOOP:
    setp.ge.u32 %p, %i, %cols;
    @%p bra RF32_RED;
    cvt.u64.u32 %off, %i;
    shl.b64 %off, %off, 2;
    add.u64 %wa, %row_base, %off;
    add.u64 %xa, %x, %off;
    ld.global.f32 %wv, [%wa];
    ld.global.nc.f32 %xv, [%xa];
    fma.rn.f32 %acc, %wv, %xv, %acc;
    add.u32 %i, %i, 128;
    bra RF32_LOOP;

RF32_RED:
    shfl.sync.bfly.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    setp.ne.u32 %p, %lane, 0;
    @%p bra RF32_BAR;
    .reg .u32 %saddr32, %soff32;
    mov.u32 %saddr32, smem;
    shl.b32 %soff32, %warp, 2;
    add.u32 %saddr32, %saddr32, %soff32;
    st.shared.f32 [%saddr32], %acc;
RF32_BAR:
    bar.sync 0;
    setp.ne.u32 %p, %r_tid, 0;
    @%p bra RF32_DONE;
    ld.shared.f32 %acc, [smem];
    ld.shared.f32 %other, [smem + 4];
    add.f32 %acc, %acc, %other;
    ld.shared.f32 %other, [smem + 8];
    add.f32 %acc, %acc, %other;
    ld.shared.f32 %other, [smem + 12];
    add.f32 %acc, %acc, %other;
    cvt.u64.u32 %off, %row;
    shl.b64 %off, %off, 2;
    add.u64 %wa, %y, %off;
    st.global.f32 [%wa], %acc;
RF32_DONE:
    ret;
}

// ============================================================================
// 22. Device-indexed weighted_add_indexed_f32: out[i] += exp_w[k_idx] * a[i]
// ============================================================================
.visible .entry weighted_add_indexed_f32(
    .param .u64 p_out,
    .param .u64 p_a,
    .param .u64 p_exp_w,
    .param .u32 p_k_idx,
    .param .u32 p_n
)
{
    .reg .u64 %out, %a, %ew, %addr, %off;
    .reg .u32 %k_idx, %n, %i, %bidx;
    .reg .f32 %w, %va, %vo;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %a, [p_a];
    ld.param.u64 %ew, [p_exp_w];
    ld.param.u32 %k_idx, [p_k_idx];
    ld.param.u32 %n, [p_n];

    mov.u32 %i, %tid.x;
    mov.u32 %bidx, %ctaid.x;
    mad.lo.u32 %i, %bidx, 256, %i;
    setp.ge.u32 %p, %i, %n;
    @%p bra WAI_DONE;

    cvt.u64.u32 %off, %k_idx;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %ew, %off;
    ld.global.f32 %w, [%addr];

    cvt.u64.u32 %off, %i;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %a, %off;
    ld.global.f32 %va, [%addr];
    add.u64 %addr, %out, %off;
    ld.global.f32 %vo, [%addr];
    fma.rn.f32 %vo, %w, %va, %vo;
    st.global.f32 [%addr], %vo;
WAI_DONE:
    ret;
}

// ============================================================================
// 23. Split-K warp-packed Q4_FWB GEMV with atomic residual accumulation:
//     y[row] += W[row,:] * x[:]  (Grid.z = split_k; NO zeroing or res read!)
//     Grid: (rows.div_ceil(16), 1, split_k), Block: (128, 1, 1)
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mrp_splitk_add(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u32 p_split_k
)
{
    .reg .u64 %y, %w, %x, %rb0, %w_ptr, %s_ptr;
    .reg .u64 %x_addr, %y_addr, %off, %rs64, %laneoff, %t64, %off32u;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %split_k, %kz;
    .reg .u32 %s, %s_end, %chunk, %row0, %row_s, %pk0, %pk1, %pk2, %pk3, %q, %sb, %xi, %suboff;
    .reg .u32 %off32, %mask;
    .reg .f16 %scale_h;
    .reg .f32 %scal, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3;
    .reg .f32 %blk, %fq, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %other;
    .reg .pred %p, %pv0, %pv1, %pv2, %pv3;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u32 %split_k, [p_split_k];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %kz, %ctaid.z;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    shl.b32 %row0, %wg, 2;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra SKA_DONE;

    // Split [0, n_super) across ctaid.z
    add.u32 %q, %n_super, %split_k;
    sub.u32 %q, %q, 1;
    div.u32 %chunk, %q, %split_k;
    mul.lo.u32 %s, %kz, %chunk;
    add.u32 %s_end, %s, %chunk;
    min.u32 %s_end, %s_end, %n_super;
    setp.ge.u32 %p, %s, %s_end;
    @%p bra SKA_DONE;

    // group stride = n_pairs * 1152, n_pairs = ceil(n_super/2) (pair-packed)
    add.u32 %q, %n_super, 1;
    shr.u32 %q, %q, 1;
    mul.wide.u32 %rs64, %q, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    cvt.u64.u32 %laneoff, %lane;
    shl.b64 %laneoff, %laneoff, 4;

    // Advance running pointers to superblock %s
    mul.wide.u32 %off, %s, 576;
    add.u64 %w_ptr, %rb0, %laneoff;
    add.u64 %w_ptr, %w_ptr, %off;

    shr.u32 %q, %lane, 3;
    mad.lo.u32 %q, %q, 16, 512;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %off32u, %q;
    add.u64 %s_ptr, %rb0, %off32u;
    add.u64 %s_ptr, %s_ptr, %off;

    shl.b32 %xi, %s, 8;
    mad.lo.u32 %xi, %lane, 8, %xi;
    cvt.u64.u32 %off32u, %xi;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %x_addr, %x, %off32u;

    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;

    shr.u32 %row_s, %lane, 3;
    add.u32 %row_s, %row_s, %row0;

SKA_LOOP:
    setp.ge.u32 %p, %s, %s_end;
    @%p bra SKA_REDUCE;

    // pair-packed fixups for superblock s: packed = w_ptr - (s&1)*64,
    // scale = s_ptr + 512 - (s&1)*512
    and.b32 %off32, %s, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    sub.u64 %off, %w_ptr, %t64;
    ld.global.cg.L2::256B.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%off];

    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %s_ptr, 512;
    sub.u64 %off, %off, %t64;
    setp.lt.u32 %p, %row_s, %rows;
    mov.f32 %scal, 0.0;
    @%p ld.global.cg.b16 %scale_h, [%off];
    @%p cvt.f32.f16 %scal, %scale_h;

    mov.u32 %mask, 0xffffffff;
    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    ld.global.nc.L2::128B.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr];
    ld.global.nc.L2::128B.v4.f32 {%x4, %x5, %x6, %x7}, [%x_addr + 16];

    add.f32 %scal, %x0, %x1;
    add.f32 %scal, %scal, %x2;
    add.f32 %scal, %scal, %x3;
    add.f32 %scal, %scal, %x4;
    add.f32 %scal, %scal, %x5;
    add.f32 %scal, %scal, %x6;
    add.f32 %scal, %scal, %x7;
    mul.f32 %other, %scal, -8.0;

    @!%pv0 bra SKA_R1;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk0, 0x0f; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc0, %fq, %sc0, %acc0;
SKA_R1:
    @!%pv1 bra SKA_R2;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk1, 0x0f; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc1, %fq, %sc1, %acc1;
SKA_R2:
    @!%pv2 bra SKA_R3;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk2, 0x0f; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk2, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk2, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk2, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk2, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk2, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk2, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk2, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc2, %fq, %sc2, %acc2;
SKA_R3:
    @!%pv3 bra SKA_NEXT;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk3, 0x0f; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk3, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk3, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk3, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk3, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk3, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk3, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk3, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc3, %fq, %sc3, %acc3;
SKA_NEXT:
    add.u32 %s, %s, 1;
    add.u64 %w_ptr, %w_ptr, 576;
    add.u64 %s_ptr, %s_ptr, 576;
    add.u64 %x_addr, %x_addr, 1024;
    bra SKA_LOOP;

SKA_REDUCE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;  add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;  add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;  add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;  add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra SKA_R1D;
    @!%pv0 bra SKA_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    red.global.add.f32 [%y_addr], %acc0;
SKA_R1D:
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;  add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;  add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;  add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;  add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra SKA_R2D;
    @!%pv1 bra SKA_R2D;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    red.global.add.f32 [%y_addr], %acc1;
SKA_R2D:
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;  add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;  add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;  add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;  add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra SKA_R3D;
    @!%pv2 bra SKA_R3D;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    red.global.add.f32 [%y_addr], %acc2;
SKA_R3D:
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;  add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;  add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;  add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;  add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra SKA_DONE;
    @!%pv3 bra SKA_DONE;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    red.global.add.f32 [%y_addr], %acc3;
SKA_DONE:
    ret;
}

// ============================================================================
// 24. Exact GPU Q4_K embedding lookup: dequantize row `tok = !(*tok_dev)`
//     from raw Q4_K `embd_raw` (144B/256 elems) directly into `out[cols]`.
//     100% bit-identical to CPU `dequant_q4_k_block` -> zero host-GPU embed!
//     Grid: (cols / 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry embed_q4_k_f32(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_tok_dev,
    .param .u32 p_cols
)
{
    .reg .u64 %out, %w, %tdev, %blk, %addr, %off;
    .reg .u32 %cols, %r_tid, %s, %tok, %nb, %sb, %j, %l, %is0, %b0, %b1, %b2, %sc_q, %mn_q, %qbyte, %qval;
    .reg .b16 %h16;
    .reg .f32 %d, %dmin, %sc, %mn, %qf, %val;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %tdev, [p_tok_dev];
    ld.param.u32 %cols, [p_cols];

    ld.global.u32 %tok, [%tdev];
    not.b32 %tok, %tok;
    shr.u32 %nb, %cols, 8;
    mov.u32 %s, %ctaid.x;
    mov.u32 %r_tid, %tid.x;

    // blk = w + (tok * nb + s) * 144
    mad.lo.u32 %j, %tok, %nb, %s;
    cvt.u64.u32 %off, %j;
    mul.lo.u64 %off, %off, 144;
    add.u64 %blk, %w, %off;

    ld.global.u16 %h16, [%blk];
    cvt.f32.f16 %d, %h16;
    ld.global.u16 %h16, [%blk + 2];
    cvt.f32.f16 %dmin, %h16;

    // subblock sb = r_tid >> 5 (0..7); j = sb >> 1 (0..3); hi_nibble = sb & 1
    shr.u32 %sb, %r_tid, 5;
    shr.u32 %j, %sb, 1;
    and.b32 %l, %r_tid, 31;

    setp.lt.u32 %p, %sb, 4;
    @!%p bra EQ4K_HI_SC;
    add.u32 %is0, %sb, 4;
    cvt.u64.u32 %off, %is0; add.u64 %addr, %blk, %off; ld.global.u8 %b0, [%addr];
    and.b32 %sc_q, %b0, 63;
    add.u32 %is0, %sb, 8;
    cvt.u64.u32 %off, %is0; add.u64 %addr, %blk, %off; ld.global.u8 %b1, [%addr];
    and.b32 %mn_q, %b1, 63;
    bra EQ4K_SC_DONE;
EQ4K_HI_SC:
    // sc = (scales[sb+4] & 0xF) | ((scales[sb-4] >> 6) << 4)
    // mn = (scales[sb+4] >> 4)  | ((scales[sb]   >> 6) << 4)
    add.u32 %is0, %sb, 8;
    cvt.u64.u32 %off, %is0; add.u64 %addr, %blk, %off; ld.global.u8 %b0, [%addr];
    cvt.u64.u32 %off, %sb;  add.u64 %addr, %blk, %off; ld.global.u8 %b1, [%addr];
    add.u32 %is0, %sb, 4;
    cvt.u64.u32 %off, %is0; add.u64 %addr, %blk, %off; ld.global.u8 %b2, [%addr];
    and.b32 %sc_q, %b0, 15;
    shr.u32 %b1, %b1, 6;
    shl.b32 %b1, %b1, 4;
    or.b32 %sc_q, %sc_q, %b1;
    shr.u32 %mn_q, %b0, 4;
    shr.u32 %b2, %b2, 6;
    shl.b32 %b2, %b2, 4;
    or.b32 %mn_q, %mn_q, %b2;
EQ4K_SC_DONE:
    cvt.rn.f32.u32 %qf, %sc_q;
    mul.f32 %sc, %d, %qf;
    cvt.rn.f32.u32 %qf, %mn_q;
    mul.f32 %mn, %dmin, %qf;

    // qbyte = blk[16 + j*32 + l]
    shl.b32 %is0, %j, 5;
    add.u32 %is0, %is0, %l;
    add.u32 %is0, %is0, 16;
    cvt.u64.u32 %off, %is0;
    add.u64 %addr, %blk, %off;
    ld.global.u8 %qbyte, [%addr];
    and.b32 %is0, %sb, 1;
    setp.eq.u32 %p, %is0, 0;
    @%p and.b32 %qval, %qbyte, 15;
    @!%p shr.u32 %qval, %qbyte, 4;

    cvt.rn.f32.u32 %qf, %qval;
    mul.f32 %val, %sc, %qf;
    sub.f32 %val, %val, %mn;

    shl.b32 %is0, %s, 8;
    add.u32 %is0, %is0, %r_tid;
    cvt.u64.u32 %off, %is0;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %out, %off;
    st.global.f32 [%addr], %val;
    ret;
}

// ============================================================================
// 25. GPU iop_step_bump: increments iop[0] (pos) and iop[1] (seq_len) by 1
//     on device so Multi-Step Unrolled CUDA Graph advances KV position without
//     host roundtrip! Grid: (1,1,1), Block: (1,1,1)
// ============================================================================
.visible .entry iop_step_bump(
    .param .u64 p_iop
)
{
    .reg .u64 %iop;
    .reg .u32 %a, %b;
    ld.param.u64 %iop, [p_iop];
    ld.global.u32 %a, [%iop];
    ld.global.u32 %b, [%iop + 4];
    add.u32 %a, %a, 1;
    add.u32 %b, %b, 1;
    st.global.u32 [%iop], %a;
    st.global.u32 [%iop + 4], %b;
    ret;
}

// ============================================================================
// 26. GPU store_tok_at: ring[idx] = !((uint32)tok_dev[0])
//     Grid: (1,1,1), Block: (1,1,1)
// ============================================================================
.visible .entry store_tok_at(
    .param .u64 p_ring,
    .param .u64 p_tok_dev,
    .param .u32 p_idx
)
{
    .reg .u64 %ring, %tdev, %off;
    .reg .u32 %idx, %tok;
    ld.param.u64 %ring, [p_ring];
    ld.param.u64 %tdev, [p_tok_dev];
    ld.param.u32 %idx, [p_idx];
    ld.global.u32 %tok, [%tdev];
    not.b32 %tok, %tok;
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %ring, %ring, %off;
    st.global.u32 [%ring], %tok;
    ret;
}

// ============================================================================
// 26b. Fused decode epilogue for the unrolled CUDA graph: replaces the
//      per-step memset + store_tok_at + iop_step_bump trio with ONE kernel.
//        p_src:     u64 argmax CAS-result buffer (packed u64). Read, copied
//                   to p_tok_dev, then reset to 0 so the NEXT step's argmax
//                   CAS loop starts from a clean slate (no memset needed).
//        p_tok_dev: u64 embed token slot <- packed result; the next step's
//                   embed_q4_k reads the low u32 (!idx) from here.
//        p_ring:    u32[graph_batch] output token ring (raw token ids).
//        p_idx:     u32 ring slot for this step.
//        p_iop:     u32[2] pos/seq_len, both += 1.
//        p_counts:  u64 repetition-penalty counts buffer, or 0 to skip.
//                   When non-zero, counts[token] is atomically bumped here,
//                   fusing token_count_bump into this kernel (saves one
//                   graph node per decode step when rep-penalty is on).
//     Grid: (1,1,1), Block: (32,1,1); only thread 0 does work.
// ============================================================================
.visible .entry tok_step_epilogue(
    .param .u64 p_src,
    .param .u64 p_tok_dev,
    .param .u64 p_ring,
    .param .u32 p_idx,
    .param .u64 p_iop,
    .param .u64 p_counts
)
{
    .reg .u64 %src, %tdev, %ring, %iop, %off, %pk, %zero, %counts, %caddr;
    .reg .u32 %idx, %tok, %pos, %slen, %thr, %old;
    .reg .pred %p;

    mov.u32 %thr, %tid.x;
    setp.ne.u32 %p, %thr, 0;
    @%p ret;

    ld.param.u64 %src, [p_src];
    ld.param.u64 %tdev, [p_tok_dev];
    ld.param.u64 %ring, [p_ring];
    ld.param.u64 %iop, [p_iop];
    ld.param.u32 %idx, [p_idx];
    ld.param.u64 %counts, [p_counts];

    // packed result -> tok_dev (next embed) and ring (host readback),
    // then reset the argmax target so the next step needs no memset.
    ld.global.u64 %pk, [%src];
    st.global.u64 [%tdev], %pk;
    mov.u64 %zero, 0;
    st.global.u64 [%src], %zero;

    cvt.u32.u64 %tok, %pk;          // low32 = 0xFFFFFFFF - token_id
    not.b32 %tok, %tok;             // -> token_id
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %ring, %ring, %off;
    st.global.u32 [%ring], %tok;

    // fused token_count_bump: counts==0 disables (rep-penalty off)
    setp.eq.u64 %p, %counts, 0;
    @%p bra TSE_NO_BUMP;
    cvt.u64.u32 %off, %tok;
    shl.b64 %off, %off, 2;
    add.u64 %caddr, %counts, %off;
    atom.global.add.u32 %old, [%caddr], 1;
TSE_NO_BUMP:

    ld.global.nc.u32 %pos, [%iop];
    ld.global.nc.u32 %slen, [%iop + 4];
    add.u32 %pos, %pos, 1;
    add.u32 %slen, %slen, 1;
    st.global.u32 [%iop], %pos;
    st.global.u32 [%iop + 4], %slen;
    ret;
}

// ============================================================================
// 20. Indexed Q4_FWB Warp-Packed GEMV for CUDA-Graph MoE:
//     Reads expert_id = *(u32*)(p_exp_idx + p_k_slot * 4), offsets weight base
//     by eid * p_exp_stride, then runs pipelined quant_gemv_q4_fwb_mrp math.
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mrp_indexed(
    .param .u64 p_y,
    .param .u64 p_w_base,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_exp_idx,
    .param .u32 p_k_slot,
    .param .u64 p_exp_stride,
    .param .u64 p_res,
    .param .u64 p_y_stride,
    .param .u64 p_x_stride
)
{
    .reg .u64 %y, %w, %x, %res, %rb0, %a0, %saddr, %x_addr, %y_addr, %off, %rs64, %t64, %off32u, %eidx_ptr, %estride;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %s, %k_slot, %eid;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3;
    .reg .u32 %pk0n, %pk1n, %pk2n, %pk3n;
    .reg .u32 %pk0nn, %pk1nn, %pk2nn, %pk3nn;
    .reg .u32 %pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn;
    .reg .u32 %q, %sb, %suboff, %off32, %mask;
    .reg .f16 %scale_h, %scale_hn, %scale_hnn;
    .reg .f32 %scal, %scaln, %scalnn, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3;
    .reg .f32 %blk, %fq, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %other;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3, %pn;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w_base];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %eidx_ptr, [p_exp_idx];
    ld.param.u32 %k_slot, [p_k_slot];
    ld.param.u64 %estride, [p_exp_stride];
    ld.param.u64 %res, [p_res];

    mov.u32 %r_bid, %ctaid.y;
    add.u32 %k_slot, %k_slot, %r_bid;
    cvt.u64.u32 %off, %r_bid;
    ld.param.u64 %t64, [p_y_stride];
    mul.lo.u64 %t64, %t64, %off;
    add.u64 %y, %y, %t64;
    ld.param.u64 %t64, [p_x_stride];
    mul.lo.u64 %t64, %t64, %off;
    add.u64 %x, %x, %t64;

    cvt.u64.u32 %t64, %k_slot;
    shl.b64 %t64, %t64, 2;
    add.u64 %eidx_ptr, %eidx_ptr, %t64;
    ld.global.u32 %eid, [%eidx_ptr];
    cvt.u64.u32 %t64, %eid;
    mul.lo.u64 %off, %t64, %estride;
    add.u64 %w, %w, %off;

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    mad.lo.u32 %row0, %wg, 4, 0;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra IFWB_DONE;

    // group base: rb0 = w + wg * (n_pairs * 1152), n_pairs = ceil(n_super/2)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %rb0, %t64;

    shl.b32 %q, %lane, 3;
    cvt.u64.u32 %t64, %q;
    shl.b64 %t64, %t64, 2;
    add.u64 %x_addr, %x, %t64;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.u32 %mask, 0xffffffff;

    // Prime iteration-0..2 weight/scale loads (depth-3 pipeline) so three
    // superblocks of DRAM traffic are in flight. Same addressing expressions
    // as the loop body. Pair-packed: packed addr for superblock t =
    // a0_t - (t&1)*64, scale addr = saddr_t + 512 - (t&1)*512.
    setp.lt.u32 %pn, %s, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%a0];
    @%pn ld.global.cs.b16 %scale_h, [%saddr + 512];
    mov.f32 %scal, 0.0;
    @%ps cvt.f32.f16 %scal, %scale_h;

    add.u32 %off32, %s, 1;
    setp.lt.u32 %pn, %off32, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0n, %pk1n, %pk2n, %pk3n}, [%a0 + 512];
    @%pn ld.global.cs.b16 %scale_hn, [%saddr + 576];
    mov.f32 %scaln, 0.0;
    @%ps cvt.f32.f16 %scaln, %scale_hn;

    add.u32 %off32, %s, 2;
    setp.lt.u32 %pn, %off32, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0nn, %pk1nn, %pk2nn, %pk3nn}, [%a0 + 1152];
    @%pn ld.global.cs.b16 %scale_hnn, [%saddr + 1664];
    mov.f32 %scalnn, 0.0;
    @%ps cvt.f32.f16 %scalnn, %scale_hnn;

IFWB_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra IFWB_REDUCE;

    // Software prefetch depth-3: issue superblock s+3's weights + scale now.
    add.u32 %off32, %s, 3;
    setp.lt.u32 %pn, %off32, %n_super;
    and.b32 %off32, %off32, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %a0, 1728;
    sub.u64 %off, %off, %t64;
    @%pn ld.global.cs.v4.u32 {%pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 2240;
    sub.u64 %off, %off, %t64;
    @%pn ld.global.cs.b16 %scale_hnn, [%off];

    ld.global.nc.L2::128B.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr];
    ld.global.nc.L2::128B.v4.f32 {%x4, %x5, %x6, %x7}, [%x_addr + 16];

IFWB_COMPUTE:
    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    add.f32 %scal, %x0, %x1;
    add.f32 %blk, %x2, %x3;
    add.f32 %fq, %x4, %x5;
    add.f32 %other, %x6, %x7;
    add.f32 %scal, %scal, %blk;
    add.f32 %fq, %fq, %other;
    add.f32 %scal, %scal, %fq;
    mul.f32 %other, %scal, -8.0;

    @!%pv0 bra IFWB_R1;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk0, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc0, %fq, %sc0, %acc0;
IFWB_R1:
    @!%pv1 bra IFWB_R2;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk1, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc1, %fq, %sc1, %acc1;
IFWB_R2:
    @!%pv2 bra IFWB_R3;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk2, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk2, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk2, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk2, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk2, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk2, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk2, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk2, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc2, %fq, %sc2, %acc2;
IFWB_R3:
    @!%pv3 bra IFWB_NEXT;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk3, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk3, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk3, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk3, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk3, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk3, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk3, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk3, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc3, %fq, %sc3, %acc3;
IFWB_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 1024;
    add.u32 %s, %s, 1;
    // Rotate depth-3 pipeline: cur<-nxt<-nn<-nnn.
    mov.u32 %pk0, %pk0n;
    mov.u32 %pk1, %pk1n;
    mov.u32 %pk2, %pk2n;
    mov.u32 %pk3, %pk3n;
    mov.u32 %pk0n, %pk0nn;
    mov.u32 %pk1n, %pk1nn;
    mov.u32 %pk2n, %pk2nn;
    mov.u32 %pk3n, %pk3nn;
    mov.u32 %pk0nn, %pk0nnn;
    mov.u32 %pk1nn, %pk1nnn;
    mov.u32 %pk2nn, %pk2nnn;
    mov.u32 %pk3nn, %pk3nnn;
    mov.f32 %scal, %scaln;
    mov.f32 %scaln, %scalnn;
    mov.f32 %scalnn, 0.0;
    @%ps cvt.f32.f16 %scalnn, %scale_hnn;
    bra IFWB_LOOP;

IFWB_REDUCE:
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra IFWB_R1D;
    @!%pv0 bra IFWB_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra IFWB_R0S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc0, %acc0, %blk;
IFWB_R0S:
    st.global.f32 [%y_addr], %acc0;
IFWB_R1D:
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra IFWB_R2D;
    @!%pv1 bra IFWB_R2D;
    add.u32 %q, %row0, 1;
    cvt.u64.u32 %off32u, %q;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra IFWB_R1S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc1, %acc1, %blk;
IFWB_R1S:
    st.global.f32 [%y_addr], %acc1;
IFWB_R2D:
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra IFWB_R3D;
    @!%pv2 bra IFWB_R3D;
    add.u32 %q, %row0, 2;
    cvt.u64.u32 %off32u, %q;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra IFWB_R2S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc2, %acc2, %blk;
IFWB_R2S:
    st.global.f32 [%y_addr], %acc2;
IFWB_R3D:
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra IFWB_DONE;
    @!%pv3 bra IFWB_DONE;
    add.u32 %q, %row0, 3;
    cvt.u64.u32 %off32u, %q;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra IFWB_R3S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc3, %acc3, %blk;
IFWB_R3S:
    st.global.f32 [%y_addr], %acc3;
IFWB_DONE:
    ret;
}

// ============================================================================
// 21. BailingMoeV3 Sigmoid + Group-Limited Top-K Router
// ============================================================================
.visible .entry moe_topk_bailing_f32(
    .param .u64 p_indices,
    .param .u64 p_weights,
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u32 p_n_experts,
    .param .u32 p_top_k,
    .param .u32 p_n_group,
    .param .u32 p_topk_group,
    .param .f32 p_scale
)
{
    .shared .f32 s_sig[256];
    .shared .f32 s_rt[256];
    .shared .f32 s_grp[32];
    .shared .u32 s_gmask[32];

    .reg .u64 %indices, %weights, %logits, %bias, %addr, %ai, %aw;
    .reg .u32 %r_tid, %warp, %lane, %n_exp, %topk, %ngrp, %topg, %gs, %i, %j, %g, %k, %best_i, %gm;
    .reg .u32 %mask, %ri, %t1, %win_l, %li, %g_base;
    .reg .u32 %sb_sig, %sb_rt, %sb_grp, %sb_gm, %saddr, %soff;
    .reg .f32 %scale, %val, %bv, %m0, %m1, %lm0, %lm1, %gv, %lv, %best_v, %sum, %ov;
    .reg .pred %p, %p2, %p_gs32;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %mask, 0xffffffff;

    ld.param.u64 %indices, [p_indices];
    ld.param.u64 %weights, [p_weights];
    ld.param.u64 %logits, [p_logits];
    ld.param.u64 %bias, [p_bias];
    ld.param.u32 %n_exp, [p_n_experts];
    ld.param.u32 %topk, [p_top_k];
    ld.param.u32 %ngrp, [p_n_group];
    ld.param.u32 %topg, [p_topk_group];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %sb_sig, s_sig;
    mov.u32 %sb_rt, s_rt;
    mov.u32 %sb_grp, s_grp;
    mov.u32 %sb_gm, s_gmask;
    div.u32 %gs, %n_exp, %ngrp;

    // 1. scores = sigmoid(logits), routing = scores + bias (32-lane parallel, stride 32)
    mov.u32 %i, %r_tid;
MB_SIG:
    setp.lt.u32 %p, %i, %n_exp;
    @!%p bra MB_SIG_DONE;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %ai, %logits, %addr;
    ld.global.f32 %val, [%ai];
    neg.f32 %val, %val;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %val, %val;
    add.f32 %val, %val, 1.0;
    rcp.approx.f32 %val, %val;
    shl.b32 %soff, %i, 2;
    add.u32 %saddr, %sb_sig, %soff;
    st.shared.f32 [%saddr], %val;
    setp.ne.u64 %p2, %bias, 0;
    mov.f32 %bv, 0.0;
    @%p2 add.u64 %aw, %bias, %addr;
    @%p2 ld.global.f32 %bv, [%aw];
    add.f32 %val, %val, %bv;
    add.u32 %saddr, %sb_rt, %soff;
    st.shared.f32 [%saddr], %val;
    add.u32 %i, %i, 128;
    bra MB_SIG;

MB_SIG_DONE:
    bar.sync 0;

    // 2. Group scoring: sum of top-2 rt values per group; warp w handles
    //    groups g = w, w+4, ... (4 warps in parallel)
    mov.u32 %g, %warp;
MB_G_LOOP:
    setp.lt.u32 %p, %g, %ngrp;
    @!%p bra MB_TOPG;
    mov.f32 %lm0, -1.0e30;
    mov.f32 %lm1, -1.0e30;
    mul.lo.u32 %g_base, %g, %gs;
    mov.u32 %j, %lane;
MB_G_INNER:
    setp.lt.u32 %p2, %j, %gs;
    @!%p2 bra MB_G_REDUCE;
    add.u32 %i, %g_base, %j;
    shl.b32 %soff, %i, 2;
    add.u32 %saddr, %sb_rt, %soff;
    ld.shared.f32 %val, [%saddr];
    setp.gt.f32 %p2, %val, %lm0;
    @%p2 mov.f32 %lm1, %lm0;
    @%p2 mov.f32 %lm0, %val;
    @%p2 bra MB_G_NEXT;
    setp.gt.f32 %p2, %val, %lm1;
    @%p2 mov.f32 %lm1, %val;
MB_G_NEXT:
    add.u32 %j, %j, 32;
    bra MB_G_INNER;

MB_G_REDUCE:
    // Warp max -> m0
    mov.f32 %m0, %lm0;
    shfl.sync.bfly.b32 %ov, %m0, 16, 31, %mask;
    max.f32 %m0, %m0, %ov;
    shfl.sync.bfly.b32 %ov, %m0, 8, 31, %mask;
    max.f32 %m0, %m0, %ov;
    shfl.sync.bfly.b32 %ov, %m0, 4, 31, %mask;
    max.f32 %m0, %m0, %ov;
    shfl.sync.bfly.b32 %ov, %m0, 2, 31, %mask;
    max.f32 %m0, %m0, %ov;
    shfl.sync.bfly.b32 %ov, %m0, 1, 31, %mask;
    max.f32 %m0, %m0, %ov;

    // Lowest lane matching m0 replaces its lm0 with lm1
    mov.u32 %ri, 0x7fffffff;
    setp.eq.f32 %p2, %lm0, %m0;
    @%p2 mov.u32 %ri, %lane;
    shfl.sync.bfly.b32 %t1, %ri, 16, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 8, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 4, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 2, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 1, 31, %mask;
    min.u32 %win_l, %ri, %t1;

    setp.eq.u32 %p2, %lane, %win_l;
    @%p2 mov.f32 %lm0, %lm1;

    // Warp max -> m1
    mov.f32 %m1, %lm0;
    shfl.sync.bfly.b32 %ov, %m1, 16, 31, %mask;
    max.f32 %m1, %m1, %ov;
    shfl.sync.bfly.b32 %ov, %m1, 8, 31, %mask;
    max.f32 %m1, %m1, %ov;
    shfl.sync.bfly.b32 %ov, %m1, 4, 31, %mask;
    max.f32 %m1, %m1, %ov;
    shfl.sync.bfly.b32 %ov, %m1, 2, 31, %mask;
    max.f32 %m1, %m1, %ov;
    shfl.sync.bfly.b32 %ov, %m1, 1, 31, %mask;
    max.f32 %m1, %m1, %ov;

    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra MB_G_CONT;
    add.f32 %val, %m0, %m1;
    shl.b32 %soff, %g, 2;
    add.u32 %saddr, %sb_grp, %soff;
    st.shared.f32 [%saddr], %val;
    add.u32 %saddr, %sb_gm, %soff;
    mov.u32 %gm, 0;
    st.shared.u32 [%saddr], %gm;
MB_G_CONT:
    add.u32 %g, %g, 4;
    bra MB_G_LOOP;

MB_TOPG:
    bar.sync 0;

    // 3. Select top topk_group groups (warp 0 only; other warps wait at
    //    the MB_MASK barrier). Inside warp 0, %r_tid == lane.
    setp.ne.u32 %p, %warp, 0;
    @%p bra MB_MASK;
    mov.f32 %gv, -1.0e30;
    setp.lt.u32 %p, %r_tid, %ngrp;
    @!%p bra MB_TOPG_INIT_DONE;
    shl.b32 %soff, %r_tid, 2;
    add.u32 %saddr, %sb_grp, %soff;
    ld.shared.f32 %gv, [%saddr];
MB_TOPG_INIT_DONE:
    mov.u32 %k, 0;
MB_TOPG_LOOP:
    setp.lt.u32 %p, %k, %topg;
    @!%p bra MB_MASK;

    mov.f32 %best_v, %gv;
    shfl.sync.bfly.b32 %ov, %best_v, 16, 31, %mask;
    max.f32 %best_v, %best_v, %ov;
    shfl.sync.bfly.b32 %ov, %best_v, 8, 31, %mask;
    max.f32 %best_v, %best_v, %ov;
    shfl.sync.bfly.b32 %ov, %best_v, 4, 31, %mask;
    max.f32 %best_v, %best_v, %ov;
    shfl.sync.bfly.b32 %ov, %best_v, 2, 31, %mask;
    max.f32 %best_v, %best_v, %ov;
    shfl.sync.bfly.b32 %ov, %best_v, 1, 31, %mask;
    max.f32 %best_v, %best_v, %ov;

    mov.u32 %ri, 0x7fffffff;
    setp.eq.f32 %p2, %gv, %best_v;
    @%p2 mov.u32 %ri, %r_tid;
    shfl.sync.bfly.b32 %t1, %ri, 16, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 8, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 4, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 2, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 1, 31, %mask;
    min.u32 %best_i, %ri, %t1;

    setp.ne.u32 %p2, %r_tid, %best_i;
    @%p2 bra MB_TOPG_NEXT;
    mov.f32 %gv, -1.0e30;
    shl.b32 %soff, %best_i, 2;
    add.u32 %saddr, %sb_gm, %soff;
    mov.u32 %gm, 1;
    st.shared.u32 [%saddr], %gm;
MB_TOPG_NEXT:
    add.u32 %k, %k, 1;
    bra MB_TOPG_LOOP;

MB_MASK:
    bar.sync 0;

    // 4. Zero out disallowed experts (stride 128 across 4 warps)
    setp.eq.u32 %p_gs32, %gs, 32;
    mov.u32 %i, %r_tid;
MB_MASK_LOOP:
    setp.lt.u32 %p, %i, %n_exp;
    @!%p bra MB_TOPK;
    @%p_gs32 shr.u32 %g, %i, 5;
    @!%p_gs32 div.u32 %g, %i, %gs;
    shl.b32 %soff, %g, 2;
    add.u32 %saddr, %sb_gm, %soff;
    ld.shared.u32 %gm, [%saddr];
    setp.eq.u32 %p2, %gm, 0;
    @!%p2 bra MB_MASK_NEXT;
    shl.b32 %soff, %i, 2;
    add.u32 %saddr, %sb_rt, %soff;
    mov.f32 %val, -1.0e30;
    st.shared.f32 [%saddr], %val;
MB_MASK_NEXT:
    add.u32 %i, %i, 128;
    bra MB_MASK_LOOP;

MB_TOPK:
    bar.sync 0;

    // 5. Select top_k experts via warp-parallel shfl.sync.bfly max (lowest index on ties)
    mov.f32 %sum, 0.0;
    mov.u32 %k, 0;
MB_TOPK_LOOP:
    setp.lt.u32 %p, %k, %topk;
    @!%p bra MB_NORM;

    mov.f32 %lv, -1.0e30;
    mov.u32 %li, 0x7fffffff;
    mov.u32 %i, %lane;
MB_TOPK_SCAN:
    setp.lt.u32 %p2, %i, %n_exp;
    @!%p2 bra MB_TOPK_RED;
    shl.b32 %soff, %i, 2;
    add.u32 %saddr, %sb_rt, %soff;
    ld.shared.f32 %val, [%saddr];
    setp.gt.f32 %p2, %val, %lv;
    @%p2 mov.f32 %lv, %val;
    @%p2 mov.u32 %li, %i;
    add.u32 %i, %i, 32;
    bra MB_TOPK_SCAN;

MB_TOPK_RED:
    mov.f32 %best_v, %lv;
    shfl.sync.bfly.b32 %ov, %best_v, 16, 31, %mask;
    max.f32 %best_v, %best_v, %ov;
    shfl.sync.bfly.b32 %ov, %best_v, 8, 31, %mask;
    max.f32 %best_v, %best_v, %ov;
    shfl.sync.bfly.b32 %ov, %best_v, 4, 31, %mask;
    max.f32 %best_v, %best_v, %ov;
    shfl.sync.bfly.b32 %ov, %best_v, 2, 31, %mask;
    max.f32 %best_v, %best_v, %ov;
    shfl.sync.bfly.b32 %ov, %best_v, 1, 31, %mask;
    max.f32 %best_v, %best_v, %ov;

    mov.u32 %ri, 0x7fffffff;
    setp.eq.f32 %p2, %lv, %best_v;
    @%p2 mov.u32 %ri, %li;
    shfl.sync.bfly.b32 %t1, %ri, 16, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 8, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 4, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 2, 31, %mask;
    min.u32 %ri, %ri, %t1;
    shfl.sync.bfly.b32 %t1, %ri, 1, 31, %mask;
    min.u32 %best_i, %ri, %t1;

    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra MB_TOPK_SYNC;
    shl.b32 %soff, %best_i, 2;
    add.u32 %saddr, %sb_rt, %soff;
    mov.f32 %val, -1.0e30;
    st.shared.f32 [%saddr], %val;
    add.u32 %saddr, %sb_sig, %soff;
    ld.shared.f32 %val, [%saddr];
    cvt.u64.u32 %addr, %k;
    shl.b64 %addr, %addr, 2;
    add.u64 %ai, %indices, %addr;
    add.u64 %aw, %weights, %addr;
    st.global.u32 [%ai], %best_i;
    st.global.f32 [%aw], %val;
    add.f32 %sum, %sum, %val;
MB_TOPK_SYNC:
    bar.sync 0;
    add.u32 %k, %k, 1;
    bra MB_TOPK_LOOP;

MB_NORM:
    setp.ne.u32 %p, %lane, 0;
    @%p bra MB_NORM_BCAST;
    add.f32 %sum, %sum, 1.0e-20;
    rcp.approx.f32 %val, %sum;
    mul.f32 %scale, %scale, %val;
MB_NORM_BCAST:
    shfl.sync.idx.b32 %scale, %scale, 0, 31, %mask;
    mov.u32 %k, %lane;
MB_NORM_LOOP:
    setp.lt.u32 %p, %k, %topk;
    @!%p bra MB_DONE;
    cvt.u64.u32 %addr, %k;
    shl.b64 %addr, %addr, 2;
    add.u64 %aw, %weights, %addr;
    ld.global.f32 %val, [%aw];
    mul.f32 %val, %val, %scale;
    st.global.f32 [%aw], %val;
    add.u32 %k, %k, 32;
    bra MB_NORM_LOOP;
MB_DONE:
    ret;
}

// ============================================================================
// 22. KDA Causal 1D Short Convolution (kernel=4) + SiLU + State Shift
//     state: f32[dim, 3], weight: f32[dim, 4]
// ============================================================================
.visible .entry conv1d_silu_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_state,
    .param .u64 p_w,
    .param .u32 p_dim
)
{
    .reg .u64 %out, %x, %st, %w, %addr, %off;
    .reg .u32 %c, %dim, %tmp;
    .reg .f32 %s0, %s1, %s2, %xv, %w0, %w1, %w2, %w3, %acc, %e;
    .reg .pred %p;

    mov.u32 %c, %ctaid.x;
    mov.u32 %tmp, %tid.x;
    mad.lo.u32 %c, %c, 256, %tmp;
    ld.param.u32 %dim, [p_dim];
    setp.ge.u32 %p, %c, %dim;
    @%p bra CV_DONE;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %st, [p_state];
    ld.param.u64 %w, [p_w];

    cvt.u64.u32 %off, %c;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %x, %off;
    ld.global.f32 %xv, [%addr];

    mul.lo.u32 %tmp, %c, 3;
    cvt.u64.u32 %off, %tmp;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %st, %off;
    ld.global.f32 %s0, [%addr];
    ld.global.f32 %s1, [%addr + 4];
    ld.global.f32 %s2, [%addr + 8];
    st.global.f32 [%addr], %s1;
    st.global.f32 [%addr + 4], %s2;
    st.global.f32 [%addr + 8], %xv;

    cvt.u64.u32 %off, %c;
    shl.b64 %off, %off, 4;
    add.u64 %addr, %w, %off;
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];

    mul.f32 %acc, %w0, %s0;
    fma.rn.f32 %acc, %w1, %s1, %acc;
    fma.rn.f32 %acc, %w2, %s2, %acc;
    fma.rn.f32 %acc, %w3, %xv, %acc;

    // silu(acc) = acc / (1 + exp(-acc))
    neg.f32 %e, %acc;
    mul.f32 %e, %e, 1.44269504;
    ex2.approx.f32 %e, %e;
    add.f32 %e, %e, 1.0;
    rcp.approx.f32 %e, %e;
    mul.f32 %acc, %acc, %e;

    cvt.u64.u32 %off, %c;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %out, %off;
    st.global.f32 [%addr], %acc;
CV_DONE:
    ret;
}

// ============================================================================
// 23. KDA Recurrent Step (hd=128): Grid=(n_heads,1,1), Block=(128,1,1)
//     State S[h, row=0..127, col=0..127]
// ============================================================================
.visible .entry kda_step_f32(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_g,
    .param .u64 p_beta,
    .param .u64 p_a_log,
    .param .u64 p_dt_bias,
    .param .u64 p_state,
    .param .f32 p_inv_sqrt_hd,
    .param .f32 p_lower_bound
)
{
    .shared .f32 s_q[128];
    .shared .f32 s_k[128];
    .shared .f32 s_a[128];
    .shared .f32 s_rq[4];
    .shared .f32 s_rk[4];
    .shared .f32 s_beta;

    .reg .u64 %out, %q_ptr, %k_ptr, %v_ptr, %g_ptr, %beta_ptr, %alog_ptr, %dt_ptr, %st_ptr, %addr, %row_addr;
    .reg .u32 %h, %t, %idx, %warp, %lane, %r, %mask, %sb, %saddr, %soff;
    .reg .f32 %qv, %kv, %vv, %gv, %dtv, %alog, %lb, %inv_sd, %nq, %nk, %other, %scq, %sck, %alpha;
    .reg .f32 %beta, %vhat, %delta, %sv, %outv;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %q_ptr, [p_q];
    ld.param.u64 %k_ptr, [p_k];
    ld.param.u64 %v_ptr, [p_v];
    ld.param.u64 %g_ptr, [p_g];
    ld.param.u64 %beta_ptr, [p_beta];
    ld.param.u64 %alog_ptr, [p_a_log];
    ld.param.u64 %dt_ptr, [p_dt_bias];
    ld.param.u64 %st_ptr, [p_state];
    ld.param.f32 %inv_sd, [p_inv_sqrt_hd];
    ld.param.f32 %lb, [p_lower_bound];

    mov.u32 %h, %ctaid.x;
    mov.u32 %t, %tid.x;
    mad.lo.u32 %idx, %h, 128, %t;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;

    add.u64 %row_addr, %q_ptr, %addr;
    ld.global.f32 %qv, [%row_addr];
    add.u64 %row_addr, %k_ptr, %addr;
    ld.global.f32 %kv, [%row_addr];
    add.u64 %row_addr, %v_ptr, %addr;
    ld.global.f32 %vv, [%row_addr];
    add.u64 %row_addr, %g_ptr, %addr;
    ld.global.f32 %gv, [%row_addr];
    add.u64 %row_addr, %dt_ptr, %addr;
    ld.global.f32 %dtv, [%row_addr];
    add.f32 %gv, %gv, %dtv;

    // L2 norm reduction for q and k across 128 threads (4 warps)
    mul.f32 %nq, %qv, %qv;
    mul.f32 %nk, %kv, %kv;
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %nq, 16, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 16, 31, %mask;
    add.f32 %nk, %nk, %other;
    shfl.sync.bfly.b32 %other, %nq, 8, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 8, 31, %mask;
    add.f32 %nk, %nk, %other;
    shfl.sync.bfly.b32 %other, %nq, 4, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 4, 31, %mask;
    add.f32 %nk, %nk, %other;
    shfl.sync.bfly.b32 %other, %nq, 2, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 2, 31, %mask;
    add.f32 %nk, %nk, %other;
    shfl.sync.bfly.b32 %other, %nq, 1, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 1, 31, %mask;
    add.f32 %nk, %nk, %other;

    and.b32 %lane, %t, 31;
    shr.u32 %warp, %t, 5;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra KDA_BAR0;
    shl.b32 %soff, %warp, 2;
    mov.u32 %sb, s_rq;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %nq;
    mov.u32 %sb, s_rk;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %nk;
KDA_BAR0:
    bar.sync 0;

    // Every thread sums 4 warp partials
    ld.shared.f32 %nq, [s_rq];
    ld.shared.f32 %other, [s_rq + 4];
    add.f32 %nq, %nq, %other;
    ld.shared.f32 %other, [s_rq + 8];
    add.f32 %nq, %nq, %other;
    ld.shared.f32 %other, [s_rq + 12];
    add.f32 %nq, %nq, %other;

    ld.shared.f32 %nk, [s_rk];
    ld.shared.f32 %other, [s_rk + 4];
    add.f32 %nk, %nk, %other;
    ld.shared.f32 %other, [s_rk + 8];
    add.f32 %nk, %nk, %other;
    ld.shared.f32 %other, [s_rk + 12];
    add.f32 %nk, %nk, %other;

    add.f32 %nq, %nq, 1.0e-12;
    add.f32 %nk, %nk, 1.0e-12;
    rsqrt.approx.f32 %scq, %nq;
    rsqrt.approx.f32 %sck, %nk;
    mul.f32 %scq, %scq, %inv_sd;
    mul.f32 %qv, %qv, %scq;
    mul.f32 %kv, %kv, %sck;

    shl.b32 %soff, %t, 2;
    mov.u32 %sb, s_q;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %qv;
    mov.u32 %sb, s_k;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %kv;

    // safe_gate: alpha = exp(lower_bound * sigmoid(ssm_a[h] * (g + dt_bias)))
    // Note: GGUF/FWB ssm_a already stores exp(A_log)!
    cvt.u64.u32 %addr, %h;
    shl.b64 %addr, %addr, 2;
    add.u64 %row_addr, %alog_ptr, %addr;
    ld.global.f32 %alog, [%row_addr];
    mul.f32 %gv, %gv, %alog;
    neg.f32 %gv, %gv;
    mul.f32 %gv, %gv, 1.44269504;
    ex2.approx.f32 %gv, %gv;
    add.f32 %gv, %gv, 1.0;
    rcp.approx.f32 %gv, %gv;
    mul.f32 %gv, %lb, %gv;
    mul.f32 %gv, %gv, 1.44269504;
    ex2.approx.f32 %alpha, %gv;
    mov.u32 %sb, s_a;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %alpha;

    setp.eq.u32 %p, %t, 0;
    @!%p bra KDA_BAR1;
    add.u64 %row_addr, %beta_ptr, %addr;
    ld.global.f32 %beta, [%row_addr];
    neg.f32 %beta, %beta;
    mul.f32 %beta, %beta, 1.44269504;
    ex2.approx.f32 %beta, %beta;
    add.f32 %beta, %beta, 1.0;
    rcp.approx.f32 %beta, %beta;
    st.shared.f32 [s_beta], %beta;
KDA_BAR1:
    bar.sync 0;

    ld.shared.f32 %beta, [s_beta];
    // state base = p_state + h * (128*128*4) + t * 4
    mul.lo.u32 %idx, %h, 16384;
    add.u32 %idx, %idx, %t;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %st_ptr, %st_ptr, %addr;

    // Pass 1: decay S rows and compute v_hat[t] = sum_r (S[r,t] * alpha[r]) * k[r]
    mov.f32 %vhat, 0.0;
    mov.u32 %r, 0;
    mov.u64 %row_addr, %st_ptr;
KDA_PASS1:
    setp.lt.u32 %p, %r, 128;
    @!%p bra KDA_DELTA;
    shl.b32 %soff, %r, 2;
    mov.u32 %sb, s_a;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %alpha, [%saddr];
    mov.u32 %sb, s_k;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %sck, [%saddr];
    ld.global.f32 %sv, [%row_addr];
    mul.f32 %sv, %sv, %alpha;
    st.global.f32 [%row_addr], %sv;
    fma.rn.f32 %vhat, %sv, %sck, %vhat;
    add.u64 %row_addr, %row_addr, 512;
    add.u32 %r, %r, 1;
    bra KDA_PASS1;

KDA_DELTA:
    sub.f32 %delta, %vv, %vhat;
    mul.f32 %delta, %delta, %beta;

    // Pass 2: S[r,t] += k[r] * delta; out[t] = sum_r S[r,t] * q[r]
    mov.f32 %outv, 0.0;
    mov.u32 %r, 0;
    mov.u64 %row_addr, %st_ptr;
KDA_PASS2:
    setp.lt.u32 %p, %r, 128;
    @!%p bra KDA_WRITE;
    shl.b32 %soff, %r, 2;
    mov.u32 %sb, s_k;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %sck, [%saddr];
    mov.u32 %sb, s_q;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %scq, [%saddr];
    ld.global.f32 %sv, [%row_addr];
    fma.rn.f32 %sv, %sck, %delta, %sv;
    st.global.f32 [%row_addr], %sv;
    fma.rn.f32 %outv, %sv, %scq, %outv;
    add.u64 %row_addr, %row_addr, 512;
    add.u32 %r, %r, 1;
    bra KDA_PASS2;

KDA_WRITE:
    mad.lo.u32 %idx, %h, 128, %t;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %row_addr, %out, %addr;
    st.global.f32 [%row_addr], %outv;
    ret;
}

// ============================================================================
// 24. Per-Head RMSNorm * Sigmoid(g): Grid=(n_heads,1,1), Block=(hd,1,1)
// ============================================================================
.visible .entry rmsnorm_gated_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_g,
    .param .u64 p_w,
    .param .u32 p_hd,
    .param .f32 p_eps
)
{
    .shared .f32 s_red[4];
    .reg .u64 %out, %x, %g, %w, %addr, %ax;
    .reg .u32 %h, %t, %hd, %idx, %warp, %lane, %mask, %sb, %saddr, %soff;
    .reg .f32 %eps, %xv, %gv, %wv, %sum, %other, %inv_rms, %fn;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %g, [p_g];
    ld.param.u64 %w, [p_w];
    ld.param.u32 %hd, [p_hd];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %h, %ctaid.x;
    mov.u32 %t, %tid.x;
    mad.lo.u32 %idx, %h, %hd, %t;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;

    add.u64 %ax, %x, %addr;
    ld.global.f32 %xv, [%ax];
    add.u64 %ax, %g, %addr;
    ld.global.f32 %gv, [%ax];
    cvt.u64.u32 %ax, %t;
    shl.b64 %ax, %ax, 2;
    add.u64 %ax, %w, %ax;
    ld.global.f32 %wv, [%ax];

    mul.f32 %sum, %xv, %xv;
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    and.b32 %lane, %t, 31;
    shr.u32 %warp, %t, 5;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra RG_BAR;
    shl.b32 %soff, %warp, 2;
    mov.u32 %sb, s_red;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %sum;
RG_BAR:
    bar.sync 0;

    ld.shared.f32 %sum, [s_red];
    ld.shared.f32 %other, [s_red + 4];
    add.f32 %sum, %sum, %other;
    ld.shared.f32 %other, [s_red + 8];
    add.f32 %sum, %sum, %other;
    ld.shared.f32 %other, [s_red + 12];
    add.f32 %sum, %sum, %other;

    cvt.rn.f32.u32 %fn, %hd;
    div.rn.f32 %sum, %sum, %fn;
    add.f32 %sum, %sum, %eps;
    rsqrt.approx.f32 %inv_rms, %sum;

    mul.f32 %xv, %xv, %inv_rms;
    mul.f32 %xv, %xv, %wv;
    neg.f32 %gv, %gv;
    mul.f32 %gv, %gv, 1.44269504;
    ex2.approx.f32 %gv, %gv;
    add.f32 %gv, %gv, 1.0;
    rcp.approx.f32 %gv, %gv;
    mul.f32 %xv, %xv, %gv;

    add.u64 %ax, %out, %addr;
    st.global.f32 [%ax], %xv;
    ret;
}

// ============================================================================
// 25. Interleaved RoPE (2i, 2i+1) on arbitrary head stride + offset
//     Grid=(n_heads, 1, 1), Block=(rot_dim/2, 1, 1)
// ============================================================================
.visible .entry rope_interleave_f32(
    .param .u64 p_vec,
    .param .u32 p_head_stride,
    .param .u32 p_offset,
    .param .u32 p_rot_dim,
    .param .u64 p_iop,
    .param .f32 p_theta
)
{
    .reg .u64 %vec, %iop, %addr;
    .reg .u32 %h, %i, %hs, %off_e, %rot, %pos, %idx;
    .reg .f32 %theta, %exp_f, %freq, %c, %s, %x0, %x1, %y0, %y1, %l2t;
    .reg .pred %p;

    ld.param.u64 %vec, [p_vec];
    ld.param.u32 %hs, [p_head_stride];
    ld.param.u32 %off_e, [p_offset];
    ld.param.u32 %rot, [p_rot_dim];
    ld.param.u64 %iop, [p_iop];
    ld.param.f32 %theta, [p_theta];

    mov.u32 %h, %ctaid.x;
    mov.u32 %i, %tid.x;
    shl.b32 %idx, %i, 1;
    setp.ge.u32 %p, %idx, %rot;
    @%p bra RI_DONE;

    ld.global.nc.u32 %pos, [%iop];
    // freq = pos * 2^(-log2(theta) * (2i / rot_dim))
    lg2.approx.f32 %l2t, %theta;
    cvt.rn.f32.u32 %exp_f, %idx;
    cvt.rn.f32.u32 %freq, %rot;
    rcp.approx.f32 %freq, %freq;
    mul.f32 %freq, %freq, -1.0;
    mul.f32 %exp_f, %exp_f, %freq;
    mul.f32 %exp_f, %exp_f, %l2t;
    ex2.approx.f32 %freq, %exp_f;
    cvt.rn.f32.u32 %exp_f, %pos;
    mul.f32 %freq, %exp_f, %freq;
    cos.approx.f32 %c, %freq;
    sin.approx.f32 %s, %freq;

    mad.lo.u32 %idx, %h, %hs, %off_e;
    shl.b32 %h, %i, 1;
    add.u32 %idx, %idx, %h;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %vec, %addr;
    ld.global.f32 %x0, [%addr];
    ld.global.f32 %x1, [%addr + 4];
    mul.f32 %y0, %x0, %c;
    neg.f32 %exp_f, %s;
    fma.rn.f32 %y0, %x1, %exp_f, %y0;
    mul.f32 %y1, %x1, %c;
    fma.rn.f32 %y1, %x0, %s, %y1;
    st.global.cs.f32 [%addr], %y0;
    st.global.cs.f32 [%addr + 4], %y1;
RI_DONE:
    ret;
}

// ============================================================================
// 26. Batched Per-Head F32 GEMV for MLA W_kb / W_vb:
//     Grid=(ceil(out_dim/4), n_heads, 1), Block=(128, 1, 1)
// ============================================================================
.visible .entry batched_gemv_f32(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim,
    .param .u32 p_y_stride,
    .param .u32 p_x_stride,
    .param .u32 p_x_off
)
{
    .reg .u64 %y, %w, %x, %waddr, %xaddr, %yaddr, %off;
    .reg .u32 %row, %h, %warp, %lane, %outd, %ind, %ys, %xs, %xoff, %k, %mask;
    .reg .f32 %acc, %wv, %xv, %other;
    .reg .pred %p;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %outd, [p_out_dim];
    ld.param.u32 %ind, [p_in_dim];
    ld.param.u32 %ys, [p_y_stride];
    ld.param.u32 %xs, [p_x_stride];
    ld.param.u32 %xoff, [p_x_off];

    mov.u32 %k, %tid.x;
    shr.u32 %warp, %k, 5;
    and.b32 %lane, %k, 31;
    mov.u32 %row, %ctaid.x;
    mad.lo.u32 %row, %row, 4, %warp;
    mov.u32 %h, %ctaid.y;
    setp.ge.u32 %p, %row, %outd;
    @%p bra BG_DONE;

    // w_off = ((h * outd) + row) * ind
    mad.lo.u32 %k, %h, %outd, %row;
    mul.wide.u32 %off, %k, %ind;
    shl.b64 %off, %off, 2;
    add.u64 %waddr, %w, %off;

    // x_base = h * xs + xoff
    mad.lo.u32 %k, %h, %xs, %xoff;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 2;
    add.u64 %xaddr, %x, %off;

    mov.f32 %acc, 0.0;
    mov.u32 %k, %lane;
BG_LOOP:
    setp.lt.u32 %p, %k, %ind;
    @!%p bra BG_RED;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 2;
    add.u64 %yaddr, %waddr, %off;
    ld.global.f32 %wv, [%yaddr];
    add.u64 %yaddr, %xaddr, %off;
    ld.global.f32 %xv, [%yaddr];
    fma.rn.f32 %acc, %wv, %xv, %acc;
    add.u32 %k, %k, 32;
    bra BG_LOOP;

BG_RED:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra BG_DONE;
    mad.lo.u32 %k, %h, %ys, %row;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 2;
    add.u64 %yaddr, %y, %off;
    st.global.f32 [%yaddr], %acc;
BG_DONE:
    ret;
}

// ============================================================================
// 27. Absorbed MLA Attention (kv_heads=1, k_dim=576, v_dim=512) + KV Write
//     mla_kv_write_f16: copies f32 kv[0..576] -> f16 k_cache[pos * 576]
// ============================================================================
.visible .entry mla_kv_write_f16(
    .param .u64 p_kc,
    .param .u64 p_kv,
    .param .u32 p_dim,
    .param .u64 p_iop,
    .param .u32 p_max_seq
)
{
    .reg .u64 %kc, %kv, %iop, %addr;
    .reg .u32 %d, %dim, %pos, %idx, %mseq;
    .reg .f32 %v;
    .reg .f16 %vh;
    .reg .pred %p;

    mov.u32 %d, %ctaid.x;
    mov.u32 %idx, %tid.x;
    mad.lo.u32 %d, %d, 256, %idx;
    ld.param.u32 %dim, [p_dim];
    setp.ge.u32 %p, %d, %dim;
    @%p bra MKW_DONE;

    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %kv, [p_kv];
    ld.param.u64 %iop, [p_iop];
    ld.param.u32 %mseq, [p_max_seq];
    ld.global.u32 %pos, [%iop];

    // Context exhausted: never write past the KV cache allocation.
    setp.ge.u32 %p, %pos, %mseq;
    @%p bra MKW_DONE;

    cvt.u64.u32 %addr, %d;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %kv, %addr;
    ld.global.f32 %v, [%addr];
    cvt.rn.f16.f32 %vh, %v;

    mad.lo.u32 %idx, %pos, %dim, %d;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %kc, %addr;
    st.global.b16 [%addr], %vh;
MKW_DONE:
    ret;
}

.visible .entry mla_attn_f16(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u32 p_k_dim,
    .param .u32 p_v_dim,
    .param .u64 p_iop,
    .param .f32 p_inv_sqrt_d,
    .param .u32 p_max_seq
)
{
    .shared .f32 s_q[576];
    .shared .f32 s_acc[512];
    .shared .f32 s_red[8];
    .shared .f32 s_alpha;
    .shared .f32 s_beta;
    .shared .f32 s_m;
    .shared .f32 s_l;

    .reg .u64 %out, %q, %kc, %iop, %addr, %taddr;
    .reg .u32 %h, %r_tid, %kd, %vd, %seq, %t, %d, %warp, %lane, %mask, %sb, %saddr, %soff, %ms;
    .reg .f32 %inv_sd, %qv, %kv, %score, %other, %m_old, %m_new, %alpha, %beta, %l_old, %accv, %den;
    .reg .f16 %kh;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %q, [p_q];
    ld.param.u64 %kc, [p_kc];
    ld.param.u32 %kd, [p_k_dim];
    ld.param.u32 %vd, [p_v_dim];
    ld.param.u64 %iop, [p_iop];
    ld.param.f32 %inv_sd, [p_inv_sqrt_d];
    ld.param.u32 %ms, [p_max_seq];

    mov.u32 %h, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    ld.global.u32 %seq, [%iop + 4];
    min.u32 %seq, %seq, %ms;
    mov.u32 %mask, 0xffffffff;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;

    // Load Q[h, 0..kd] into s_q, zero s_acc[0..vd]
    mov.u32 %d, %r_tid;
MLA_LOAD_Q:
    setp.lt.u32 %p, %d, %kd;
    @!%p bra MLA_ZERO_A;
    mad.lo.u32 %soff, %h, %kd, %d;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %q, %addr;
    ld.global.f32 %qv, [%addr];
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_q;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %qv;
    add.u32 %d, %d, 256;
    bra MLA_LOAD_Q;

MLA_ZERO_A:
    mov.u32 %d, %r_tid;
MLA_ZA_LOOP:
    setp.lt.u32 %p, %d, %vd;
    @!%p bra MLA_INIT_ML;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_acc;
    add.u32 %saddr, %sb, %soff;
    mov.f32 %accv, 0.0;
    st.shared.f32 [%saddr], %accv;
    add.u32 %d, %d, 256;
    bra MLA_ZA_LOOP;

MLA_INIT_ML:
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra MLA_BAR0;
    mov.f32 %m_old, -1.0e30;
    st.shared.f32 [s_m], %m_old;
    mov.f32 %l_old, 0.0;
    st.shared.f32 [s_l], %l_old;
MLA_BAR0:
    bar.sync 0;

    mov.u32 %t, 0;
MLA_T_LOOP:
    setp.lt.u32 %p, %t, %seq;
    @!%p bra MLA_FINAL;

    mul.lo.u32 %soff, %t, %kd;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 1;
    add.u64 %taddr, %kc, %addr;

    mov.f32 %score, 0.0;
    mov.u32 %d, %r_tid;
MLA_DOT:
    setp.lt.u32 %p, %d, %kd;
    @!%p bra MLA_DOT_RED;
    cvt.u64.u32 %addr, %d;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %taddr, %addr;
    ld.global.b16 %kh, [%addr];
    cvt.f32.f16 %kv, %kh;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_q;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %qv, [%saddr];
    fma.rn.f32 %score, %qv, %kv, %score;
    add.u32 %d, %d, 256;
    bra MLA_DOT;

MLA_DOT_RED:
    shfl.sync.bfly.b32 %other, %score, 16, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 8, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 4, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 2, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 1, 31, %mask;
    add.f32 %score, %score, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra MLA_BAR1;
    shl.b32 %soff, %warp, 2;
    mov.u32 %sb, s_red;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %score;
MLA_BAR1:
    bar.sync 0;

    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra MLA_BAR2;
    ld.shared.f32 %score, [s_red];
    ld.shared.f32 %other, [s_red + 4];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 8];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 12];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 16];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 20];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 24];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 28];
    add.f32 %score, %score, %other;
    mul.f32 %score, %score, %inv_sd;

    ld.shared.f32 %m_old, [s_m];
    ld.shared.f32 %l_old, [s_l];
    max.f32 %m_new, %m_old, %score;
    sub.f32 %alpha, %m_old, %m_new;
    mul.f32 %alpha, %alpha, 1.44269504;
    ex2.approx.f32 %alpha, %alpha;
    sub.f32 %beta, %score, %m_new;
    mul.f32 %beta, %beta, 1.44269504;
    ex2.approx.f32 %beta, %beta;
    fma.rn.f32 %l_old, %l_old, %alpha, %beta;
    st.shared.f32 [s_m], %m_new;
    st.shared.f32 [s_l], %l_old;
    st.shared.f32 [s_alpha], %alpha;
    st.shared.f32 [s_beta], %beta;
MLA_BAR2:
    bar.sync 0;

    ld.shared.f32 %alpha, [s_alpha];
    ld.shared.f32 %beta, [s_beta];
    mov.u32 %d, %r_tid;
MLA_V_LOOP:
    setp.lt.u32 %p, %d, %vd;
    @!%p bra MLA_T_NEXT;
    cvt.u64.u32 %addr, %d;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %taddr, %addr;
    ld.global.b16 %kh, [%addr];
    cvt.f32.f16 %kv, %kh;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_acc;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %accv, [%saddr];
    mul.f32 %accv, %accv, %alpha;
    fma.rn.f32 %accv, %beta, %kv, %accv;
    st.shared.f32 [%saddr], %accv;
    add.u32 %d, %d, 256;
    bra MLA_V_LOOP;

MLA_T_NEXT:
    bar.sync 0;
    add.u32 %t, %t, 1;
    bra MLA_T_LOOP;

MLA_FINAL:
    ld.shared.f32 %den, [s_l];
    rcp.approx.f32 %den, %den;
    mov.u32 %d, %r_tid;
MLA_OUT_LOOP:
    setp.lt.u32 %p, %d, %vd;
    @!%p bra MLA_DONE;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_acc;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %accv, [%saddr];
    mul.f32 %accv, %accv, %den;
    mad.lo.u32 %soff, %h, %vd, %d;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %out, %addr;
    st.global.f32 [%addr], %accv;
    add.u32 %d, %d, 256;
    bra MLA_OUT_LOOP;
MLA_DONE:
    ret;
}

// ============================================================================
// 27b. Split-seq MLA attention: same math as mla_attn_f16 but each block covers
//      a contiguous range of positions and writes an UNNORMALIZED partial
//      (m, l, acc[0..vd]) to global scratch; mla_attn_merge_f32 combines them.
//      Grid: (n_heads, n_splits, 1), Block: (256, 1, 1)
//      part layout: ((h * n_splits + sp) * (vd + 2)) elems -> [m, l, acc...]
// ============================================================================
.visible .entry mla_attn_f16_sp(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u32 p_k_dim,
    .param .u32 p_v_dim,
    .param .u64 p_iop,
    .param .f32 p_inv_sqrt_d,
    .param .u64 p_part,
    .param .u32 p_nsplit,
    .param .u32 p_max_seq
)
{
    .shared .f32 s_q[576];
    .shared .f32 s_acc[512];
    .shared .f32 s_red[8];
    .shared .f32 s_alpha;
    .shared .f32 s_beta;
    .shared .f32 s_m;
    .shared .f32 s_l;

    .reg .u64 %q, %kc, %iop, %part, %addr, %taddr, %paddr;
    .reg .u32 %h, %sp, %r_tid, %kd, %vd, %seq, %t, %t1, %d, %warp, %lane, %mask, %sb, %saddr, %soff, %ms;
    .reg .u32 %ns, %chunk, %pstride, %pbase;
    .reg .f32 %inv_sd, %qv, %kv, %score, %other, %m_old, %m_new, %alpha, %beta, %l_old, %accv;
    .reg .f32 %mv, %lv;
    .reg .f16 %kh;
    .reg .pred %p;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %kc, [p_kc];
    ld.param.u32 %kd, [p_k_dim];
    ld.param.u32 %vd, [p_v_dim];
    ld.param.u64 %iop, [p_iop];
    ld.param.f32 %inv_sd, [p_inv_sqrt_d];
    ld.param.u64 %part, [p_part];
    ld.param.u32 %ns, [p_nsplit];
    ld.param.u32 %ms, [p_max_seq];

    mov.u32 %h, %ctaid.x;
    mov.u32 %sp, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    ld.global.u32 %seq, [%iop + 4];
    min.u32 %seq, %seq, %ms;
    mov.u32 %mask, 0xffffffff;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;

    // This split's position range [t, t1): chunk = ceil(seq/ns); t0 = sp*chunk.
    add.u32 %chunk, %seq, %ns;
    sub.u32 %chunk, %chunk, 1;
    div.u32 %chunk, %chunk, %ns;
    mul.lo.u32 %t, %sp, %chunk;
    add.u32 %t1, %t, %chunk;
    min.u32 %t1, %t1, %seq;

    // Partial slot element base: ((h*ns + sp) * (vd + 2))
    add.u32 %pstride, %vd, 2;
    mad.lo.u32 %pbase, %h, %ns, %sp;
    mul.lo.u32 %pbase, %pbase, %pstride;

    // Empty range -> write zeroed partial and exit (skips Q load entirely).
    setp.ge.u32 %p, %t, %t1;
    @!%p bra MLA_SP_MAIN;

    cvt.u64.u32 %paddr, %pbase;
    shl.b64 %paddr, %paddr, 2;
    add.u64 %paddr, %part, %paddr;
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra MLA_SP_E_ACC;
    mov.f32 %mv, -1.0e30;
    st.global.f32 [%paddr], %mv;
    mov.f32 %lv, 0.0;
    st.global.f32 [%paddr + 4], %lv;
MLA_SP_E_ACC:
    mov.u32 %d, %r_tid;
MLA_SP_E_LOOP:
    setp.ge.u32 %p, %d, %vd;
    @%p bra MLA_SP_E_DONE;
    add.u32 %soff, %pbase, %d;
    add.u32 %soff, %soff, 2;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %part, %addr;
    mov.f32 %accv, 0.0;
    st.global.f32 [%addr], %accv;
    add.u32 %d, %d, 256;
    bra MLA_SP_E_LOOP;
MLA_SP_E_DONE:
    ret;

MLA_SP_MAIN:
    // Load Q[h, 0..kd] into s_q, zero s_acc[0..vd]
    mov.u32 %d, %r_tid;
MLA_LOAD_Q:
    setp.lt.u32 %p, %d, %kd;
    @!%p bra MLA_ZERO_A;
    mad.lo.u32 %soff, %h, %kd, %d;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %q, %addr;
    ld.global.f32 %qv, [%addr];
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_q;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %qv;
    add.u32 %d, %d, 256;
    bra MLA_LOAD_Q;

MLA_ZERO_A:
    mov.u32 %d, %r_tid;
MLA_ZA_LOOP:
    setp.lt.u32 %p, %d, %vd;
    @!%p bra MLA_INIT_ML;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_acc;
    add.u32 %saddr, %sb, %soff;
    mov.f32 %accv, 0.0;
    st.shared.f32 [%saddr], %accv;
    add.u32 %d, %d, 256;
    bra MLA_ZA_LOOP;

MLA_INIT_ML:
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra MLA_BAR0;
    mov.f32 %m_old, -1.0e30;
    st.shared.f32 [s_m], %m_old;
    mov.f32 %l_old, 0.0;
    st.shared.f32 [s_l], %l_old;
MLA_BAR0:
    bar.sync 0;

MLA_T_LOOP:
    setp.ge.u32 %p, %t, %t1;
    @%p bra MLA_FINAL;

    mul.lo.u32 %soff, %t, %kd;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 1;
    add.u64 %taddr, %kc, %addr;

    mov.f32 %score, 0.0;
    mov.u32 %d, %r_tid;
MLA_DOT:
    setp.lt.u32 %p, %d, %kd;
    @!%p bra MLA_DOT_RED;
    cvt.u64.u32 %addr, %d;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %taddr, %addr;
    ld.global.b16 %kh, [%addr];
    cvt.f32.f16 %kv, %kh;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_q;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %qv, [%saddr];
    fma.rn.f32 %score, %qv, %kv, %score;
    add.u32 %d, %d, 256;
    bra MLA_DOT;

MLA_DOT_RED:
    shfl.sync.bfly.b32 %other, %score, 16, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 8, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 4, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 2, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 1, 31, %mask;
    add.f32 %score, %score, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra MLA_BAR1;
    shl.b32 %soff, %warp, 2;
    mov.u32 %sb, s_red;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %score;
MLA_BAR1:
    bar.sync 0;

    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra MLA_BAR2;
    ld.shared.f32 %score, [s_red];
    ld.shared.f32 %other, [s_red + 4];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 8];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 12];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 16];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 20];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 24];
    add.f32 %score, %score, %other;
    ld.shared.f32 %other, [s_red + 28];
    add.f32 %score, %score, %other;
    mul.f32 %score, %score, %inv_sd;

    ld.shared.f32 %m_old, [s_m];
    ld.shared.f32 %l_old, [s_l];
    max.f32 %m_new, %m_old, %score;
    sub.f32 %alpha, %m_old, %m_new;
    mul.f32 %alpha, %alpha, 1.44269504;
    ex2.approx.f32 %alpha, %alpha;
    sub.f32 %beta, %score, %m_new;
    mul.f32 %beta, %beta, 1.44269504;
    ex2.approx.f32 %beta, %beta;
    fma.rn.f32 %l_old, %l_old, %alpha, %beta;
    st.shared.f32 [s_m], %m_new;
    st.shared.f32 [s_l], %l_old;
    st.shared.f32 [s_alpha], %alpha;
    st.shared.f32 [s_beta], %beta;
MLA_BAR2:
    bar.sync 0;

    ld.shared.f32 %alpha, [s_alpha];
    ld.shared.f32 %beta, [s_beta];
    mov.u32 %d, %r_tid;
MLA_V_LOOP:
    setp.lt.u32 %p, %d, %vd;
    @!%p bra MLA_T_NEXT;
    cvt.u64.u32 %addr, %d;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %taddr, %addr;
    ld.global.b16 %kh, [%addr];
    cvt.f32.f16 %kv, %kh;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_acc;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %accv, [%saddr];
    mul.f32 %accv, %accv, %alpha;
    fma.rn.f32 %accv, %beta, %kv, %accv;
    st.shared.f32 [%saddr], %accv;
    add.u32 %d, %d, 256;
    bra MLA_V_LOOP;

MLA_T_NEXT:
    bar.sync 0;
    add.u32 %t, %t, 1;
    bra MLA_T_LOOP;

MLA_FINAL:
    // Write unnormalized partial: [m, l, acc[0..vd]] at part + pbase*4
    cvt.u64.u32 %paddr, %pbase;
    shl.b64 %paddr, %paddr, 2;
    add.u64 %paddr, %part, %paddr;
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra MLA_SP_W_ACC;
    ld.shared.f32 %mv, [s_m];
    ld.shared.f32 %lv, [s_l];
    st.global.f32 [%paddr], %mv;
    st.global.f32 [%paddr + 4], %lv;
MLA_SP_W_ACC:
    mov.u32 %d, %r_tid;
MLA_SP_W_LOOP:
    setp.ge.u32 %p, %d, %vd;
    @%p bra MLA_SP_DONE;
    add.u32 %soff, %pbase, %d;
    add.u32 %soff, %soff, 2;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %part, %addr;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_acc;
    add.u32 %saddr, %sb, %soff;
    ld.shared.f32 %accv, [%saddr];
    st.global.f32 [%addr], %accv;
    add.u32 %d, %d, 256;
    bra MLA_SP_W_LOOP;
MLA_SP_DONE:
    ret;
}

// ============================================================================
// 27b2. Warp-private split-seq MLA attention. Same global contract as
//      mla_attn_f16_sp (grid (n_heads, n_splits), partial layout
//      ((h*n_splits+sp)*(vd+2)) -> [m, l, acc...]) so mla_attn_merge_f32 is
//      unchanged. Differences:
//        * each of the 8 warps owns an independent online-softmax accumulator
//          over an interleaved position subset (tp = t + warp + 8*i); there are
//          NO block barriers inside the position loop.
//        * each K row is loaded ONCE per position into 20 per-lane registers
//          (lane covers elements lane+32*j); V is the first vd elems of the
//          same kv-latent row, so kv regs are reused for the V update.
//        * the 512-dim accumulator lives in 16 per-lane registers instead of
//          shared memory; Q stays in shared (padded to 640 for predicated lanes).
//        * at the end, warp partials (m_w, l_w, acc_w[0..vd]) are combined in
//          shared into a single partial per (head, split) using the same
//          online-softmax merge algebra as mla_attn_merge_f32.
//      Fast-path requirements (checked by the launcher): 32 <= k_dim <= 640,
//      v_dim <= 512, v_dim <= k_dim. Numeric result is identical math but with
//      different fp reduction association than mla_attn_f16_sp.
// ============================================================================
.visible .entry mla_attn_f16_spw(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u32 p_k_dim,
    .param .u32 p_v_dim,
    .param .u64 p_iop,
    .param .f32 p_inv_sqrt_d,
    .param .u64 p_part,
    .param .u32 p_nsplit,
    .param .u32 p_max_seq
)
{
    .shared .align 16 .f32 s_q[640];
    .shared .f32 s_acc[4096];   // 8 warps * 512 elems
    .shared .f32 s_m[8];
    .shared .f32 s_l[8];

    .reg .u64 %q, %kc, %iop, %part, %addr, %taddr, %paddr, %lane2u, %lane4u;
    .reg .u32 %h, %sp, %r_tid, %kd, %vd, %seq, %t, %t1, %tp, %d, %j, %e, %qs2;
    .reg .u32 %warp, %lane, %mask, %sb, %saddr, %soff, %sqb, %saccw, %dbase;
    .reg .u32 %ns, %chunk, %pstride, %pbase, %jmax, %lane2, %lane4, %ms;
    .reg .f32 %inv_sd, %qv, %qv2, %score, %other, %alpha, %beta, %m, %l;
    .reg .f32 %mstar, %den, %num, %vv, %tmpf;
    .reg .f32 %kv0, %kv1, %kv2, %kv3, %kv4, %kv5, %kv6, %kv7, %kv8, %kv9;
    .reg .f32 %kv10, %kv11, %kv12, %kv13, %kv14, %kv15, %kv16, %kv17, %kv18, %kv19;
    .reg .f32 %ac0, %ac1, %ac2, %ac3, %ac4, %ac5, %ac6, %ac7;
    .reg .f32 %ac8, %ac9, %ac10, %ac11, %ac12, %ac13, %ac14, %ac15;
    .reg .f32 %mw0, %mw1, %mw2, %mw3, %mw4, %mw5, %mw6, %mw7;
    .reg .f32 %lw0, %lw1, %lw2, %lw3, %lw4, %lw5, %lw6, %lw7;
    .reg .f32 %aw0, %aw1, %aw2, %aw3, %aw4, %aw5, %aw6, %aw7;
    .reg .f16 %kh;
    .reg .b16 %kh0, %kh1;
    .reg .u32 %kw;
    .reg .pred %p;
    .reg .pred %kp0, %kp1, %kp2, %kp3, %kp4, %kp5, %kp6, %kp7, %kp8, %kp9;
    .reg .pred %kp10, %kp11, %kp12, %kp13, %kp14, %kp15, %kp16, %kp17, %kp18, %kp19;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %kc, [p_kc];
    ld.param.u32 %kd, [p_k_dim];
    ld.param.u32 %vd, [p_v_dim];
    ld.param.u64 %iop, [p_iop];
    ld.param.f32 %inv_sd, [p_inv_sqrt_d];
    ld.param.u64 %part, [p_part];
    ld.param.u32 %ns, [p_nsplit];
    ld.param.u32 %ms, [p_max_seq];

    mov.u32 %h, %ctaid.x;
    mov.u32 %sp, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    ld.global.u32 %seq, [%iop + 4];
    min.u32 %seq, %seq, %ms;
    mov.u32 %mask, 0xffffffff;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;

    // This split's position range [t, t1): chunk = ceil(seq/ns); t0 = sp*chunk.
    add.u32 %chunk, %seq, %ns;
    sub.u32 %chunk, %chunk, 1;
    div.u32 %chunk, %chunk, %ns;
    mul.lo.u32 %t, %sp, %chunk;
    add.u32 %t1, %t, %chunk;
    min.u32 %t1, %t1, %seq;

    // Partial slot element base: ((h*ns + sp) * (vd + 2))
    add.u32 %pstride, %vd, 2;
    mad.lo.u32 %pbase, %h, %ns, %sp;
    mul.lo.u32 %pbase, %pbase, %pstride;

    // Empty range -> write zeroed partial and exit (same contract as _sp).
    setp.ge.u32 %p, %t, %t1;
    @!%p bra MLAW_MAIN;

    cvt.u64.u32 %paddr, %pbase;
    shl.b64 %paddr, %paddr, 2;
    add.u64 %paddr, %part, %paddr;
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra MLAW_E_ACC;
    mov.f32 %other, -1.0e30;
    st.global.f32 [%paddr], %other;
    mov.f32 %other, 0.0;
    st.global.f32 [%paddr + 4], %other;
MLAW_E_ACC:
    mov.u32 %d, %r_tid;
MLAW_E_LOOP:
    setp.ge.u32 %p, %d, %vd;
    @%p bra MLAW_E_DONE;
    add.u32 %soff, %pbase, %d;
    add.u32 %soff, %soff, 2;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %part, %addr;
    mov.f32 %other, 0.0;
    st.global.f32 [%addr], %other;
    add.u32 %d, %d, 256;
    bra MLAW_E_LOOP;
MLAW_E_DONE:
    ret;

MLAW_MAIN:
    // Zero-pad s_q[0..640) then load q[h, 0..kd).
    mov.u32 %d, %r_tid;
MLAW_ZQ:
    setp.ge.u32 %p, %d, 640;
    @%p bra MLAW_ZQ_DONE;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_q;
    add.u32 %saddr, %sb, %soff;
    mov.f32 %qv, 0.0;
    st.shared.f32 [%saddr], %qv;
    add.u32 %d, %d, 256;
    bra MLAW_ZQ;
MLAW_ZQ_DONE:
    mov.u32 %d, %r_tid;
MLAW_LQ:
    setp.ge.u32 %p, %d, %kd;
    @%p bra MLAW_LQ_DONE;
    mad.lo.u32 %soff, %h, %kd, %d;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %q, %addr;
    ld.global.f32 %qv, [%addr];
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_q;
    add.u32 %saddr, %sb, %soff;
    st.shared.f32 [%saddr], %qv;
    add.u32 %d, %d, 256;
    bra MLAW_LQ;
MLAW_LQ_DONE:
    bar.sync 0;

    // Per-lane constants: lane owns latent elem PAIRS {64g + 2*lane, +1}
    // for g=0..9 (covers kd<=640). K row loads become 10 predicated b32
    // loads instead of 20 b16 loads; each b32 yields kv_{2g}, kv_{2g+1}.
    shl.b32 %lane2, %lane, 1;          // 2*lane
    shl.b32 %lane4, %lane, 2;          // 4*lane = byte off of elem 2lane in row
    cvt.u64.u32 %lane4u, %lane4;
    // Pair predicates (position-independent):
    //   kpG    = (64g + 2*lane     < kd)  -> low elem of pair g valid
    //   kp10+G = (64g + 2*lane + 1 < kd)  -> high elem of pair g valid
    // (kd even -> the two coincide; kd odd -> only the boundary pair differs)
    mov.u32 %e, %lane2;
    setp.lt.u32 %kp0, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp10, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp1, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp11, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp2, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp12, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp3, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp13, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp4, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp14, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp5, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp15, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp6, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp16, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp7, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp17, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp8, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp18, %d, %kd;
    add.u32 %e, %e, 64;
    setp.lt.u32 %kp9, %e, %kd;
    add.u32 %d, %e, 1;
    setp.lt.u32 %kp19, %d, %kd;

    // Shared bases for this lane.
    // qs2 -> s_q + 8*lane (f32): pair g elems {64g+2lane,+1} at +256g/+256g+4.
    shl.b32 %soff, %lane4, 1;          // 8*lane
    mov.u32 %sb, s_q;
    add.u32 %qs2, %sb, %soff;
    // saccw -> s_acc + (warp*512 + 2*lane)*4: pair g accs at +256g/+256g+4.
    mad.lo.u32 %soff, %warp, 512, %lane;
    shl.b32 %soff, %soff, 2;
    mov.u32 %sb, s_acc;
    add.u32 %saccw, %sb, %soff;
    add.u32 %saccw, %saccw, %lane4;    // +4*lane bytes -> elem 2lane

    // Init per-lane online-softmax state and 16 acc regs.
    mov.f32 %m, -1.0e30;
    mov.f32 %l, 0.0;
    mov.f32 %ac0, 0.0;
    mov.f32 %ac1, 0.0;
    mov.f32 %ac2, 0.0;
    mov.f32 %ac3, 0.0;
    mov.f32 %ac4, 0.0;
    mov.f32 %ac5, 0.0;
    mov.f32 %ac6, 0.0;
    mov.f32 %ac7, 0.0;
    mov.f32 %ac8, 0.0;
    mov.f32 %ac9, 0.0;
    mov.f32 %ac10, 0.0;
    mov.f32 %ac11, 0.0;
    mov.f32 %ac12, 0.0;
    mov.f32 %ac13, 0.0;
    mov.f32 %ac14, 0.0;
    mov.f32 %ac15, 0.0;

    // Warp w starts at position t + w and strides by 8.
    mov.u32 %tp, %t;
    add.u32 %tp, %tp, %warp;

MLAW_T_LOOP:
    setp.ge.u32 %p, %tp, %t1;
    @%p bra MLAW_COMBINE;

    // Row base + this lane's pair offset: kc + tp*kd*2 + 4*lane.
    // Pair g covers latent elems {64g+2*lane, +1} -> b32 at byte 128g.
    mul.lo.u32 %soff, %tp, %kd;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 1;
    add.u64 %taddr, %kc, %addr;
    add.u64 %taddr, %taddr, %lane4u;

    // Load K row pairs into kv regs: kv_{2g}=elem 64g+2lane, kv_{2g+1}=+1.
    // OOB elems -> +0.0 (kv_{2g+1} is zeroed whenever its own predicate
    // fails, which also covers the !kpG case since kpH=>kpG).
    @%kp0  ld.global.b32 %kw, [%taddr];
    @%kp0  mov.b32 {%kh0, %kh1}, %kw;
    @%kp0  cvt.f32.f16 %kv0, %kh0;
    @%kp0  cvt.f32.f16 %kv1, %kh1;
    @!%kp0 mov.f32 %kv0, 0.0;
    @!%kp10 mov.f32 %kv1, 0.0;
    @%kp1  ld.global.b32 %kw, [%taddr + 128];
    @%kp1  mov.b32 {%kh0, %kh1}, %kw;
    @%kp1  cvt.f32.f16 %kv2, %kh0;
    @%kp1  cvt.f32.f16 %kv3, %kh1;
    @!%kp1 mov.f32 %kv2, 0.0;
    @!%kp11 mov.f32 %kv3, 0.0;
    @%kp2  ld.global.b32 %kw, [%taddr + 256];
    @%kp2  mov.b32 {%kh0, %kh1}, %kw;
    @%kp2  cvt.f32.f16 %kv4, %kh0;
    @%kp2  cvt.f32.f16 %kv5, %kh1;
    @!%kp2 mov.f32 %kv4, 0.0;
    @!%kp12 mov.f32 %kv5, 0.0;
    @%kp3  ld.global.b32 %kw, [%taddr + 384];
    @%kp3  mov.b32 {%kh0, %kh1}, %kw;
    @%kp3  cvt.f32.f16 %kv6, %kh0;
    @%kp3  cvt.f32.f16 %kv7, %kh1;
    @!%kp3 mov.f32 %kv6, 0.0;
    @!%kp13 mov.f32 %kv7, 0.0;
    @%kp4  ld.global.b32 %kw, [%taddr + 512];
    @%kp4  mov.b32 {%kh0, %kh1}, %kw;
    @%kp4  cvt.f32.f16 %kv8, %kh0;
    @%kp4  cvt.f32.f16 %kv9, %kh1;
    @!%kp4 mov.f32 %kv8, 0.0;
    @!%kp14 mov.f32 %kv9, 0.0;
    @%kp5  ld.global.b32 %kw, [%taddr + 640];
    @%kp5  mov.b32 {%kh0, %kh1}, %kw;
    @%kp5  cvt.f32.f16 %kv10, %kh0;
    @%kp5  cvt.f32.f16 %kv11, %kh1;
    @!%kp5 mov.f32 %kv10, 0.0;
    @!%kp15 mov.f32 %kv11, 0.0;
    @%kp6  ld.global.b32 %kw, [%taddr + 768];
    @%kp6  mov.b32 {%kh0, %kh1}, %kw;
    @%kp6  cvt.f32.f16 %kv12, %kh0;
    @%kp6  cvt.f32.f16 %kv13, %kh1;
    @!%kp6 mov.f32 %kv12, 0.0;
    @!%kp16 mov.f32 %kv13, 0.0;
    @%kp7  ld.global.b32 %kw, [%taddr + 896];
    @%kp7  mov.b32 {%kh0, %kh1}, %kw;
    @%kp7  cvt.f32.f16 %kv14, %kh0;
    @%kp7  cvt.f32.f16 %kv15, %kh1;
    @!%kp7 mov.f32 %kv14, 0.0;
    @!%kp17 mov.f32 %kv15, 0.0;
    @%kp8  ld.global.b32 %kw, [%taddr + 1024];
    @%kp8  mov.b32 {%kh0, %kh1}, %kw;
    @%kp8  cvt.f32.f16 %kv16, %kh0;
    @%kp8  cvt.f32.f16 %kv17, %kh1;
    @!%kp8 mov.f32 %kv16, 0.0;
    @!%kp18 mov.f32 %kv17, 0.0;
    @%kp9  ld.global.b32 %kw, [%taddr + 1152];
    @%kp9  mov.b32 {%kh0, %kh1}, %kw;
    @%kp9  cvt.f32.f16 %kv18, %kh0;
    @%kp9  cvt.f32.f16 %kv19, %kh1;
    @!%kp9 mov.f32 %kv18, 0.0;
    @!%kp19 mov.f32 %kv19, 0.0;

    // score = sum over the lane's 20 latent elems q[e]*kv_e.
    // q pair g = s_q elems {64g+2lane,+1} -> one ld.shared.v2.f32 per group.
    // Accumulation order differs from the old lane+32j scheme
    // (reassociation, ulp-level); padded lanes contribute exact +0.
    mov.f32 %score, 0.0;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2];
    fma.rn.f32 %score, %qv, %kv0, %score;
    fma.rn.f32 %score, %qv2, %kv1, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 256];
    fma.rn.f32 %score, %qv, %kv2, %score;
    fma.rn.f32 %score, %qv2, %kv3, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 512];
    fma.rn.f32 %score, %qv, %kv4, %score;
    fma.rn.f32 %score, %qv2, %kv5, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 768];
    fma.rn.f32 %score, %qv, %kv6, %score;
    fma.rn.f32 %score, %qv2, %kv7, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 1024];
    fma.rn.f32 %score, %qv, %kv8, %score;
    fma.rn.f32 %score, %qv2, %kv9, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 1280];
    fma.rn.f32 %score, %qv, %kv10, %score;
    fma.rn.f32 %score, %qv2, %kv11, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 1536];
    fma.rn.f32 %score, %qv, %kv12, %score;
    fma.rn.f32 %score, %qv2, %kv13, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 1792];
    fma.rn.f32 %score, %qv, %kv14, %score;
    fma.rn.f32 %score, %qv2, %kv15, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 2048];
    fma.rn.f32 %score, %qv, %kv16, %score;
    fma.rn.f32 %score, %qv2, %kv17, %score;
    ld.shared.v2.f32 {%qv, %qv2}, [%qs2 + 2304];
    fma.rn.f32 %score, %qv, %kv18, %score;
    fma.rn.f32 %score, %qv2, %kv19, %score;
    mul.f32 %score, %score, %inv_sd;

    // Warp-wide butterfly reduce (all lanes end with the full dot).
    shfl.sync.bfly.b32 %other, %score, 16, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 8, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 4, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 2, 31, %mask;
    add.f32 %score, %score, %other;
    shfl.sync.bfly.b32 %other, %score, 1, 31, %mask;
    add.f32 %score, %score, %other;

    // Online-softmax update; every lane computes identical m/l.
    max.f32 %other, %m, %score;
    sub.f32 %alpha, %m, %other;
    mul.f32 %alpha, %alpha, 1.44269504;
    ex2.approx.f32 %alpha, %alpha;
    sub.f32 %beta, %score, %other;
    mul.f32 %beta, %beta, 1.44269504;
    ex2.approx.f32 %beta, %beta;
    fma.rn.f32 %l, %l, %alpha, %beta;
    mov.f32 %m, %other;

    // V update: acc_j = acc_j*alpha + beta*kv_j for j=0..15 (elem lane+32*j <512).
    // Lanes whose elem >= vd still update their (never-stored) regs harmlessly.
    mul.f32 %ac0, %ac0, %alpha;
    fma.rn.f32 %ac0, %beta, %kv0, %ac0;
    mul.f32 %ac1, %ac1, %alpha;
    fma.rn.f32 %ac1, %beta, %kv1, %ac1;
    mul.f32 %ac2, %ac2, %alpha;
    fma.rn.f32 %ac2, %beta, %kv2, %ac2;
    mul.f32 %ac3, %ac3, %alpha;
    fma.rn.f32 %ac3, %beta, %kv3, %ac3;
    mul.f32 %ac4, %ac4, %alpha;
    fma.rn.f32 %ac4, %beta, %kv4, %ac4;
    mul.f32 %ac5, %ac5, %alpha;
    fma.rn.f32 %ac5, %beta, %kv5, %ac5;
    mul.f32 %ac6, %ac6, %alpha;
    fma.rn.f32 %ac6, %beta, %kv6, %ac6;
    mul.f32 %ac7, %ac7, %alpha;
    fma.rn.f32 %ac7, %beta, %kv7, %ac7;
    mul.f32 %ac8, %ac8, %alpha;
    fma.rn.f32 %ac8, %beta, %kv8, %ac8;
    mul.f32 %ac9, %ac9, %alpha;
    fma.rn.f32 %ac9, %beta, %kv9, %ac9;
    mul.f32 %ac10, %ac10, %alpha;
    fma.rn.f32 %ac10, %beta, %kv10, %ac10;
    mul.f32 %ac11, %ac11, %alpha;
    fma.rn.f32 %ac11, %beta, %kv11, %ac11;
    mul.f32 %ac12, %ac12, %alpha;
    fma.rn.f32 %ac12, %beta, %kv12, %ac12;
    mul.f32 %ac13, %ac13, %alpha;
    fma.rn.f32 %ac13, %beta, %kv13, %ac13;
    mul.f32 %ac14, %ac14, %alpha;
    fma.rn.f32 %ac14, %beta, %kv14, %ac14;
    mul.f32 %ac15, %ac15, %alpha;
    fma.rn.f32 %ac15, %beta, %kv15, %ac15;

    add.u32 %tp, %tp, 8;
    bra MLAW_T_LOOP;

MLAW_COMBINE:
    // Stage this warp's acc regs into s_acc[warp][dim].
    // ac_j <-> latent/output dim d_j = 64*(j>>1) + 2*lane + (j&1);
    // saccw already points at elem 2*lane, so pair g (j=2g,2g+1) lands at
    // byte offsets 256*g and 256*g+4.
    st.shared.f32 [%saccw], %ac0;
    st.shared.f32 [%saccw + 4], %ac1;
    st.shared.f32 [%saccw + 256], %ac2;
    st.shared.f32 [%saccw + 260], %ac3;
    st.shared.f32 [%saccw + 512], %ac4;
    st.shared.f32 [%saccw + 516], %ac5;
    st.shared.f32 [%saccw + 768], %ac6;
    st.shared.f32 [%saccw + 772], %ac7;
    st.shared.f32 [%saccw + 1024], %ac8;
    st.shared.f32 [%saccw + 1028], %ac9;
    st.shared.f32 [%saccw + 1280], %ac10;
    st.shared.f32 [%saccw + 1284], %ac11;
    st.shared.f32 [%saccw + 1536], %ac12;
    st.shared.f32 [%saccw + 1540], %ac13;
    st.shared.f32 [%saccw + 1792], %ac14;
    st.shared.f32 [%saccw + 1796], %ac15;
    // lane0 publishes this warp's (m, l).
    setp.eq.u32 %p, %lane, 0;
    shl.b32 %soff, %warp, 2;                 // warp*4 bytes
    mov.u32 %sb, s_m;
    add.u32 %saddr, %sb, %soff;
    @%p st.shared.f32 [%saddr], %m;
    mov.u32 %sb, s_l;
    add.u32 %saddr, %sb, %soff;
    @%p st.shared.f32 [%saddr], %l;
    bar.sync 0;

    // Combine warp partials: m* = max_w m_w; alpha_w = e^{m_w - m*};
    // l* = sum_w l_w*alpha_w ; acc*[d] = sum_w acc_w[d]*alpha_w.
    ld.shared.f32 %mw0, [s_m];
    ld.shared.f32 %mw1, [s_m + 4];
    ld.shared.f32 %mw2, [s_m + 8];
    ld.shared.f32 %mw3, [s_m + 12];
    ld.shared.f32 %mw4, [s_m + 16];
    ld.shared.f32 %mw5, [s_m + 20];
    ld.shared.f32 %mw6, [s_m + 24];
    ld.shared.f32 %mw7, [s_m + 28];
    ld.shared.f32 %lw0, [s_l];
    ld.shared.f32 %lw1, [s_l + 4];
    ld.shared.f32 %lw2, [s_l + 8];
    ld.shared.f32 %lw3, [s_l + 12];
    ld.shared.f32 %lw4, [s_l + 16];
    ld.shared.f32 %lw5, [s_l + 20];
    ld.shared.f32 %lw6, [s_l + 24];
    ld.shared.f32 %lw7, [s_l + 28];

    max.f32 %mstar, %mw0, %mw1;
    max.f32 %mstar, %mstar, %mw2;
    max.f32 %mstar, %mstar, %mw3;
    max.f32 %mstar, %mstar, %mw4;
    max.f32 %mstar, %mstar, %mw5;
    max.f32 %mstar, %mstar, %mw6;
    max.f32 %mstar, %mstar, %mw7;

    sub.f32 %tmpf, %mw0, %mstar;
    mul.f32 %tmpf, %tmpf, 1.44269504;
    ex2.approx.f32 %aw0, %tmpf;
    sub.f32 %tmpf, %mw1, %mstar;
    mul.f32 %tmpf, %tmpf, 1.44269504;
    ex2.approx.f32 %aw1, %tmpf;
    sub.f32 %tmpf, %mw2, %mstar;
    mul.f32 %tmpf, %tmpf, 1.44269504;
    ex2.approx.f32 %aw2, %tmpf;
    sub.f32 %tmpf, %mw3, %mstar;
    mul.f32 %tmpf, %tmpf, 1.44269504;
    ex2.approx.f32 %aw3, %tmpf;
    sub.f32 %tmpf, %mw4, %mstar;
    mul.f32 %tmpf, %tmpf, 1.44269504;
    ex2.approx.f32 %aw4, %tmpf;
    sub.f32 %tmpf, %mw5, %mstar;
    mul.f32 %tmpf, %tmpf, 1.44269504;
    ex2.approx.f32 %aw5, %tmpf;
    sub.f32 %tmpf, %mw6, %mstar;
    mul.f32 %tmpf, %tmpf, 1.44269504;
    ex2.approx.f32 %aw6, %tmpf;
    sub.f32 %tmpf, %mw7, %mstar;
    mul.f32 %tmpf, %tmpf, 1.44269504;
    ex2.approx.f32 %aw7, %tmpf;

    mov.f32 %den, 0.0;
    fma.rn.f32 %den, %lw0, %aw0, %den;
    fma.rn.f32 %den, %lw1, %aw1, %den;
    fma.rn.f32 %den, %lw2, %aw2, %den;
    fma.rn.f32 %den, %lw3, %aw3, %den;
    fma.rn.f32 %den, %lw4, %aw4, %den;
    fma.rn.f32 %den, %lw5, %aw5, %den;
    fma.rn.f32 %den, %lw6, %aw6, %den;
    fma.rn.f32 %den, %lw7, %aw7, %den;

    // Output elems d = tid + 256*j for j=0,1 (covers vd <= 512).
    mov.u32 %j, 0;
MLAW_OUT_LOOP:
    setp.ge.u32 %p, %j, 2;
    @%p bra MLAW_OUT_DONE;
    mov.u32 %d, %r_tid;
    mad.lo.u32 %d, %j, 256, %d;
    setp.ge.u32 %p, %d, %vd;
    @%p bra MLAW_OUT_NEXT;
    shl.b32 %soff, %d, 2;
    mov.u32 %sb, s_acc;
    add.u32 %dbase, %sb, %soff;             // s_acc + d*4 -> warp w at +2048*w
    mov.f32 %num, 0.0;
    ld.shared.f32 %vv, [%dbase];
    fma.rn.f32 %num, %vv, %aw0, %num;
    ld.shared.f32 %vv, [%dbase + 2048];
    fma.rn.f32 %num, %vv, %aw1, %num;
    ld.shared.f32 %vv, [%dbase + 4096];
    fma.rn.f32 %num, %vv, %aw2, %num;
    ld.shared.f32 %vv, [%dbase + 6144];
    fma.rn.f32 %num, %vv, %aw3, %num;
    ld.shared.f32 %vv, [%dbase + 8192];
    fma.rn.f32 %num, %vv, %aw4, %num;
    ld.shared.f32 %vv, [%dbase + 10240];
    fma.rn.f32 %num, %vv, %aw5, %num;
    ld.shared.f32 %vv, [%dbase + 12288];
    fma.rn.f32 %num, %vv, %aw6, %num;
    ld.shared.f32 %vv, [%dbase + 14336];
    fma.rn.f32 %num, %vv, %aw7, %num;
    add.u32 %soff, %pbase, %d;
    add.u32 %soff, %soff, 2;
    cvt.u64.u32 %addr, %soff;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %part, %addr;
    st.global.f32 [%addr], %num;
MLAW_OUT_NEXT:
    add.u32 %j, %j, 1;
    bra MLAW_OUT_LOOP;
MLAW_OUT_DONE:
    // thread0 publishes (m*, l*) for the merge kernel.
    cvt.u64.u32 %paddr, %pbase;
    shl.b64 %paddr, %paddr, 2;
    add.u64 %paddr, %part, %paddr;
    setp.eq.u32 %p, %r_tid, 0;
    @%p st.global.f32 [%paddr], %mstar;
    @%p st.global.f32 [%paddr + 4], %den;
    ret;
}

// ============================================================================
// 27c. MLA split merge: out[h, 0..vd] = sum_s acc_s * alpha_s / sum_s l_s*alpha_s
//      Grid: (n_heads, 1, 1), Block: (256, 1, 1); nsplit <= 32
// ============================================================================
.visible .entry mla_attn_merge_f32(
    .param .u64 p_out,
    .param .u64 p_part,
    .param .u32 p_v_dim,
    .param .u32 p_nsplit
)
{
    .shared .f32 s_a[32];
    .shared .f32 s_den;

    .reg .u64 %out, %part, %paddr;
    .reg .u32 %r_tid, %nt, %h, %vd, %ns, %s, %idx, %tmp, %first_e, %pstride;
    .reg .u32 %sbase32, %saddr32, %off32, %mask;
    .reg .f32 %best, %m_val, %l_val, %alpha, %den, %num, %vv, %other;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %part, [p_part];
    ld.param.u32 %vd, [p_v_dim];
    ld.param.u32 %ns, [p_nsplit];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %nt, %ntid.x;
    mov.u32 %h, %ctaid.x;
    mov.u32 %mask, 0xffffffff;

    // first_e = h * ns * (vd+2); split stride = vd+2 (elements)
    add.u32 %pstride, %vd, 2;
    mul.lo.u32 %first_e, %h, %ns;
    mul.lo.u32 %first_e, %first_e, %pstride;

    // ---- warp 0: max m_s, alpha_s = exp2(m_s - m), inv_den = 1/sum(l_s*alpha_s) ----
    setp.ge.u32 %p, %r_tid, 32;
    @%p bra MM_WAIT0;

    mov.f32 %m_val, -1.0e30;
    mov.f32 %l_val, 0.0;
    setp.lt.u32 %p, %r_tid, %ns;
    @!%p bra MM_SHFL_M;
    mul.lo.u32 %tmp, %r_tid, %pstride;
    add.u32 %tmp, %tmp, %first_e;
    cvt.u64.u32 %paddr, %tmp;
    shl.b64 %paddr, %paddr, 2;
    add.u64 %paddr, %part, %paddr;
    ld.global.f32 %m_val, [%paddr];
    ld.global.f32 %l_val, [%paddr + 4];

MM_SHFL_M:
    mov.f32 %best, %m_val;
    shfl.sync.bfly.b32 %other, %best, 16, 31, %mask;
    max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 8, 31, %mask;
    max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 4, 31, %mask;
    max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 2, 31, %mask;
    max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 1, 31, %mask;
    max.f32 %best, %best, %other;

    sub.f32 %alpha, %m_val, %best;
    mul.f32 %alpha, %alpha, 1.44269504;
    ex2.approx.f32 %alpha, %alpha;
    @!%p mov.f32 %alpha, 0.0;

    mov.u32 %sbase32, s_a;
    shl.b32 %off32, %r_tid, 2;
    add.u32 %saddr32, %sbase32, %off32;
    @%p st.shared.f32 [%saddr32], %alpha;

    mul.f32 %den, %l_val, %alpha;
    shfl.sync.bfly.b32 %other, %den, 16, 31, %mask;
    add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 8, 31, %mask;
    add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 4, 31, %mask;
    add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 2, 31, %mask;
    add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 1, 31, %mask;
    add.f32 %den, %den, %other;

    setp.eq.u32 %p, %r_tid, 0;
    @%p rcp.approx.f32 %den, %den;
    @%p st.shared.f32 [s_den], %den;

MM_WAIT0:
    bar.sync 0;
    ld.shared.f32 %den, [s_den];
    mov.u32 %sbase32, s_a;

    // ---- out[h*vd + idx] = (sum_s acc_s[idx]*alpha_s) * inv_den ----
    mov.u32 %idx, %r_tid;
MM_D_LOOP:
    setp.ge.u32 %p, %idx, %vd;
    @%p bra MM_DONE;
    mov.f32 %num, 0.0;
    mov.u32 %tmp, %first_e;
    add.u32 %tmp, %tmp, %idx;
    add.u32 %tmp, %tmp, 2;
    mov.u32 %s, 0;
MM_S_LOOP:
    setp.ge.u32 %p, %s, %ns;
    @%p bra MM_S_DONE;
    shl.b32 %off32, %s, 2;
    add.u32 %saddr32, %sbase32, %off32;
    ld.shared.f32 %alpha, [%saddr32];
    cvt.u64.u32 %paddr, %tmp;
    shl.b64 %paddr, %paddr, 2;
    add.u64 %paddr, %part, %paddr;
    ld.global.f32 %vv, [%paddr];
    fma.rn.f32 %num, %vv, %alpha, %num;
    add.u32 %tmp, %tmp, %pstride;
    add.u32 %s, %s, 1;
    bra MM_S_LOOP;
MM_S_DONE:
    mul.f32 %num, %num, %den;
    mul.lo.u32 %tmp, %h, %vd;
    add.u32 %tmp, %tmp, %idx;
    cvt.u64.u32 %paddr, %tmp;
    shl.b64 %paddr, %paddr, 2;
    add.u64 %paddr, %out, %paddr;
    st.global.f32 [%paddr], %num;
    add.u32 %idx, %idx, %nt;
    bra MM_D_LOOP;
MM_DONE:
    ret;
}

// ============================================================================
// 27d. Fused MLA RoPE: applies interleaved RoPE to the q-head rope dims and
//      writes the result DIRECTLY into the absorbed-query buffer's rope slots
//      (replaces rope_interleave(qb) + copy_heads_slice), and applies RoPE
//      in-place to the kv-latent rope dims (replaces rope_interleave(kva)).
//      Block=(1024,1,1): tid < nh*(rot/2) -> q path; next rot/2 -> kv path.
// ============================================================================
.visible .entry mla_rope_f32(
    .param .u64 p_qb,
    .param .u64 p_qabs,
    .param .u64 p_kva,
    .param .u64 p_iop,
    .param .f32 p_theta,
    .param .u32 p_nh,
    .param .u32 p_rot,
    .param .u32 p_hs_q,
    .param .u32 p_off_q,
    .param .u32 p_hs_d,
    .param .u32 p_off_d,
    .param .u32 p_hs_k,
    .param .u32 p_off_k,
    .param .u64 p_kc,
    .param .u32 p_kdim,
    .param .u32 p_max_seq
)
{
    .reg .u64 %qb, %qabs, %kva, %iop, %kc, %saddr, %daddr;
    .reg .u32 %nh, %rot, %hsq, %offq, %hsd, %offd, %hsk, %offk, %kdim, %mseq;
    .reg .u32 %rtid, %h, %i, %idx, %pos, %half, %elem;
    .reg .f32 %theta, %l2t, %exp_f, %freq, %c, %s, %x0, %x1, %y0, %y1;
    .reg .f16 %fh;
    .reg .pred %p, %pq, %p2;

    ld.param.u64 %qb, [p_qb];
    ld.param.u64 %qabs, [p_qabs];
    ld.param.u64 %kva, [p_kva];
    ld.param.u64 %iop, [p_iop];
    ld.param.f32 %theta, [p_theta];
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %rot, [p_rot];
    ld.param.u32 %hsq, [p_hs_q];
    ld.param.u32 %offq, [p_off_q];
    ld.param.u32 %hsd, [p_hs_d];
    ld.param.u32 %offd, [p_off_d];
    ld.param.u32 %hsk, [p_hs_k];
    ld.param.u32 %offk, [p_off_k];
    ld.param.u64 %kc, [p_kc];
    ld.param.u32 %kdim, [p_kdim];
    ld.param.u32 %mseq, [p_max_seq];

    mov.u32 %rtid, %tid.x;
    ld.global.nc.u32 %pos, [%iop];
    lg2.approx.f32 %l2t, %theta;

    // half = rot/2 pairs per head; q region = nh*half threads, then half kv threads
    shr.u32 %half, %rot, 1;
    mul.lo.u32 %idx, %nh, %half;      // q thread count

    setp.lt.u32 %pq, %rtid, %idx;
    @%pq bra MLA_ROPE_Q;

    // kv path: tid in [nh*half, nh*half + half)
    add.u32 %elem, %idx, %half;       // total rope threads
    setp.ge.u32 %p, %rtid, %elem;
    @%p bra MLA_ROPE_SYNC;            // rope-inactive -> straight to kv write
    sub.u32 %i, %rtid, %idx;           // kv pair index 0..half-1
    bra MLA_ROPE_KV;

MLA_ROPE_Q:
    // h = tid / half, i = tid % half
    div.u32 %h, %rtid, %half;
    rem.u32 %i, %rtid, %half;
    // freq exponent uses pair idx*2 / rot (same as rope_interleave)
    shl.b32 %idx, %i, 1;
    cvt.rn.f32.u32 %exp_f, %idx;
    cvt.rn.f32.u32 %freq, %rot;
    rcp.approx.f32 %freq, %freq;
    mul.f32 %freq, %freq, -1.0;
    mul.f32 %exp_f, %exp_f, %freq;
    mul.f32 %exp_f, %exp_f, %l2t;
    ex2.approx.f32 %freq, %exp_f;
    cvt.rn.f32.u32 %exp_f, %pos;
    mul.f32 %freq, %exp_f, %freq;
    cos.approx.f32 %c, %freq;
    sin.approx.f32 %s, %freq;

    // src elem = h*hsq + offq + 2i ; dst elem = h*hsd + offd + 2i
    mad.lo.u32 %elem, %h, %hsq, %offq;
    shl.b32 %idx, %i, 1;
    add.u32 %elem, %elem, %idx;
    cvt.u64.u32 %saddr, %elem;
    shl.b64 %saddr, %saddr, 2;
    add.u64 %saddr, %qb, %saddr;
    ld.global.f32 %x0, [%saddr];
    ld.global.f32 %x1, [%saddr + 4];

    mad.lo.u32 %elem, %h, %hsd, %offd;
    add.u32 %elem, %elem, %idx;
    cvt.u64.u32 %daddr, %elem;
    shl.b64 %daddr, %daddr, 2;
    add.u64 %daddr, %qabs, %daddr;
    mul.f32 %y0, %x0, %c;
    neg.f32 %exp_f, %s;
    fma.rn.f32 %y0, %x1, %exp_f, %y0;
    mul.f32 %y1, %x1, %c;
    fma.rn.f32 %y1, %x0, %s, %y1;
    st.global.cs.f32 [%daddr], %y0;
    st.global.cs.f32 [%daddr + 4], %y1;
    bra MLA_ROPE_SYNC;

MLA_ROPE_KV:
    // i = pair index (set by the dispatch above)
    shl.b32 %idx, %i, 1;
    cvt.rn.f32.u32 %exp_f, %idx;
    cvt.rn.f32.u32 %freq, %rot;
    rcp.approx.f32 %freq, %freq;
    mul.f32 %freq, %freq, -1.0;
    mul.f32 %exp_f, %exp_f, %freq;
    mul.f32 %exp_f, %exp_f, %l2t;
    ex2.approx.f32 %freq, %exp_f;
    cvt.rn.f32.u32 %exp_f, %pos;
    mul.f32 %freq, %exp_f, %freq;
    cos.approx.f32 %c, %freq;
    sin.approx.f32 %s, %freq;

    mov.u32 %elem, %offk;               // single head: elem = offk + 2i
    add.u32 %elem, %elem, %idx;
    cvt.u64.u32 %saddr, %elem;
    shl.b64 %saddr, %saddr, 2;
    add.u64 %saddr, %kva, %saddr;
    ld.global.f32 %x0, [%saddr];
    ld.global.f32 %x1, [%saddr + 4];
    mul.f32 %y0, %x0, %c;
    neg.f32 %exp_f, %s;
    fma.rn.f32 %y0, %x1, %exp_f, %y0;
    mul.f32 %y1, %x1, %c;
    fma.rn.f32 %y1, %x0, %s, %y1;
    st.global.cs.f32 [%saddr], %y0;
    st.global.cs.f32 [%saddr + 4], %y1;

MLA_ROPE_SYNC:
    // All rope writes (incl. kv rope dims) must land before the f16 KV copy.
    bar.sync 0;
    // Context exhausted: skip the f16 KV-cache write (avoids OOB write).
    setp.ge.u32 %p2, %pos, %mseq;
    @%p2 bra MLA_ROPE_DONE;
    setp.ge.u32 %p, %rtid, %kdim;
    @%p bra MLA_ROPE_DONE;
    cvt.u64.u32 %saddr, %rtid;
    shl.b64 %saddr, %saddr, 2;
    add.u64 %saddr, %kva, %saddr;
    ld.global.f32 %x0, [%saddr];
    cvt.rn.f16.f32 %fh, %x0;
    mul.lo.u32 %elem, %pos, %kdim;
    add.u32 %elem, %elem, %rtid;
    cvt.u64.u32 %daddr, %elem;
    shl.b64 %daddr, %daddr, 1;
    add.u64 %daddr, %kc, %daddr;
    st.global.b16 [%daddr], %fh;
MLA_ROPE_DONE:
    ret;
}

// ============================================================================
// 28. Multiply each head slice x[h, 0..hd] by sigmoid(gate[h])
//     Grid=(n_heads, 1, 1), Block=(hd, 1, 1)
// ============================================================================
.visible .entry scale_heads_sigmoid_f32(
    .param .u64 p_x,
    .param .u64 p_gate,
    .param .u32 p_hd
)
{
    .reg .u64 %x, %g, %addr;
    .reg .u32 %h, %t, %hd, %idx;
    .reg .f32 %xv, %gv;
    .reg .pred %p;

    ld.param.u64 %x, [p_x];
    ld.param.u64 %g, [p_gate];
    ld.param.u32 %hd, [p_hd];
    mov.u32 %h, %ctaid.x;
    mov.u32 %t, %tid.x;
    setp.ge.u32 %p, %t, %hd;
    @%p bra SHS_DONE;

    cvt.u64.u32 %addr, %h;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %g, %addr;
    ld.global.f32 %gv, [%addr];
    neg.f32 %gv, %gv;
    mul.f32 %gv, %gv, 1.44269504;
    ex2.approx.f32 %gv, %gv;
    add.f32 %gv, %gv, 1.0;
    rcp.approx.f32 %gv, %gv;

    mad.lo.u32 %idx, %h, %hd, %t;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %x, %addr;
    ld.global.f32 %xv, [%addr];
    mul.f32 %xv, %xv, %gv;
    st.global.f32 [%addr], %xv;
SHS_DONE:
    ret;
}

// ============================================================================
// 29. Copy strided sub-vectors: dst[h, dst_off..dst_off+len] = src[h, src_off..src_off+len]
//     Grid=(n_heads, 1, 1), Block=(len, 1, 1)
// ============================================================================
.visible .entry copy_heads_slice_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_dst_stride,
    .param .u32 p_dst_off,
    .param .u32 p_src_stride,
    .param .u32 p_src_off,
    .param .u32 p_len
)
{
    .reg .u64 %dst, %src, %addr;
    .reg .u32 %h, %t, %ds, %doff, %ss, %soff, %len, %idx;
    .reg .f32 %v;
    .reg .pred %p;

    ld.param.u64 %dst, [p_dst];
    ld.param.u64 %src, [p_src];
    ld.param.u32 %ds, [p_dst_stride];
    ld.param.u32 %doff, [p_dst_off];
    ld.param.u32 %ss, [p_src_stride];
    ld.param.u32 %soff, [p_src_off];
    ld.param.u32 %len, [p_len];

    mov.u32 %h, %ctaid.x;
    mov.u32 %t, %tid.x;
    setp.ge.u32 %p, %t, %len;
    @%p bra CHS_DONE;

    mad.lo.u32 %idx, %h, %ss, %soff;
    add.u32 %idx, %idx, %t;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %src, %addr;
    ld.global.f32 %v, [%addr];

    mad.lo.u32 %idx, %h, %ds, %doff;
    add.u32 %idx, %idx, %t;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %dst, %addr;
    st.global.f32 [%addr], %v;
CHS_DONE:
    ret;
}

// ============================================================================
// 29. Batched MoE SwiGLU across top_k slots:
//     Grid: (ceil(m_inter/256), top_k, 1), Block: (256, 1, 1)
//     buf layout per slot s: [gate (m_inter f32), up (m_inter f32)]
// ============================================================================
.visible .entry swiglu_moe_f32(
    .param .u64 p_buf,
    .param .u32 p_m
)
{
    .reg .u64 %buf, %ag, %au, %off;
    .reg .u32 %slot, %r_bid, %r_tid, %m, %idx, %s2, %el;
    .reg .f32 %g, %u, %ng, %e, %sig;
    .reg .pred %p;

    ld.param.u64 %buf, [p_buf];
    ld.param.u32 %m, [p_m];

    mov.u32 %slot, %ctaid.y;
    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_bid, 256, %r_tid;
    setp.ge.u32 %p, %idx, %m;
    @%p bra SMOE_DONE;

    shl.b32 %s2, %m, 1;
    mad.lo.u32 %el, %slot, %s2, %idx;
    cvt.u64.u32 %off, %el;
    shl.b64 %off, %off, 2;
    add.u64 %ag, %buf, %off;
    cvt.u64.u32 %off, %m;
    shl.b64 %off, %off, 2;
    add.u64 %au, %ag, %off;

    ld.global.f32 %g, [%ag];
    ld.global.f32 %u, [%au];
    neg.f32 %ng, %g;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %e, %ng;
    add.f32 %e, %e, 1.0;
    rcp.approx.f32 %sig, %e;
    mul.f32 %g, %g, %sig;
    mul.f32 %g, %g, %u;
    st.global.f32 [%ag], %g;
SMOE_DONE:
    ret;
}

// ============================================================================
// 30. Batched MoE Weighted Residual Reduction:
//     x[i] += sum_{k=0..top_k-1} wts[k] * tmp[k * h + i]
//     Grid: (ceil(h/256), 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry moe_reduce_add_f32(
    .param .u64 p_x,
    .param .u64 p_tmp,
    .param .u64 p_wts,
    .param .u32 p_h,
    .param .u32 p_top_k
)
{
    .reg .u64 %x, %tmp, %wts, %ax, %at, %aw, %off;
    .reg .u32 %r_bid, %r_tid, %h, %topk, %idx, %k, %el;
    .reg .f32 %acc, %w, %v;
    .reg .pred %p;

    ld.param.u64 %x, [p_x];
    ld.param.u64 %tmp, [p_tmp];
    ld.param.u64 %wts, [p_wts];
    ld.param.u32 %h, [p_h];
    ld.param.u32 %topk, [p_top_k];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_bid, 256, %r_tid;
    setp.ge.u32 %p, %idx, %h;
    @%p bra MRED_DONE;

    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %ax, %x, %off;
    ld.global.f32 %acc, [%ax];

    mov.u32 %k, 0;
MRED_LOOP:
    setp.ge.u32 %p, %k, %topk;
    @%p bra MRED_END;

    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 2;
    add.u64 %aw, %wts, %off;
    ld.global.f32 %w, [%aw];

    mad.lo.u32 %el, %k, %h, %idx;
    cvt.u64.u32 %off, %el;
    shl.b64 %off, %off, 2;
    add.u64 %at, %tmp, %off;
    ld.global.f32 %v, [%at];

    fma.rn.f32 %acc, %w, %v, %acc;
    add.u32 %k, %k, 1;
    bra MRED_LOOP;

MRED_END:
    st.global.f32 [%ax], %acc;
MRED_DONE:
    ret;
}

// ============================================================================
// 31. Sharded KDA Recurrent Step (hd=128):
//     Grid=(n_heads, 8, 1), Block=(128, 1, 1)
//     Each Y-block owns 16 columns c0 = by*16; single read + single write of S.
// ============================================================================
.visible .entry kda_step_sharded_f32(
    .param .u64 p_out,
    .param .u64 p_state,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_g,
    .param .u64 p_beta,
    .param .u64 p_alog,
    .param .u64 p_dt_bias,
    .param .u32 p_n_heads,
    .param .u32 p_head_dim,
    .param .f32 p_lower_bound
)
{
    .shared .f32 s_q[128];
    .shared .f32 s_k[128];
    .shared .f32 s_a[128];
    .shared .f32 s_rq[4];
    .shared .f32 s_rk[4];
    .shared .f32 s_beta;
    .shared .align 16 .f32 s_vhat[64];
    .shared .align 16 .f32 s_out[64];

    .reg .u64 %out, %st_ptr, %q_ptr, %k_ptr, %v_ptr, %g_ptr, %beta_ptr, %alog_ptr, %dt_ptr;
    .reg .u64 %addr, %row_addr, %st_addr;
    .reg .u32 %h, %by, %r_tid, %n_heads, %hd, %idx, %warp, %lane, %mask;
    .reg .u32 %c0, %r_in32, %c4, %col0, %sb32, %saddr32, %soff32;
    .reg .f32 %qv, %kv, %gv, %dtv, %alog, %lb, %inv_sd, %f_hd, %nq, %nk, %other, %scq, %sck, %alpha, %beta;
    .reg .f32 %v0, %v1, %v2, %v3, %vh0, %vh1, %vh2, %vh3, %d0, %d1, %d2, %d3;
    .reg .f32 %op0, %op1, %op2, %op3, %t0, %t1, %t2, %t3;
    .reg .f32 %a0, %a1, %a2, %a3, %k0, %k1, %k2, %k3, %q0, %q1, %q2, %q3;
    .reg .f32 %s00, %s01, %s02, %s03, %s10, %s11, %s12, %s13;
    .reg .f32 %s20, %s21, %s22, %s23, %s30, %s31, %s32, %s33;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %st_ptr, [p_state];
    ld.param.u64 %q_ptr, [p_q];
    ld.param.u64 %k_ptr, [p_k];
    ld.param.u64 %v_ptr, [p_v];
    ld.param.u64 %g_ptr, [p_g];
    ld.param.u64 %beta_ptr, [p_beta];
    ld.param.u64 %alog_ptr, [p_alog];
    ld.param.u64 %dt_ptr, [p_dt_bias];
    ld.param.u32 %n_heads, [p_n_heads];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.f32 %lb, [p_lower_bound];

    mov.u32 %h, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    mov.u32 %mask, 0xffffffff;

    cvt.rn.f32.u32 %f_hd, %hd;
    sqrt.rn.f32 %f_hd, %f_hd;
    mov.f32 %t0, 1.0;
    div.rn.f32 %inv_sd, %t0, %f_hd;

    mad.lo.u32 %idx, %h, 128, %r_tid;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;

    add.u64 %row_addr, %q_ptr, %addr;
    ld.global.f32 %qv, [%row_addr];
    add.u64 %row_addr, %k_ptr, %addr;
    ld.global.f32 %kv, [%row_addr];
    add.u64 %row_addr, %g_ptr, %addr;
    ld.global.f32 %gv, [%row_addr];
    add.u64 %row_addr, %dt_ptr, %addr;
    ld.global.f32 %dtv, [%row_addr];
    add.f32 %gv, %gv, %dtv;

    // L2 norm reduction for q and k across 128 threads (4 warps)
    mul.f32 %nq, %qv, %qv;
    mul.f32 %nk, %kv, %kv;
    shfl.sync.bfly.b32 %other, %nq, 16, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 16, 31, %mask;
    add.f32 %nk, %nk, %other;
    shfl.sync.bfly.b32 %other, %nq, 8, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 8, 31, %mask;
    add.f32 %nk, %nk, %other;
    shfl.sync.bfly.b32 %other, %nq, 4, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 4, 31, %mask;
    add.f32 %nk, %nk, %other;
    shfl.sync.bfly.b32 %other, %nq, 2, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 2, 31, %mask;
    add.f32 %nk, %nk, %other;
    shfl.sync.bfly.b32 %other, %nq, 1, 31, %mask;
    add.f32 %nq, %nq, %other;
    shfl.sync.bfly.b32 %other, %nk, 1, 31, %mask;
    add.f32 %nk, %nk, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra KDAS_BAR0;
    shl.b32 %soff32, %warp, 2;
    mov.u32 %sb32, s_rq;
    add.u32 %saddr32, %sb32, %soff32;
    st.shared.f32 [%saddr32], %nq;
    mov.u32 %sb32, s_rk;
    add.u32 %saddr32, %sb32, %soff32;
    st.shared.f32 [%saddr32], %nk;
KDAS_BAR0:
    bar.sync 0;

    ld.shared.f32 %nq, [s_rq];
    ld.shared.f32 %other, [s_rq + 4];
    add.f32 %nq, %nq, %other;
    ld.shared.f32 %other, [s_rq + 8];
    add.f32 %nq, %nq, %other;
    ld.shared.f32 %other, [s_rq + 12];
    add.f32 %nq, %nq, %other;

    ld.shared.f32 %nk, [s_rk];
    ld.shared.f32 %other, [s_rk + 4];
    add.f32 %nk, %nk, %other;
    ld.shared.f32 %other, [s_rk + 8];
    add.f32 %nk, %nk, %other;
    ld.shared.f32 %other, [s_rk + 12];
    add.f32 %nk, %nk, %other;

    add.f32 %nq, %nq, 1.0e-12;
    add.f32 %nk, %nk, 1.0e-12;
    rsqrt.approx.f32 %scq, %nq;
    rsqrt.approx.f32 %sck, %nk;
    mul.f32 %scq, %scq, %inv_sd;
    mul.f32 %qv, %qv, %scq;
    mul.f32 %kv, %kv, %sck;

    shl.b32 %soff32, %r_tid, 2;
    mov.u32 %sb32, s_q;
    add.u32 %saddr32, %sb32, %soff32;
    st.shared.f32 [%saddr32], %qv;
    mov.u32 %sb32, s_k;
    add.u32 %saddr32, %sb32, %soff32;
    st.shared.f32 [%saddr32], %kv;

    // safe_gate: alpha = exp(lower_bound * sigmoid(ssm_a[h] * (g + dt_bias)))
    cvt.u64.u32 %addr, %h;
    shl.b64 %addr, %addr, 2;
    add.u64 %row_addr, %alog_ptr, %addr;
    ld.global.f32 %alog, [%row_addr];
    mul.f32 %gv, %gv, %alog;
    neg.f32 %gv, %gv;
    mul.f32 %gv, %gv, 1.44269504;
    ex2.approx.f32 %gv, %gv;
    add.f32 %gv, %gv, 1.0;
    rcp.approx.f32 %gv, %gv;
    mul.f32 %gv, %lb, %gv;
    mul.f32 %gv, %gv, 1.44269504;
    ex2.approx.f32 %alpha, %gv;
    mov.u32 %sb32, s_a;
    add.u32 %saddr32, %sb32, %soff32;
    st.shared.f32 [%saddr32], %alpha;

    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra KDAS_BAR1;
    add.u64 %row_addr, %beta_ptr, %addr;
    ld.global.f32 %beta, [%row_addr];
    neg.f32 %beta, %beta;
    mul.f32 %beta, %beta, 1.44269504;
    ex2.approx.f32 %beta, %beta;
    add.f32 %beta, %beta, 1.0;
    rcp.approx.f32 %beta, %beta;
    st.shared.f32 [s_beta], %beta;
KDAS_BAR1:
    bar.sync 0;

    ld.shared.f32 %beta, [s_beta];

    // Sharded column mapping: c0 = by * 16, r_in32 = tid >> 2, c4 = tid & 3, col0 = c0 + c4 * 4
    shl.b32 %c0, %by, 4;
    shr.u32 %r_in32, %r_tid, 2;
    and.b32 %c4, %r_tid, 3;
    mad.lo.u32 %col0, %c4, 4, %c0;

    // Load v[h, col0..col0+3]
    mad.lo.u32 %idx, %h, 128, %col0;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %row_addr, %v_ptr, %addr;
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%row_addr];

    // Load alpha & k for the 4 rows (r_in32 + 0/32/64/96)
    shl.b32 %soff32, %r_in32, 2;
    mov.u32 %sb32, s_a;
    add.u32 %saddr32, %sb32, %soff32;
    ld.shared.f32 %a0, [%saddr32];
    ld.shared.f32 %a1, [%saddr32 + 128];
    ld.shared.f32 %a2, [%saddr32 + 256];
    ld.shared.f32 %a3, [%saddr32 + 384];

    mov.u32 %sb32, s_k;
    add.u32 %saddr32, %sb32, %soff32;
    ld.shared.f32 %k0, [%saddr32];
    ld.shared.f32 %k1, [%saddr32 + 128];
    ld.shared.f32 %k2, [%saddr32 + 256];
    ld.shared.f32 %k3, [%saddr32 + 384];

    mov.u32 %sb32, s_q;
    add.u32 %saddr32, %sb32, %soff32;
    ld.shared.f32 %q0, [%saddr32];
    ld.shared.f32 %q1, [%saddr32 + 128];
    ld.shared.f32 %q2, [%saddr32 + 256];
    ld.shared.f32 %q3, [%saddr32 + 384];

    // State base: S[h, r_in32, col0]
    mul.lo.u32 %idx, %h, 16384;
    mad.lo.u32 %idx, %r_in32, 128, %idx;
    add.u32 %idx, %idx, %col0;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %st_addr, %st_ptr, %addr;

    // Single read of S into 16 registers, decay by alpha, accumulate vhat
    ld.global.v4.f32 {%s00, %s01, %s02, %s03}, [%st_addr];
    mul.f32 %s00, %s00, %a0;
    mul.f32 %s01, %s01, %a0;
    mul.f32 %s02, %s02, %a0;
    mul.f32 %s03, %s03, %a0;
    mul.f32 %vh0, %k0, %s00;
    mul.f32 %vh1, %k0, %s01;
    mul.f32 %vh2, %k0, %s02;
    mul.f32 %vh3, %k0, %s03;

    ld.global.v4.f32 {%s10, %s11, %s12, %s13}, [%st_addr + 16384];
    mul.f32 %s10, %s10, %a1;
    mul.f32 %s11, %s11, %a1;
    mul.f32 %s12, %s12, %a1;
    mul.f32 %s13, %s13, %a1;
    fma.rn.f32 %vh0, %k1, %s10, %vh0;
    fma.rn.f32 %vh1, %k1, %s11, %vh1;
    fma.rn.f32 %vh2, %k1, %s12, %vh2;
    fma.rn.f32 %vh3, %k1, %s13, %vh3;

    ld.global.v4.f32 {%s20, %s21, %s22, %s23}, [%st_addr + 32768];
    mul.f32 %s20, %s20, %a2;
    mul.f32 %s21, %s21, %a2;
    mul.f32 %s22, %s22, %a2;
    mul.f32 %s23, %s23, %a2;
    fma.rn.f32 %vh0, %k2, %s20, %vh0;
    fma.rn.f32 %vh1, %k2, %s21, %vh1;
    fma.rn.f32 %vh2, %k2, %s22, %vh2;
    fma.rn.f32 %vh3, %k2, %s23, %vh3;

    ld.global.v4.f32 {%s30, %s31, %s32, %s33}, [%st_addr + 49152];
    mul.f32 %s30, %s30, %a3;
    mul.f32 %s31, %s31, %a3;
    mul.f32 %s32, %s32, %a3;
    mul.f32 %s33, %s33, %a3;
    fma.rn.f32 %vh0, %k3, %s30, %vh0;
    fma.rn.f32 %vh1, %k3, %s31, %vh1;
    fma.rn.f32 %vh2, %k3, %s32, %vh2;
    fma.rn.f32 %vh3, %k3, %s33, %vh3;

    // Reduce vhat across 8 warp-rows sharing c4 (bfly delta 16, 8, 4)
    shfl.sync.bfly.b32 %other, %vh0, 16, 31, %mask;
    add.f32 %vh0, %vh0, %other;
    shfl.sync.bfly.b32 %other, %vh1, 16, 31, %mask;
    add.f32 %vh1, %vh1, %other;
    shfl.sync.bfly.b32 %other, %vh2, 16, 31, %mask;
    add.f32 %vh2, %vh2, %other;
    shfl.sync.bfly.b32 %other, %vh3, 16, 31, %mask;
    add.f32 %vh3, %vh3, %other;

    shfl.sync.bfly.b32 %other, %vh0, 8, 31, %mask;
    add.f32 %vh0, %vh0, %other;
    shfl.sync.bfly.b32 %other, %vh1, 8, 31, %mask;
    add.f32 %vh1, %vh1, %other;
    shfl.sync.bfly.b32 %other, %vh2, 8, 31, %mask;
    add.f32 %vh2, %vh2, %other;
    shfl.sync.bfly.b32 %other, %vh3, 8, 31, %mask;
    add.f32 %vh3, %vh3, %other;

    shfl.sync.bfly.b32 %other, %vh0, 4, 31, %mask;
    add.f32 %vh0, %vh0, %other;
    shfl.sync.bfly.b32 %other, %vh1, 4, 31, %mask;
    add.f32 %vh1, %vh1, %other;
    shfl.sync.bfly.b32 %other, %vh2, 4, 31, %mask;
    add.f32 %vh2, %vh2, %other;
    shfl.sync.bfly.b32 %other, %vh3, 4, 31, %mask;
    add.f32 %vh3, %vh3, %other;

    setp.lt.u32 %p, %lane, 4;
    @!%p bra KDAS_VH_BAR;
    mov.u32 %sb32, s_vhat;
    shl.b32 %soff32, %warp, 6;
    shl.b32 %idx, %c4, 4;
    add.u32 %soff32, %soff32, %idx;
    add.u32 %saddr32, %sb32, %soff32;
    st.shared.v4.f32 [%saddr32], {%vh0, %vh1, %vh2, %vh3};
KDAS_VH_BAR:
    bar.sync 0;

    mov.u32 %sb32, s_vhat;
    shl.b32 %soff32, %c4, 4;
    add.u32 %saddr32, %sb32, %soff32;
    ld.shared.v4.f32 {%vh0, %vh1, %vh2, %vh3}, [%saddr32];
    ld.shared.v4.f32 {%t0, %t1, %t2, %t3}, [%saddr32 + 64];
    add.f32 %vh0, %vh0, %t0;
    add.f32 %vh1, %vh1, %t1;
    add.f32 %vh2, %vh2, %t2;
    add.f32 %vh3, %vh3, %t3;
    ld.shared.v4.f32 {%t0, %t1, %t2, %t3}, [%saddr32 + 128];
    add.f32 %vh0, %vh0, %t0;
    add.f32 %vh1, %vh1, %t1;
    add.f32 %vh2, %vh2, %t2;
    add.f32 %vh3, %vh3, %t3;
    ld.shared.v4.f32 {%t0, %t1, %t2, %t3}, [%saddr32 + 192];
    add.f32 %vh0, %vh0, %t0;
    add.f32 %vh1, %vh1, %t1;
    add.f32 %vh2, %vh2, %t2;
    add.f32 %vh3, %vh3, %t3;

    // delta = (v - vhat) * beta
    sub.f32 %d0, %v0, %vh0;
    mul.f32 %d0, %d0, %beta;
    sub.f32 %d1, %v1, %vh1;
    mul.f32 %d1, %d1, %beta;
    sub.f32 %d2, %v2, %vh2;
    mul.f32 %d2, %d2, %beta;
    sub.f32 %d3, %v3, %vh3;
    mul.f32 %d3, %d3, %beta;

    // Update S in registers, single write back, accumulate out_p
    fma.rn.f32 %s00, %k0, %d0, %s00;
    fma.rn.f32 %s01, %k0, %d1, %s01;
    fma.rn.f32 %s02, %k0, %d2, %s02;
    fma.rn.f32 %s03, %k0, %d3, %s03;
    st.global.v4.f32 [%st_addr], {%s00, %s01, %s02, %s03};
    mul.f32 %op0, %q0, %s00;
    mul.f32 %op1, %q0, %s01;
    mul.f32 %op2, %q0, %s02;
    mul.f32 %op3, %q0, %s03;

    fma.rn.f32 %s10, %k1, %d0, %s10;
    fma.rn.f32 %s11, %k1, %d1, %s11;
    fma.rn.f32 %s12, %k1, %d2, %s12;
    fma.rn.f32 %s13, %k1, %d3, %s13;
    st.global.v4.f32 [%st_addr + 16384], {%s10, %s11, %s12, %s13};
    fma.rn.f32 %op0, %q1, %s10, %op0;
    fma.rn.f32 %op1, %q1, %s11, %op1;
    fma.rn.f32 %op2, %q1, %s12, %op2;
    fma.rn.f32 %op3, %q1, %s13, %op3;

    fma.rn.f32 %s20, %k2, %d0, %s20;
    fma.rn.f32 %s21, %k2, %d1, %s21;
    fma.rn.f32 %s22, %k2, %d2, %s22;
    fma.rn.f32 %s23, %k2, %d3, %s23;
    st.global.v4.f32 [%st_addr + 32768], {%s20, %s21, %s22, %s23};
    fma.rn.f32 %op0, %q2, %s20, %op0;
    fma.rn.f32 %op1, %q2, %s21, %op1;
    fma.rn.f32 %op2, %q2, %s22, %op2;
    fma.rn.f32 %op3, %q2, %s23, %op3;

    fma.rn.f32 %s30, %k3, %d0, %s30;
    fma.rn.f32 %s31, %k3, %d1, %s31;
    fma.rn.f32 %s32, %k3, %d2, %s32;
    fma.rn.f32 %s33, %k3, %d3, %s33;
    st.global.v4.f32 [%st_addr + 49152], {%s30, %s31, %s32, %s33};
    fma.rn.f32 %op0, %q3, %s30, %op0;
    fma.rn.f32 %op1, %q3, %s31, %op1;
    fma.rn.f32 %op2, %q3, %s32, %op2;
    fma.rn.f32 %op3, %q3, %s33, %op3;

    // Reduce out_p across 8 warp-rows sharing c4 (bfly delta 16, 8, 4)
    shfl.sync.bfly.b32 %other, %op0, 16, 31, %mask;
    add.f32 %op0, %op0, %other;
    shfl.sync.bfly.b32 %other, %op1, 16, 31, %mask;
    add.f32 %op1, %op1, %other;
    shfl.sync.bfly.b32 %other, %op2, 16, 31, %mask;
    add.f32 %op2, %op2, %other;
    shfl.sync.bfly.b32 %other, %op3, 16, 31, %mask;
    add.f32 %op3, %op3, %other;

    shfl.sync.bfly.b32 %other, %op0, 8, 31, %mask;
    add.f32 %op0, %op0, %other;
    shfl.sync.bfly.b32 %other, %op1, 8, 31, %mask;
    add.f32 %op1, %op1, %other;
    shfl.sync.bfly.b32 %other, %op2, 8, 31, %mask;
    add.f32 %op2, %op2, %other;
    shfl.sync.bfly.b32 %other, %op3, 8, 31, %mask;
    add.f32 %op3, %op3, %other;

    shfl.sync.bfly.b32 %other, %op0, 4, 31, %mask;
    add.f32 %op0, %op0, %other;
    shfl.sync.bfly.b32 %other, %op1, 4, 31, %mask;
    add.f32 %op1, %op1, %other;
    shfl.sync.bfly.b32 %other, %op2, 4, 31, %mask;
    add.f32 %op2, %op2, %other;
    shfl.sync.bfly.b32 %other, %op3, 4, 31, %mask;
    add.f32 %op3, %op3, %other;

    setp.lt.u32 %p, %lane, 4;
    @!%p bra KDAS_OUT_BAR;
    mov.u32 %sb32, s_out;
    shl.b32 %soff32, %warp, 6;
    shl.b32 %idx, %c4, 4;
    add.u32 %soff32, %soff32, %idx;
    add.u32 %saddr32, %sb32, %soff32;
    st.shared.v4.f32 [%saddr32], {%op0, %op1, %op2, %op3};
KDAS_OUT_BAR:
    bar.sync 0;

    setp.lt.u32 %p, %r_tid, 4;
    @!%p bra KDAS_DONE;
    mov.u32 %sb32, s_out;
    shl.b32 %soff32, %c4, 4;
    add.u32 %saddr32, %sb32, %soff32;
    ld.shared.v4.f32 {%op0, %op1, %op2, %op3}, [%saddr32];
    ld.shared.v4.f32 {%t0, %t1, %t2, %t3}, [%saddr32 + 64];
    add.f32 %op0, %op0, %t0;
    add.f32 %op1, %op1, %t1;
    add.f32 %op2, %op2, %t2;
    add.f32 %op3, %op3, %t3;
    ld.shared.v4.f32 {%t0, %t1, %t2, %t3}, [%saddr32 + 128];
    add.f32 %op0, %op0, %t0;
    add.f32 %op1, %op1, %t1;
    add.f32 %op2, %op2, %t2;
    add.f32 %op3, %op3, %t3;
    ld.shared.v4.f32 {%t0, %t1, %t2, %t3}, [%saddr32 + 192];
    add.f32 %op0, %op0, %t0;
    add.f32 %op1, %op1, %t1;
    add.f32 %op2, %op2, %t2;
    add.f32 %op3, %op3, %t3;

    mad.lo.u32 %idx, %h, 128, %col0;
    cvt.u64.u32 %addr, %idx;
    shl.b64 %addr, %addr, 2;
    add.u64 %row_addr, %out, %addr;
    st.global.v4.f32 [%row_addr], {%op0, %op1, %op2, %op3};
KDAS_DONE:
    ret;
}

// ============================================================================
// 32. Batched Q/K/V Causal 1D Short Convolution (kernel=4) + SiLU + State Shift
//     Grid=(ceil(dim/256), 3, 1), Block=(256, 1, 1)
// ============================================================================
.visible .entry conv1d_silu_qkv_f32(
    .param .u64 p_cq,
    .param .u64 p_ck,
    .param .u64 p_cv,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_stq,
    .param .u64 p_stk,
    .param .u64 p_stv,
    .param .u64 p_wq,
    .param .u64 p_wk,
    .param .u64 p_wv,
    .param .u32 p_dim
)
{
    .reg .u64 %out, %x, %st, %w, %addr, %off;
    .reg .u32 %c, %dim, %tmp, %which;
    .reg .f32 %s0, %s1, %s2, %xv, %w0, %w1, %w2, %w3, %acc, %e;
    .reg .pred %p, %p0, %p1;

    mov.u32 %c, %ctaid.x;
    mov.u32 %tmp, %tid.x;
    mad.lo.u32 %c, %c, 256, %tmp;
    ld.param.u32 %dim, [p_dim];
    setp.ge.u32 %p, %c, %dim;
    @%p bra CVQ_DONE;

    mov.u32 %which, %ctaid.y;
    setp.eq.u32 %p0, %which, 0;
    setp.eq.u32 %p1, %which, 1;

    ld.param.u64 %out, [p_cv];
    ld.param.u64 %x, [p_v];
    ld.param.u64 %st, [p_stv];
    ld.param.u64 %w, [p_wv];

    @%p0 ld.param.u64 %out, [p_cq];
    @%p0 ld.param.u64 %x, [p_q];
    @%p0 ld.param.u64 %st, [p_stq];
    @%p0 ld.param.u64 %w, [p_wq];

    @%p1 ld.param.u64 %out, [p_ck];
    @%p1 ld.param.u64 %x, [p_k];
    @%p1 ld.param.u64 %st, [p_stk];
    @%p1 ld.param.u64 %w, [p_wk];

    cvt.u64.u32 %off, %c;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %x, %off;
    ld.global.f32 %xv, [%addr];

    mul.lo.u32 %tmp, %c, 3;
    cvt.u64.u32 %off, %tmp;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %st, %off;
    ld.global.f32 %s0, [%addr];
    ld.global.f32 %s1, [%addr + 4];
    ld.global.f32 %s2, [%addr + 8];
    st.global.f32 [%addr], %s1;
    st.global.f32 [%addr + 4], %s2;
    st.global.f32 [%addr + 8], %xv;

    cvt.u64.u32 %off, %c;
    shl.b64 %off, %off, 4;
    add.u64 %addr, %w, %off;
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];

    mul.f32 %acc, %w0, %s0;
    fma.rn.f32 %acc, %w1, %s1, %acc;
    fma.rn.f32 %acc, %w2, %s2, %acc;
    fma.rn.f32 %acc, %w3, %xv, %acc;

    neg.f32 %e, %acc;
    mul.f32 %e, %e, 1.44269504;
    ex2.approx.f32 %e, %e;
    add.f32 %e, %e, 1.0;
    rcp.approx.f32 %e, %e;
    mul.f32 %acc, %acc, %e;

    cvt.u64.u32 %off, %c;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %out, %off;
    st.global.f32 [%addr], %acc;
CVQ_DONE:
    ret;
}

// ============================================================================
// 33. FP16-weight x FP32-activation GEMV (1 warp/row, 4 warps/block, ZERO bar.sync)
//     Grid=(ceil(rows/4), 1, 1), Block=(128, 1, 1), cols % 8 == 0
// ============================================================================
.visible .entry gemv_f16_f32(
    .param .u64 p_y,
    .param .u64 p_w_f16,
    .param .u64 p_x_f32,
    .param .u32 p_rows,
    .param .u32 p_cols
)
{
    .reg .u64 %y, %w, %x, %waddr, %xaddr, %yaddr, %off;
    .reg .u32 %rows, %cols, %r_tid, %r_bid, %warp, %lane, %row, %k, %mask;
    .reg .b32 %u0, %u1, %u2, %u3;
    .reg .b16 %h0, %h1;
    .reg .f32 %acc, %other, %w0, %w1, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7;
    .reg .pred %p;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w_f16];
    ld.param.u64 %x, [p_x_f32];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %row, %r_bid, 4, %warp;
    setp.ge.u32 %p, %row, %rows;
    @%p bra GF16_DONE;

    mul.wide.u32 %off, %row, %cols;
    shl.b64 %off, %off, 1;
    add.u64 %waddr, %w, %off;

    shl.b32 %k, %lane, 3;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 1;
    add.u64 %waddr, %waddr, %off;
    shl.b64 %off, %off, 1;
    add.u64 %xaddr, %x, %off;

    mov.f32 %acc, 0.0;
GF16_LOOP:
    setp.lt.u32 %p, %k, %cols;
    @!%p bra GF16_RED;
    ld.global.cs.v4.u32 {%u0, %u1, %u2, %u3}, [%waddr];
    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%xaddr];
    ld.global.nc.v4.f32 {%x4, %x5, %x6, %x7}, [%xaddr + 16];

    mov.b32 {%h0, %h1}, %u0;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;

    mov.b32 {%h0, %h1}, %u1;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x2, %acc;
    fma.rn.f32 %acc, %w1, %x3, %acc;

    mov.b32 {%h0, %h1}, %u2;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x4, %acc;
    fma.rn.f32 %acc, %w1, %x5, %acc;

    mov.b32 {%h0, %h1}, %u3;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x6, %acc;
    fma.rn.f32 %acc, %w1, %x7, %acc;

    add.u64 %waddr, %waddr, 512;
    add.u64 %xaddr, %xaddr, 1024;
    add.u32 %k, %k, 256;
    bra GF16_LOOP;

GF16_RED:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra GF16_DONE;
    cvt.u64.u32 %off, %row;
    shl.b64 %off, %off, 2;
    add.u64 %yaddr, %y, %off;
    st.global.f32 [%yaddr], %acc;
GF16_DONE:
    ret;
}

// ============================================================================
// 33b. Fused RMSNorm + FP16-weight router GEMV for MoE layers:
//      1) reproduces rmsnorm_f32 BIT-EXACTLY (256 threads, stride-256 float4
//         sum-of-squares, identical warp/block reduction order, identical
//         (x*inv_rms)*w output values) and writes the normed vector to
//         p_out (the shared xb buffer consumed by the router top-k, the
//         shared-expert GEMV, the indexed w_gu_exps GEMV and the DP4A
//         quantizer);
//      2) warps 0..3 then run the gemv_f16_f32 dot product BIT-EXACTLY,
//         reading the normed x from SMEM (same values the global xb holds).
//     Grid=(ceil(rows/4), 1, 1), Block=(256, 1, 1). Requires cols % 256 == 0
//     and cols <= 4096 (smem s_x).
// ============================================================================
.visible .entry rmsnorm_gemv_f16_f32(
    .param .u64 p_y,
    .param .u64 p_w_f16,
    .param .u64 p_x_in,
    .param .u64 p_out,
    .param .u64 p_wn,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .f32 p_eps
)
{
    .shared .f32 smem[8];
    .shared .align 16 .f32 s_x[4096];

    .reg .u64 %y, %wf, %xin, %out, %wn, %waddr, %yaddr, %addr, %ax, %aw, %ao, %off;
    .reg .u32 %rows, %cols, %r_tid, %row, %k, %mask, %n, %nv4, %j, %tc, %i;
    .reg .u32 %lane, %warp, %sbase32, %saddr32, %off32, %sx32;
    .reg .b32 %u0, %u1, %u2, %u3;
    .reg .b16 %h0, %h1;
    .reg .f32 %eps, %sum, %a, %b, %c, %d, %other, %inv_rms, %fn, %val, %wt;
    .reg .f32 %acc, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7;
    .reg .f32 %o0, %o1, %o2, %o3, %x0s, %x1s, %x2s, %x3s;
    .reg .pred %p, %p_smem;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %wf, [p_w_f16];
    ld.param.u64 %xin, [p_x_in];
    ld.param.u64 %out, [p_out];
    ld.param.u64 %wn, [p_wn];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %mask, 0xffffffff;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    // ================= Phase 1: rmsnorm_f32 (bit-exact) =================
    mov.u32 %sbase32, s_x;
    shr.u32 %nv4, %cols, 2;
    and.b32 %tc, %cols, 3;
    setp.le.u32 %p_smem, %cols, 4096;
    mov.f32 %sum, 0.0;

    mov.u32 %j, %r_tid;
RG16_SUM:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra RG16_TAIL;
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %ax, %xin, %addr;
    ld.global.nc.v4.f32 {%a, %b, %c, %d}, [%ax];
    @%p_smem shl.b32 %off32, %j, 4;
    @%p_smem add.u32 %saddr32, %sbase32, %off32;
    @%p_smem st.shared.v4.f32 [%saddr32], {%a, %b, %c, %d};
    fma.rn.f32 %sum, %a, %a, %sum;
    fma.rn.f32 %sum, %b, %b, %sum;
    fma.rn.f32 %sum, %c, %c, %sum;
    fma.rn.f32 %sum, %d, %d, %sum;
    add.u32 %j, %j, 256;
    bra RG16_SUM;

RG16_TAIL:
    setp.lt.u32 %p, %r_tid, %tc;
    @!%p bra RG16_REDUCE;
    shl.b32 %i, %nv4, 2;
    add.u32 %i, %i, %r_tid;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %ax, %xin, %addr;
    ld.global.nc.f32 %a, [%ax];
    fma.rn.f32 %sum, %a, %a, %sum;

RG16_REDUCE:
    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    setp.eq.u32 %p, %lane, 0;
    @%p bra RG16_STORE_WARP;
    bra RG16_WAIT_WARPS;

RG16_STORE_WARP:
    mov.u32 %saddr32, smem;
    shl.b32 %off32, %warp, 2;
    add.u32 %saddr32, %saddr32, %off32;
    st.shared.f32 [%saddr32], %sum;

RG16_WAIT_WARPS:
    bar.sync 0;
    setp.lt.u32 %p, %r_tid, 32;
    @!%p bra RG16_WAIT_INV;
    mov.f32 %sum, 0.0;
    setp.lt.u32 %p, %r_tid, 8;
    @!%p bra RG16_W0_SHFL;
    mov.u32 %saddr32, smem;
    shl.b32 %off32, %r_tid, 2;
    add.u32 %saddr32, %saddr32, %off32;
    ld.shared.f32 %sum, [%saddr32];
RG16_W0_SHFL:
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra RG16_WAIT_INV;
    cvt.rn.f32.u32 %fn, %cols;
    div.rn.f32 %val, %sum, %fn;
    add.f32 %val, %val, %eps;
    rsqrt.approx.f32 %inv_rms, %val;
    st.shared.f32 [smem], %inv_rms;

RG16_WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %inv_rms, [smem];

    // Normed write phase: identical values to rmsnorm_f32, additionally
    // staged back into s_x for the GEMV below. (Every CTA writes the same
    // values to p_out — benign identical-value stores.)
    mov.u32 %j, %r_tid;
    @!%p_smem bra RG16_WTAIL;
RG16_W4:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra RG16_WTAIL;
    shl.b32 %off32, %j, 4;
    add.u32 %saddr32, %sbase32, %off32;
    ld.shared.v4.f32 {%x0s, %x1s, %x2s, %x3s}, [%saddr32];
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %aw, %wn, %addr;
    add.u64 %ao, %out, %addr;
    ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%aw];
    mul.f32 %o0, %x0s, %inv_rms;
    mul.f32 %o0, %o0, %w0;
    mul.f32 %o1, %x1s, %inv_rms;
    mul.f32 %o1, %o1, %w1;
    mul.f32 %o2, %x2s, %inv_rms;
    mul.f32 %o2, %o2, %w2;
    mul.f32 %o3, %x3s, %inv_rms;
    mul.f32 %o3, %o3, %w3;
    st.shared.v4.f32 [%saddr32], {%o0, %o1, %o2, %o3};
    st.global.cs.v4.f32 [%ao], {%o0, %o1, %o2, %o3};
    add.u32 %j, %j, 256;
    bra RG16_W4;

RG16_WTAIL:
    setp.lt.u32 %p, %r_tid, %tc;
    @!%p bra RG16_GEMV;
    shl.b32 %i, %nv4, 2;
    add.u32 %i, %i, %r_tid;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %aw, %wn, %addr;
    add.u64 %ao, %out, %addr;
    add.u64 %ax, %xin, %addr;
    ld.global.nc.f32 %val, [%ax];
    ld.global.nc.f32 %wt, [%aw];
    mul.f32 %val, %val, %inv_rms;
    mul.f32 %val, %val, %wt;
    st.global.cs.f32 [%ao], %val;
    shl.b32 %off32, %i, 2;
    add.u32 %saddr32, %sbase32, %off32;
    st.shared.f32 [%saddr32], %val;

    // ================= Phase 2: gemv_f16_f32 (warps 0..3, bit-exact) ======
RG16_GEMV:
    setp.ge.u32 %p, %warp, 4;
    @%p bra RG16_DONE;
    mov.u32 %tc, %ctaid.x;
    mad.lo.u32 %row, %tc, 4, %warp;
    setp.ge.u32 %p, %row, %rows;
    @%p bra RG16_DONE;

    mul.wide.u32 %off, %row, %cols;
    shl.b64 %off, %off, 1;
    add.u64 %waddr, %wf, %off;

    shl.b32 %k, %lane, 3;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 1;
    add.u64 %waddr, %waddr, %off;
    // smem x pointer: element index k -> byte offset k*4 (same layout as
    // the global x vector the original kernel streamed).
    shl.b32 %sx32, %k, 2;
    add.u32 %sx32, %sbase32, %sx32;

    mov.f32 %acc, 0.0;
RG16_LOOP:
    setp.lt.u32 %p, %k, %cols;
    @!%p bra RG16_RED;
    ld.global.cs.v4.u32 {%u0, %u1, %u2, %u3}, [%waddr];
    ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sx32];
    ld.shared.v4.f32 {%x4, %x5, %x6, %x7}, [%sx32 + 16];

    mov.b32 {%h0, %h1}, %u0;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;

    mov.b32 {%h0, %h1}, %u1;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x2, %acc;
    fma.rn.f32 %acc, %w1, %x3, %acc;

    mov.b32 {%h0, %h1}, %u2;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x4, %acc;
    fma.rn.f32 %acc, %w1, %x5, %acc;

    mov.b32 {%h0, %h1}, %u3;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x6, %acc;
    fma.rn.f32 %acc, %w1, %x7, %acc;

    add.u64 %waddr, %waddr, 512;
    add.u32 %sx32, %sx32, 1024;
    add.u32 %k, %k, 256;
    bra RG16_LOOP;

RG16_RED:
    shfl.sync.bfly.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra RG16_DONE;
    cvt.u64.u32 %off, %row;
    shl.b64 %off, %off, 2;
    add.u64 %yaddr, %y, %off;
    st.global.f32 [%yaddr], %acc;
RG16_DONE:
    ret;
}

// ============================================================================
// 34. Batched Per-Head FP16-weight x FP32-activation GEMV + optional sigmoid gate
//     Grid=(ceil(out_dim/4), n_heads, 1), Block=(128, 1, 1), in_dim % 8 == 0
// ============================================================================
.visible .entry batched_gemv_f16_f32(
    .param .u64 p_y,
    .param .u64 p_w_f16,
    .param .u64 p_x,
    .param .u64 p_gate_opt,
    .param .u32 p_out_dim,
    .param .u32 p_in_dim,
    .param .u32 p_y_stride,
    .param .u32 p_x_stride,
    .param .u32 p_x_off
)
{
    .reg .u64 %y, %w, %x, %gate, %waddr, %xaddr, %yaddr, %gaddr, %off;
    .reg .u32 %row, %h, %warp, %lane, %outd, %ind, %ys, %xs, %xoff, %k, %mask, %r_tid, %r_bid;
    .reg .u32 %r4;
    .reg .b32 %u0, %u1, %u2, %u3;
    .reg .b16 %h0, %h1;
    .reg .f32 %acc, %other, %gv, %w0, %w1, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7;
    .reg .pred %p, %p2;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w_f16];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %gate, [p_gate_opt];
    ld.param.u32 %outd, [p_out_dim];
    ld.param.u32 %ind, [p_in_dim];
    ld.param.u32 %ys, [p_y_stride];
    ld.param.u32 %xs, [p_x_stride];
    ld.param.u32 %xoff, [p_x_off];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %r_bid, %ctaid.x;
    mad.lo.u32 %row, %r_bid, 4, %warp;
    mov.u32 %h, %ctaid.y;
    setp.ge.u32 %p, %row, %outd;
    @%p bra BG16_DONE;

    // w_off = ((h * outd) + row) * ind * 2
    mad.lo.u32 %k, %h, %outd, %row;
    mul.wide.u32 %off, %k, %ind;
    shl.b64 %off, %off, 1;
    add.u64 %waddr, %w, %off;

    // x_base = (h * xs + xoff) * 4
    mad.lo.u32 %k, %h, %xs, %xoff;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 2;
    add.u64 %xaddr, %x, %off;

    // Narrow path: in_dim <= 128 (and %4==0) -> 4 elems/lane, all 32 lanes active.
    and.b32 %r4, %ind, 3;
    setp.eq.u32 %p2, %r4, 0;
    setp.le.u32 %p, %ind, 128;
    and.pred %p, %p, %p2;
    @%p bra BG16_NARROW;

    shl.b32 %k, %lane, 3;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 1;
    add.u64 %waddr, %waddr, %off;
    shl.b64 %off, %off, 1;
    add.u64 %xaddr, %xaddr, %off;

    mov.f32 %acc, 0.0;
BG16_LOOP:
    setp.lt.u32 %p, %k, %ind;
    @!%p bra BG16_RED;
    ld.global.cs.v4.u32 {%u0, %u1, %u2, %u3}, [%waddr];
    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%xaddr];
    ld.global.nc.v4.f32 {%x4, %x5, %x6, %x7}, [%xaddr + 16];

    mov.b32 {%h0, %h1}, %u0;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;

    mov.b32 {%h0, %h1}, %u1;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x2, %acc;
    fma.rn.f32 %acc, %w1, %x3, %acc;

    mov.b32 {%h0, %h1}, %u2;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x4, %acc;
    fma.rn.f32 %acc, %w1, %x5, %acc;

    mov.b32 {%h0, %h1}, %u3;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x6, %acc;
    fma.rn.f32 %acc, %w1, %x7, %acc;

    add.u64 %waddr, %waddr, 512;
    add.u64 %xaddr, %xaddr, 1024;
    add.u32 %k, %k, 256;
    bra BG16_LOOP;

BG16_NARROW:
    // 4 elems/lane: w v2.u32 (8B), x v4.f32 (16B); step 128 elems.
    shl.b32 %k, %lane, 2;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 1;
    add.u64 %waddr, %waddr, %off;
    shl.b64 %off, %off, 1;
    add.u64 %xaddr, %xaddr, %off;

    mov.f32 %acc, 0.0;
BG16N_LOOP:
    setp.lt.u32 %p, %k, %ind;
    @!%p bra BG16_RED;
    ld.global.cs.v2.u32 {%u0, %u1}, [%waddr];
    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%xaddr];

    mov.b32 {%h0, %h1}, %u0;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;

    mov.b32 {%h0, %h1}, %u1;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x2, %acc;
    fma.rn.f32 %acc, %w1, %x3, %acc;

    add.u64 %waddr, %waddr, 256;
    add.u64 %xaddr, %xaddr, 512;
    add.u32 %k, %k, 128;
    bra BG16N_LOOP;

BG16_RED:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc, 16, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 8, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 4, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 2, 31, %mask;
    add.f32 %acc, %acc, %other;
    shfl.sync.bfly.b32 %other, %acc, 1, 31, %mask;
    add.f32 %acc, %acc, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra BG16_DONE;

    setp.ne.u64 %p, %gate, 0;
    @!%p bra BG16_STORE;
    cvt.u64.u32 %off, %h;
    shl.b64 %off, %off, 2;
    add.u64 %gaddr, %gate, %off;
    ld.global.f32 %gv, [%gaddr];
    neg.f32 %gv, %gv;
    mul.f32 %gv, %gv, 1.44269504;
    ex2.approx.f32 %gv, %gv;
    add.f32 %gv, %gv, 1.0;
    rcp.approx.f32 %gv, %gv;
    mul.f32 %acc, %acc, %gv;

BG16_STORE:
    mad.lo.u32 %k, %h, %ys, %row;
    cvt.u64.u32 %off, %k;
    shl.b64 %off, %off, 2;
    add.u64 %yaddr, %y, %off;
    st.global.f32 [%yaddr], %acc;
BG16_DONE:
    ret;
}

// ============================================================================
// 35. Quantize FP32 activation vector into Q8_1_FWB (512B per 256-float superblock)
//     Grid=(n_super, 1, 1), Block=(32, 1, 1)
//     Per-lane 16B record: { qx_even(u32), qx_odd(u32), d_x(f32), neg8_sum(s32) }
// ============================================================================
.visible .entry quantize_q8_1_fwb_f32(
    .param .u64 p_qx,
    .param .u64 p_x,
    .param .u32 p_n_super,
    .param .u64 p_qx_stride,
    .param .u64 p_x_stride
)
{
    .reg .u64 %qx, %x, %xaddr, %qaddr, %off, %qs, %xs;
    .reg .u32 %s, %l, %n_super, %idx, %mask, %qxe, %qxo, %dx_u, %neg8_u, %by;
    .reg .s32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7, %sum_q, %t_s, %neg8;
    .reg .f32 %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7;
    .reg .f32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %m0, %m1, %m2, %m3;
    .reg .f32 %sb_max, %tmp, %c_eps, %c_127, %dx, %inv_d;
    .reg .pred %p;

    ld.param.u64 %qx, [p_qx];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %qs, [p_qx_stride];
    ld.param.u64 %xs, [p_x_stride];

    mov.u32 %by, %ctaid.y;
    cvt.u64.u32 %off, %by;
    mul.lo.u64 %qs, %qs, %off;
    mul.lo.u64 %xs, %xs, %off;
    add.u64 %qx, %qx, %qs;
    add.u64 %x, %x, %xs;

    mov.u32 %s, %ctaid.x;
    setp.ge.u32 %p, %s, %n_super;
    @%p bra Q8_DONE;

    mov.u32 %l, %tid.x;
    shl.b32 %idx, %s, 8;
    mad.lo.u32 %idx, %l, 8, %idx;
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %xaddr, %x, %off;

    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%xaddr];
    ld.global.v4.f32 {%x4, %x5, %x6, %x7}, [%xaddr + 16];

    abs.f32 %a0, %x0;
    abs.f32 %a1, %x1;
    abs.f32 %a2, %x2;
    abs.f32 %a3, %x3;
    abs.f32 %a4, %x4;
    abs.f32 %a5, %x5;
    abs.f32 %a6, %x6;
    abs.f32 %a7, %x7;

    max.f32 %m0, %a0, %a1;
    max.f32 %m1, %a2, %a3;
    max.f32 %m2, %a4, %a5;
    max.f32 %m3, %a6, %a7;
    max.f32 %m0, %m0, %m1;
    max.f32 %m2, %m2, %m3;
    max.f32 %sb_max, %m0, %m2;

    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %tmp, %sb_max, 1, 31, %mask;
    max.f32 %sb_max, %sb_max, %tmp;
    shfl.sync.bfly.b32 %tmp, %sb_max, 2, 31, %mask;
    max.f32 %sb_max, %sb_max, %tmp;

    mov.f32 %c_eps, 1.0e-12;
    max.f32 %sb_max, %sb_max, %c_eps;

    mov.f32 %c_127, 127.0;
    div.rn.f32 %dx, %sb_max, %c_127;
    div.rn.f32 %inv_d, %c_127, %sb_max;

    mul.f32 %tmp, %x0, %inv_d;
    cvt.rni.s32.f32 %q0, %tmp;
    min.s32 %q0, %q0, 127;
    max.s32 %q0, %q0, -127;

    mul.f32 %tmp, %x1, %inv_d;
    cvt.rni.s32.f32 %q1, %tmp;
    min.s32 %q1, %q1, 127;
    max.s32 %q1, %q1, -127;

    mul.f32 %tmp, %x2, %inv_d;
    cvt.rni.s32.f32 %q2, %tmp;
    min.s32 %q2, %q2, 127;
    max.s32 %q2, %q2, -127;

    mul.f32 %tmp, %x3, %inv_d;
    cvt.rni.s32.f32 %q3, %tmp;
    min.s32 %q3, %q3, 127;
    max.s32 %q3, %q3, -127;

    mul.f32 %tmp, %x4, %inv_d;
    cvt.rni.s32.f32 %q4, %tmp;
    min.s32 %q4, %q4, 127;
    max.s32 %q4, %q4, -127;

    mul.f32 %tmp, %x5, %inv_d;
    cvt.rni.s32.f32 %q5, %tmp;
    min.s32 %q5, %q5, 127;
    max.s32 %q5, %q5, -127;

    mul.f32 %tmp, %x6, %inv_d;
    cvt.rni.s32.f32 %q6, %tmp;
    min.s32 %q6, %q6, 127;
    max.s32 %q6, %q6, -127;

    mul.f32 %tmp, %x7, %inv_d;
    cvt.rni.s32.f32 %q7, %tmp;
    min.s32 %q7, %q7, 127;
    max.s32 %q7, %q7, -127;

    and.b32 %qxe, %q0, 0xff;
    bfi.b32 %qxe, %q2, %qxe, 8, 8;
    bfi.b32 %qxe, %q4, %qxe, 16, 8;
    bfi.b32 %qxe, %q6, %qxe, 24, 8;

    and.b32 %qxo, %q1, 0xff;
    bfi.b32 %qxo, %q3, %qxo, 8, 8;
    bfi.b32 %qxo, %q5, %qxo, 16, 8;
    bfi.b32 %qxo, %q7, %qxo, 24, 8;

    add.s32 %sum_q, %q0, %q1;
    add.s32 %t_s, %q2, %q3;
    add.s32 %sum_q, %sum_q, %t_s;
    add.s32 %t_s, %q4, %q5;
    add.s32 %sum_q, %sum_q, %t_s;
    add.s32 %t_s, %q6, %q7;
    add.s32 %sum_q, %sum_q, %t_s;
    mul.lo.s32 %neg8, %sum_q, -8;

    mov.b32 %dx_u, %dx;
    mov.b32 %neg8_u, %neg8;

    mul.wide.u32 %off, %s, 512;
    cvt.u64.u32 %xaddr, %l;
    shl.b64 %xaddr, %xaddr, 4;
    add.u64 %qaddr, %qx, %off;
    add.u64 %qaddr, %qaddr, %xaddr;
    st.global.v4.u32 [%qaddr], {%qxe, %qxo, %dx_u, %neg8_u};
Q8_DONE:
    ret;
}

// ============================================================================
// 35b. Fused SwiGLU + Q8_1 quantize for batched MoE GU output:
//     Identical to quantize_q8_1_fwb_f32, but each element x[i] is first
//     replaced by silu(g[i]) * u[i] where g = x[i], u = x[i + up_off].
//     Replaces the separate swiglu_moe_f32 launch on the MoE path.
//     Extra param p_up_off = byte offset from gate elem to matching up elem.
// ============================================================================
.visible .entry quantize_q8_1_swiglu_fwb_f32(
    .param .u64 p_qx,
    .param .u64 p_x,
    .param .u32 p_n_super,
    .param .u64 p_qx_stride,
    .param .u64 p_x_stride,
    .param .u64 p_up_off
)
{
    .reg .u64 %qx, %x, %xaddr, %uaddr, %qaddr, %off, %qs, %xs, %uo;
    .reg .u32 %s, %l, %n_super, %idx, %mask, %qxe, %qxo, %dx_u, %neg8_u, %by;
    .reg .s32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7, %sum_q, %t_s, %neg8;
    .reg .f32 %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7;
    .reg .f32 %u0, %u1, %u2, %u3, %u4, %u5, %u6, %u7;
    .reg .f32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %m0, %m1, %m2, %m3;
    .reg .f32 %sb_max, %tmp, %c_eps, %c_127, %dx, %inv_d, %ng, %sig;
    .reg .pred %p;

    ld.param.u64 %qx, [p_qx];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %qs, [p_qx_stride];
    ld.param.u64 %xs, [p_x_stride];
    ld.param.u64 %uo, [p_up_off];

    mov.u32 %by, %ctaid.y;
    cvt.u64.u32 %off, %by;
    mul.lo.u64 %qs, %qs, %off;
    mul.lo.u64 %xs, %xs, %off;
    add.u64 %qx, %qx, %qs;
    add.u64 %x, %x, %xs;

    mov.u32 %s, %ctaid.x;
    setp.ge.u32 %p, %s, %n_super;
    @%p bra Q8S_DONE;

    mov.u32 %l, %tid.x;
    shl.b32 %idx, %s, 8;
    mad.lo.u32 %idx, %l, 8, %idx;
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %xaddr, %x, %off;
    add.u64 %uaddr, %xaddr, %uo;

    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%xaddr];
    ld.global.v4.f32 {%x4, %x5, %x6, %x7}, [%xaddr + 16];
    ld.global.v4.f32 {%u0, %u1, %u2, %u3}, [%uaddr];
    ld.global.v4.f32 {%u4, %u5, %u6, %u7}, [%uaddr + 16];

    // xJ = silu(xJ) * uJ  (same approx ops as swiglu_moe_f32)
    neg.f32 %ng, %x0;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %sig, %ng;
    add.f32 %sig, %sig, 1.0;
    rcp.approx.f32 %sig, %sig;
    mul.f32 %x0, %x0, %sig;
    mul.f32 %x0, %x0, %u0;

    neg.f32 %ng, %x1;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %sig, %ng;
    add.f32 %sig, %sig, 1.0;
    rcp.approx.f32 %sig, %sig;
    mul.f32 %x1, %x1, %sig;
    mul.f32 %x1, %x1, %u1;

    neg.f32 %ng, %x2;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %sig, %ng;
    add.f32 %sig, %sig, 1.0;
    rcp.approx.f32 %sig, %sig;
    mul.f32 %x2, %x2, %sig;
    mul.f32 %x2, %x2, %u2;

    neg.f32 %ng, %x3;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %sig, %ng;
    add.f32 %sig, %sig, 1.0;
    rcp.approx.f32 %sig, %sig;
    mul.f32 %x3, %x3, %sig;
    mul.f32 %x3, %x3, %u3;

    neg.f32 %ng, %x4;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %sig, %ng;
    add.f32 %sig, %sig, 1.0;
    rcp.approx.f32 %sig, %sig;
    mul.f32 %x4, %x4, %sig;
    mul.f32 %x4, %x4, %u4;

    neg.f32 %ng, %x5;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %sig, %ng;
    add.f32 %sig, %sig, 1.0;
    rcp.approx.f32 %sig, %sig;
    mul.f32 %x5, %x5, %sig;
    mul.f32 %x5, %x5, %u5;

    neg.f32 %ng, %x6;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %sig, %ng;
    add.f32 %sig, %sig, 1.0;
    rcp.approx.f32 %sig, %sig;
    mul.f32 %x6, %x6, %sig;
    mul.f32 %x6, %x6, %u6;

    neg.f32 %ng, %x7;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %sig, %ng;
    add.f32 %sig, %sig, 1.0;
    rcp.approx.f32 %sig, %sig;
    mul.f32 %x7, %x7, %sig;
    mul.f32 %x7, %x7, %u7;

    abs.f32 %a0, %x0;
    abs.f32 %a1, %x1;
    abs.f32 %a2, %x2;
    abs.f32 %a3, %x3;
    abs.f32 %a4, %x4;
    abs.f32 %a5, %x5;
    abs.f32 %a6, %x6;
    abs.f32 %a7, %x7;

    max.f32 %m0, %a0, %a1;
    max.f32 %m1, %a2, %a3;
    max.f32 %m2, %a4, %a5;
    max.f32 %m3, %a6, %a7;
    max.f32 %m0, %m0, %m1;
    max.f32 %m2, %m2, %m3;
    max.f32 %sb_max, %m0, %m2;

    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %tmp, %sb_max, 1, 31, %mask;
    max.f32 %sb_max, %sb_max, %tmp;
    shfl.sync.bfly.b32 %tmp, %sb_max, 2, 31, %mask;
    max.f32 %sb_max, %sb_max, %tmp;

    mov.f32 %c_eps, 1.0e-12;
    max.f32 %sb_max, %sb_max, %c_eps;

    mov.f32 %c_127, 127.0;
    div.rn.f32 %dx, %sb_max, %c_127;
    div.rn.f32 %inv_d, %c_127, %sb_max;

    mul.f32 %tmp, %x0, %inv_d;
    cvt.rni.s32.f32 %q0, %tmp;
    min.s32 %q0, %q0, 127;
    max.s32 %q0, %q0, -127;

    mul.f32 %tmp, %x1, %inv_d;
    cvt.rni.s32.f32 %q1, %tmp;
    min.s32 %q1, %q1, 127;
    max.s32 %q1, %q1, -127;

    mul.f32 %tmp, %x2, %inv_d;
    cvt.rni.s32.f32 %q2, %tmp;
    min.s32 %q2, %q2, 127;
    max.s32 %q2, %q2, -127;

    mul.f32 %tmp, %x3, %inv_d;
    cvt.rni.s32.f32 %q3, %tmp;
    min.s32 %q3, %q3, 127;
    max.s32 %q3, %q3, -127;

    mul.f32 %tmp, %x4, %inv_d;
    cvt.rni.s32.f32 %q4, %tmp;
    min.s32 %q4, %q4, 127;
    max.s32 %q4, %q4, -127;

    mul.f32 %tmp, %x5, %inv_d;
    cvt.rni.s32.f32 %q5, %tmp;
    min.s32 %q5, %q5, 127;
    max.s32 %q5, %q5, -127;

    mul.f32 %tmp, %x6, %inv_d;
    cvt.rni.s32.f32 %q6, %tmp;
    min.s32 %q6, %q6, 127;
    max.s32 %q6, %q6, -127;

    mul.f32 %tmp, %x7, %inv_d;
    cvt.rni.s32.f32 %q7, %tmp;
    min.s32 %q7, %q7, 127;
    max.s32 %q7, %q7, -127;

    and.b32 %qxe, %q0, 0xff;
    bfi.b32 %qxe, %q2, %qxe, 8, 8;
    bfi.b32 %qxe, %q4, %qxe, 16, 8;
    bfi.b32 %qxe, %q6, %qxe, 24, 8;

    and.b32 %qxo, %q1, 0xff;
    bfi.b32 %qxo, %q3, %qxo, 8, 8;
    bfi.b32 %qxo, %q5, %qxo, 16, 8;
    bfi.b32 %qxo, %q7, %qxo, 24, 8;

    add.s32 %sum_q, %q0, %q1;
    add.s32 %t_s, %q2, %q3;
    add.s32 %sum_q, %sum_q, %t_s;
    add.s32 %t_s, %q4, %q5;
    add.s32 %sum_q, %sum_q, %t_s;
    add.s32 %t_s, %q6, %q7;
    add.s32 %sum_q, %sum_q, %t_s;
    mul.lo.s32 %neg8, %sum_q, -8;

    mov.b32 %dx_u, %dx;
    mov.b32 %neg8_u, %neg8;

    mul.wide.u32 %off, %s, 512;
    cvt.u64.u32 %xaddr, %l;
    shl.b64 %xaddr, %xaddr, 4;
    add.u64 %qaddr, %qx, %off;
    add.u64 %qaddr, %qaddr, %xaddr;
    st.global.v4.u32 [%qaddr], {%qxe, %qxo, %dx_u, %neg8_u};
Q8S_DONE:
    ret;
}

// ============================================================================
// 36. DP4A Q4_FWB Warp-Packed GEMV: y = W * qx (+ res)
//     Grid=(ceil(rows/16), 1, 1), Block=(128, 1, 1)
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mrp_dp4a(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_qx,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_res
)
{
    .reg .u64 %y, %w, %qx, %res, %rb0, %a0, %saddr, %x_addr, %y_addr, %off, %rs64, %t64, %off32u;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %s;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3;
    .reg .u32 %pk0n, %pk1n, %pk2n, %pk3n;
    .reg .u32 %pk0nn, %pk1nn, %pk2nn, %pk3nn;
    .reg .u32 %q, %sb, %suboff, %off32, %mask, %we, %wo, %qxe_u, %qxo_u, %dx_u, %neg8_u;
    .reg .s32 %qxe, %qxo, %neg8s, %idot;
    .reg .f16 %scale_h, %scale_hn;
    .reg .f32 %scal, %scaln, %dx, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3, %blk, %other;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %qx, [p_qx];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %res, [p_res];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    mad.lo.u32 %row0, %wg, 4, 0;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra DP4A_DONE;

    // group base: rb0 = w + wg * (n_pairs * 1152), n_pairs = ceil(n_super/2)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %rb0, %t64;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %x_addr, %qx, %t64;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.u32 %mask, 0xffffffff;

    // Prime iteration-0 AND iteration-1 weight/scale loads (depth-2 pipeline,
    // same scheme as quant_gemv_q4_fwb_mrp). qx stays a synchronous in-loop
    // load (L2-resident, like the f32 x path).
    // Pair-packed: packed addr for superblock t = a0_t - (t&1)*64,
    // scale addr = saddr_t + 512 - (t&1)*512.
    setp.lt.u32 %p, %s, %n_super;
    @%p ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%a0];
    @%p ld.global.cs.b16 %scale_h, [%saddr + 512];
    mov.f32 %scal, 0.0;
    @%ps cvt.f32.f16 %scal, %scale_h;

    add.u32 %off32, %s, 1;
    setp.lt.u32 %p, %off32, %n_super;
    @%p ld.global.cs.v4.u32 {%pk0n, %pk1n, %pk2n, %pk3n}, [%a0 + 512];
    @%p ld.global.cs.b16 %scale_hn, [%saddr + 576];
    mov.f32 %scaln, 0.0;
    @%ps cvt.f32.f16 %scaln, %scale_hn;

DP4A_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra DP4A_REDUCE;

    // Software prefetch depth-2: superblock s+2 weights + scale.
    add.u32 %off32, %s, 2;
    setp.lt.u32 %p, %off32, %n_super;
    and.b32 %off32, %off32, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %a0, 1152;
    sub.u64 %off, %off, %t64;
    @%p ld.global.cs.v4.u32 {%pk0nn, %pk1nn, %pk2nn, %pk3nn}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 1664;
    sub.u64 %off, %off, %t64;
    @%p ld.global.cs.b16 %scale_hn, [%off];

    ld.global.nc.L2::128B.v4.u32 {%qxe_u, %qxo_u, %dx_u, %neg8_u}, [%x_addr];
    mov.b32 %qxe, %qxe_u;
    mov.b32 %qxo, %qxo_u;
    mov.b32 %dx, %dx_u;
    mov.b32 %neg8s, %neg8_u;

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    mul.f32 %sc0, %sc0, %dx;
    mul.f32 %sc1, %sc1, %dx;
    mul.f32 %sc2, %sc2, %dx;
    mul.f32 %sc3, %sc3, %dx;

    @!%pv0 bra DP4A_R1;
    and.b32 %we, %pk0, 0x0F0F0F0F;
    shr.u32 %wo, %pk0, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc0, %blk, %sc0, %acc0;
DP4A_R1:
    @!%pv1 bra DP4A_R2;
    and.b32 %we, %pk1, 0x0F0F0F0F;
    shr.u32 %wo, %pk1, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc1, %blk, %sc1, %acc1;
DP4A_R2:
    @!%pv2 bra DP4A_R3;
    and.b32 %we, %pk2, 0x0F0F0F0F;
    shr.u32 %wo, %pk2, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc2, %blk, %sc2, %acc2;
DP4A_R3:
    @!%pv3 bra DP4A_NEXT;
    and.b32 %we, %pk3, 0x0F0F0F0F;
    shr.u32 %wo, %pk3, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc3, %blk, %sc3, %acc3;
DP4A_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 512;
    add.u32 %s, %s, 1;
    // Rotate depth-2 pipeline: cur<-nxt<-nn.
    mov.u32 %pk0, %pk0n;
    mov.u32 %pk1, %pk1n;
    mov.u32 %pk2, %pk2n;
    mov.u32 %pk3, %pk3n;
    mov.u32 %pk0n, %pk0nn;
    mov.u32 %pk1n, %pk1nn;
    mov.u32 %pk2n, %pk2nn;
    mov.u32 %pk3n, %pk3nn;
    mov.f32 %scal, %scaln;
    mov.f32 %scaln, 0.0;
    @%ps cvt.f32.f16 %scaln, %scale_hn;
    bra DP4A_LOOP;

DP4A_REDUCE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra DP4A_R1D;
    @!%pv0 bra DP4A_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra DP4A_R0S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc0, %acc0, %blk;
DP4A_R0S:
    st.global.f32 [%y_addr], %acc0;
DP4A_R1D:
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra DP4A_R2D;
    @!%pv1 bra DP4A_R2D;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra DP4A_R1S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc1, %acc1, %blk;
DP4A_R1S:
    st.global.f32 [%y_addr], %acc1;
DP4A_R2D:
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra DP4A_R3D;
    @!%pv2 bra DP4A_R3D;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra DP4A_R2S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc2, %acc2, %blk;
DP4A_R2S:
    st.global.f32 [%y_addr], %acc2;
DP4A_R3D:
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra DP4A_DONE;
    @!%pv3 bra DP4A_DONE;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra DP4A_R3S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc3, %acc3, %blk;
DP4A_R3S:
    st.global.f32 [%y_addr], %acc3;

DP4A_DONE:
    ret;
}

// ============================================================================
// 36b. Batched DP4A Q4_FWB Warp-Packed GEMM (prefill).
//     Identical math to quant_gemv_q4_fwb_mrp_dp4a per token, plus ctid.y
//     batch offsets for y/qx/res (all strides in BYTES; res_stride must be 0
//     when res == 0). Grid=(ceil(rows/16), m, 1), Block=(128,1,1).
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mrp_dp4a_batch(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_qx,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_res,
    .param .u64 p_y_stride,
    .param .u64 p_x_stride,
    .param .u64 p_res_stride
)
{
    .reg .u64 %y, %w, %qx, %res, %rb0, %a0, %saddr, %x_addr, %y_addr, %off, %rs64, %t64, %off32u;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %s;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3;
    .reg .u32 %pk0n, %pk1n, %pk2n, %pk3n;
    .reg .u32 %pk0nn, %pk1nn, %pk2nn, %pk3nn;
    .reg .u32 %q, %sb, %suboff, %off32, %mask, %we, %wo, %qxe_u, %qxo_u, %dx_u, %neg8_u;
    .reg .s32 %qxe, %qxo, %neg8s, %idot;
    .reg .f16 %scale_h, %scale_hn;
    .reg .f32 %scal, %scaln, %dx, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3, %blk, %other;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %qx, [p_qx];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %res, [p_res];
    ld.param.u64 %t64, [p_y_stride];
    ld.param.u64 %off, [p_x_stride];
    ld.param.u64 %rs64, [p_res_stride];

    mov.u32 %r_bid, %ctaid.y;
    cvt.u64.u32 %off32u, %r_bid;
    mul.lo.u64 %t64, %t64, %off32u;
    add.u64 %y, %y, %t64;
    mul.lo.u64 %off, %off, %off32u;
    add.u64 %qx, %qx, %off;
    mul.lo.u64 %rs64, %rs64, %off32u;
    add.u64 %res, %res, %rs64;
    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    mad.lo.u32 %row0, %wg, 4, 0;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra DP4AB_DONE;

    // group base: rb0 = w + wg * (n_pairs * 1152), n_pairs = ceil(n_super/2)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %rb0, %t64;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %x_addr, %qx, %t64;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.u32 %mask, 0xffffffff;

    // Prime iteration-0 AND iteration-1 weight/scale loads (depth-2 pipeline,
    // same scheme as quant_gemv_q4_fwb_mrp). qx stays a synchronous in-loop
    // load (L2-resident, like the f32 x path).
    // Pair-packed: packed addr for superblock t = a0_t - (t&1)*64,
    // scale addr = saddr_t + 512 - (t&1)*512.
    setp.lt.u32 %p, %s, %n_super;
    @%p ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%a0];
    @%p ld.global.cs.b16 %scale_h, [%saddr + 512];
    mov.f32 %scal, 0.0;
    @%ps cvt.f32.f16 %scal, %scale_h;

    add.u32 %off32, %s, 1;
    setp.lt.u32 %p, %off32, %n_super;
    @%p ld.global.cs.v4.u32 {%pk0n, %pk1n, %pk2n, %pk3n}, [%a0 + 512];
    @%p ld.global.cs.b16 %scale_hn, [%saddr + 576];
    mov.f32 %scaln, 0.0;
    @%ps cvt.f32.f16 %scaln, %scale_hn;

DP4AB_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra DP4AB_REDUCE;

    // Software prefetch depth-2: superblock s+2 weights + scale.
    add.u32 %off32, %s, 2;
    setp.lt.u32 %p, %off32, %n_super;
    and.b32 %off32, %off32, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %a0, 1152;
    sub.u64 %off, %off, %t64;
    @%p ld.global.cs.v4.u32 {%pk0nn, %pk1nn, %pk2nn, %pk3nn}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 1664;
    sub.u64 %off, %off, %t64;
    @%p ld.global.cs.b16 %scale_hn, [%off];

    ld.global.nc.L2::128B.v4.u32 {%qxe_u, %qxo_u, %dx_u, %neg8_u}, [%x_addr];
    mov.b32 %qxe, %qxe_u;
    mov.b32 %qxo, %qxo_u;
    mov.b32 %dx, %dx_u;
    mov.b32 %neg8s, %neg8_u;

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    mul.f32 %sc0, %sc0, %dx;
    mul.f32 %sc1, %sc1, %dx;
    mul.f32 %sc2, %sc2, %dx;
    mul.f32 %sc3, %sc3, %dx;

    @!%pv0 bra DP4AB_R1;
    and.b32 %we, %pk0, 0x0F0F0F0F;
    shr.u32 %wo, %pk0, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc0, %blk, %sc0, %acc0;
DP4AB_R1:
    @!%pv1 bra DP4AB_R2;
    and.b32 %we, %pk1, 0x0F0F0F0F;
    shr.u32 %wo, %pk1, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc1, %blk, %sc1, %acc1;
DP4AB_R2:
    @!%pv2 bra DP4AB_R3;
    and.b32 %we, %pk2, 0x0F0F0F0F;
    shr.u32 %wo, %pk2, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc2, %blk, %sc2, %acc2;
DP4AB_R3:
    @!%pv3 bra DP4AB_NEXT;
    and.b32 %we, %pk3, 0x0F0F0F0F;
    shr.u32 %wo, %pk3, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc3, %blk, %sc3, %acc3;
DP4AB_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 512;
    add.u32 %s, %s, 1;
    // Rotate depth-2 pipeline: cur<-nxt<-nn.
    mov.u32 %pk0, %pk0n;
    mov.u32 %pk1, %pk1n;
    mov.u32 %pk2, %pk2n;
    mov.u32 %pk3, %pk3n;
    mov.u32 %pk0n, %pk0nn;
    mov.u32 %pk1n, %pk1nn;
    mov.u32 %pk2n, %pk2nn;
    mov.u32 %pk3n, %pk3nn;
    mov.f32 %scal, %scaln;
    mov.f32 %scaln, 0.0;
    @%ps cvt.f32.f16 %scaln, %scale_hn;
    bra DP4AB_LOOP;

DP4AB_REDUCE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra DP4AB_R1D;
    @!%pv0 bra DP4AB_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra DP4AB_R0S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc0, %acc0, %blk;
DP4AB_R0S:
    st.global.f32 [%y_addr], %acc0;
DP4AB_R1D:
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra DP4AB_R2D;
    @!%pv1 bra DP4AB_R2D;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra DP4AB_R1S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc1, %acc1, %blk;
DP4AB_R1S:
    st.global.f32 [%y_addr], %acc1;
DP4AB_R2D:
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra DP4AB_R3D;
    @!%pv2 bra DP4AB_R3D;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra DP4AB_R2S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc2, %acc2, %blk;
DP4AB_R2S:
    st.global.f32 [%y_addr], %acc2;
DP4AB_R3D:
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra DP4AB_DONE;
    @!%pv3 bra DP4AB_DONE;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra DP4AB_R3S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc3, %acc3, %blk;
DP4AB_R3S:
    st.global.f32 [%y_addr], %acc3;

DP4AB_DONE:
    ret;
}


// ============================================================================
// 37. Indexed DP4A Q4_FWB Warp-Packed GEMV for CUDA-Graph MoE
//     Grid=(ceil(rows/16), batch_y, 1), Block=(128, 1, 1)
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mrp_dp4a_indexed(
    .param .u64 p_y,
    .param .u64 p_w_base,
    .param .u64 p_qx,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_exp_idx,
    .param .u32 p_k_slot,
    .param .u64 p_exp_stride,
    .param .u64 p_res,
    .param .u64 p_y_stride,
    .param .u64 p_x_stride
)
{
    .reg .u64 %y, %w, %qx, %res, %rb0, %a0, %saddr, %x_addr, %y_addr, %off, %rs64, %t64, %off32u, %eidx_ptr, %estride;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %s, %k_slot, %eid;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3;
    .reg .u32 %q, %sb, %suboff, %off32, %mask, %we, %wo, %qxe_u, %qxo_u, %dx_u, %neg8_u;
    .reg .s32 %qxe, %qxo, %neg8s, %idot;
    .reg .f16 %scale_h;
    .reg .f32 %scal, %dx, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3, %blk, %other;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w_base];
    ld.param.u64 %qx, [p_qx];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %eidx_ptr, [p_exp_idx];
    ld.param.u32 %k_slot, [p_k_slot];
    ld.param.u64 %estride, [p_exp_stride];
    ld.param.u64 %res, [p_res];

    mov.u32 %r_bid, %ctaid.y;
    add.u32 %k_slot, %k_slot, %r_bid;
    cvt.u64.u32 %off, %r_bid;
    ld.param.u64 %t64, [p_y_stride];
    mul.lo.u64 %t64, %t64, %off;
    add.u64 %y, %y, %t64;
    ld.param.u64 %t64, [p_x_stride];
    mul.lo.u64 %t64, %t64, %off;
    add.u64 %qx, %qx, %t64;

    cvt.u64.u32 %t64, %k_slot;
    shl.b64 %t64, %t64, 2;
    add.u64 %eidx_ptr, %eidx_ptr, %t64;
    ld.global.u32 %eid, [%eidx_ptr];
    cvt.u64.u32 %t64, %eid;
    mul.lo.u64 %off, %t64, %estride;
    add.u64 %w, %w, %off;

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    mad.lo.u32 %row0, %wg, 4, 0;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra IDP4A_DONE;

    // group base: rb0 = w + wg * (n_pairs * 1152), n_pairs = ceil(n_super/2)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %rb0, %t64;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %x_addr, %qx, %t64;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.u32 %mask, 0xffffffff;

IDP4A_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra IDP4A_REDUCE;

    // pair-packed fixups for superblock s: packed = a0 - (s&1)*64,
    // scale = saddr + 512 - (s&1)*512
    and.b32 %off32, %s, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    sub.u64 %off, %a0, %t64;
    ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 512;
    sub.u64 %off, %off, %t64;
    mov.f32 %scal, 0.0;
    @%ps ld.global.cs.b16 %scale_h, [%off];
    @%ps cvt.f32.f16 %scal, %scale_h;

    ld.global.nc.L2::128B.v4.u32 {%qxe_u, %qxo_u, %dx_u, %neg8_u}, [%x_addr];
    mov.b32 %qxe, %qxe_u;
    mov.b32 %qxo, %qxo_u;
    mov.b32 %dx, %dx_u;
    mov.b32 %neg8s, %neg8_u;

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    mul.f32 %sc0, %sc0, %dx;
    mul.f32 %sc1, %sc1, %dx;
    mul.f32 %sc2, %sc2, %dx;
    mul.f32 %sc3, %sc3, %dx;

    @!%pv0 bra IDP4A_R1;
    and.b32 %we, %pk0, 0x0F0F0F0F;
    shr.u32 %wo, %pk0, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc0, %blk, %sc0, %acc0;
IDP4A_R1:
    @!%pv1 bra IDP4A_R2;
    and.b32 %we, %pk1, 0x0F0F0F0F;
    shr.u32 %wo, %pk1, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc1, %blk, %sc1, %acc1;
IDP4A_R2:
    @!%pv2 bra IDP4A_R3;
    and.b32 %we, %pk2, 0x0F0F0F0F;
    shr.u32 %wo, %pk2, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc2, %blk, %sc2, %acc2;
IDP4A_R3:
    @!%pv3 bra IDP4A_NEXT;
    and.b32 %we, %pk3, 0x0F0F0F0F;
    shr.u32 %wo, %pk3, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %acc3, %blk, %sc3, %acc3;
IDP4A_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 512;
    add.u32 %s, %s, 1;
    bra IDP4A_LOOP;

IDP4A_REDUCE:
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra IDP4A_R1D;
    @!%pv0 bra IDP4A_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra IDP4A_R0S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc0, %acc0, %blk;
IDP4A_R0S:
    st.global.f32 [%y_addr], %acc0;
IDP4A_R1D:
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra IDP4A_R2D;
    @!%pv1 bra IDP4A_R2D;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra IDP4A_R1S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc1, %acc1, %blk;
IDP4A_R1S:
    st.global.f32 [%y_addr], %acc1;
IDP4A_R2D:
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra IDP4A_R3D;
    @!%pv2 bra IDP4A_R3D;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra IDP4A_R2S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc2, %acc2, %blk;
IDP4A_R2S:
    st.global.f32 [%y_addr], %acc2;
IDP4A_R3D:
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra IDP4A_DONE;
    @!%pv3 bra IDP4A_DONE;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra IDP4A_R3S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc3, %acc3, %blk;
IDP4A_R3S:
    st.global.f32 [%y_addr], %acc3;
IDP4A_DONE:
    ret;
}

// ============================================================================
// 38. Fused MoE Down-Projection + Weighted Residual Reduction (DP4A Q4_FWB MRP)
//     Grid=(ceil(rows/8), 1, 1), Block=(128, 1, 1) -> 2 rows/warp, 8 rows/block
//     x[row] += sum_{k=0..n_slots-1} exp_wts[k] * (W[exp_idx[k]][row] * qx[k])
// ============================================================================
.visible .entry moe_down_reduce_dp4a_f32(
    .param .u64 p_x,
    .param .u64 p_w_base,
    .param .u64 p_qx_base,
    .param .u64 p_exp_idx,
    .param .u64 p_exp_wts,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_exp_stride,
    .param .u64 p_qx_stride,
    .param .u32 p_n_slots
)
{
    .shared .u32 s_eidx[16];
    .shared .f32 s_ewt[16];

    .reg .u64 %x, %w_base, %qx_base, %eidx_ptr, %ewts_ptr, %estride, %qx_stride;
    .reg .u64 %rb0, %a0, %saddr, %x_addr, %off, %rs64, %t64, %wg_off;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %wg_mrp, %pair, %pair_off, %pair_soff;
    .reg .u32 %rows, %n_super, %n_slots, %row0, %row_s, %k, %s, %eid;
    .reg .u32 %pk0, %pk1, %q, %sb, %suboff, %off32, %mask, %we, %wo;
    .reg .u32 %qxe_u, %qxo_u, %dx_u, %neg8_u, %sbase32, %saddr32, %soff32;
    .reg .s32 %qxe, %qxo, %neg8s, %idot;
    .reg .f16 %scale_h;
    .reg .f32 %ewt, %scal, %dx, %sc0, %sc1, %acc0, %acc1, %tacc0, %tacc1, %blk, %other;
    .reg .pred %p, %ps, %pv0, %pv1, %p_lt16;

    ld.param.u64 %x, [p_x];
    ld.param.u64 %w_base, [p_w_base];
    ld.param.u64 %qx_base, [p_qx_base];
    ld.param.u64 %eidx_ptr, [p_exp_idx];
    ld.param.u64 %ewts_ptr, [p_exp_wts];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %estride, [p_exp_stride];
    ld.param.u64 %qx_stride, [p_qx_stride];
    ld.param.u32 %n_slots, [p_n_slots];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;

    // Cache expert indices & weights in shared memory before any early exit
    setp.lt.u32 %p, %r_tid, %n_slots;
    setp.lt.u32 %p_lt16, %r_tid, 16;
    and.pred %p, %p, %p_lt16;
    @!%p bra MDR_BAR;
    cvt.u64.u32 %off, %r_tid;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %eidx_ptr, %off;
    ld.global.u32 %eid, [%t64];
    add.u64 %t64, %ewts_ptr, %off;
    ld.global.f32 %ewt, [%t64];
    shl.b32 %soff32, %r_tid, 2;
    mov.u32 %sbase32, s_eidx;
    add.u32 %saddr32, %sbase32, %soff32;
    st.shared.u32 [%saddr32], %eid;
    mov.u32 %sbase32, s_ewt;
    add.u32 %saddr32, %sbase32, %soff32;
    st.shared.f32 [%saddr32], %ewt;
MDR_BAR:
    bar.sync 0;

    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    shl.b32 %row0, %wg, 1;
    setp.ge.u32 %p, %row0, %rows;
    @%p bra MDR_DONE;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;

    shr.u32 %wg_mrp, %wg, 1;
    and.b32 %pair, %wg, 1;
    mul.lo.u32 %pair_off, %pair, 8;
    shl.b32 %pair_soff, %pair, 5;

    // group stride = n_pairs * 1152, n_pairs = ceil(n_super/2) (pair-packed)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg_mrp;
    mul.lo.u64 %wg_off, %t64, %rs64;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;       // 0 for lanes 0..7, 1 for lanes 8..15
    setp.lt.u32 %p_lt16, %lane, 16;
    add.u32 %off32, %row0, %row_s;
    setp.lt.u32 %ps, %off32, %rows;
    and.pred %ps, %ps, %p_lt16;

    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.u32 %mask, 0xffffffff;
    mov.u32 %k, 0;

MDR_SLOT_LOOP:
    setp.ge.u32 %p, %k, %n_slots;
    @%p bra MDR_REDUCE;

    shl.b32 %soff32, %k, 2;
    mov.u32 %sbase32, s_eidx;
    add.u32 %saddr32, %sbase32, %soff32;
    ld.shared.u32 %eid, [%saddr32];
    mov.u32 %sbase32, s_ewt;
    add.u32 %saddr32, %sbase32, %soff32;
    ld.shared.f32 %ewt, [%saddr32];

    cvt.u64.u32 %t64, %eid;
    mul.lo.u64 %off, %t64, %estride;
    add.u64 %rb0, %w_base, %off;
    add.u64 %rb0, %rb0, %wg_off;

    mad.lo.u32 %q, %lane, 16, %pair_off;
    cvt.u64.u32 %t64, %q;
    add.u64 %a0, %rb0, %t64;

    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %pair_soff;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    cvt.u64.u32 %t64, %k;
    mul.lo.u64 %off, %t64, %qx_stride;
    add.u64 %x_addr, %qx_base, %off;
    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %x_addr, %x_addr, %t64;

    mov.f32 %tacc0, 0.0;
    mov.f32 %tacc1, 0.0;
    mov.u32 %s, 0;

MDR_SUPER_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra MDR_SLOT_ACC;

    // pair-packed fixups for superblock s: packed = a0 - (s&1)*64,
    // scale = saddr + 512 - (s&1)*512
    and.b32 %off32, %s, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    sub.u64 %off, %a0, %t64;
    ld.global.cs.v2.u32 {%pk0, %pk1}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 512;
    sub.u64 %off, %off, %t64;
    mov.f32 %scal, 0.0;
    @%ps ld.global.cs.b16 %scale_h, [%off];
    @%ps cvt.f32.f16 %scal, %scale_h;

    ld.global.nc.L2::128B.v4.u32 {%qxe_u, %qxo_u, %dx_u, %neg8_u}, [%x_addr];
    mov.b32 %qxe, %qxe_u;
    mov.b32 %qxo, %qxo_u;
    mov.b32 %dx, %dx_u;
    mov.b32 %neg8s, %neg8_u;

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    mul.f32 %sc0, %sc0, %dx;
    mul.f32 %sc1, %sc1, %dx;

    @!%pv0 bra MDR_R1;
    and.b32 %we, %pk0, 0x0F0F0F0F;
    shr.u32 %wo, %pk0, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %tacc0, %blk, %sc0, %tacc0;
MDR_R1:
    @!%pv1 bra MDR_SUPER_NEXT;
    and.b32 %we, %pk1, 0x0F0F0F0F;
    shr.u32 %wo, %pk1, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %tacc1, %blk, %sc1, %tacc1;
MDR_SUPER_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 512;
    add.u32 %s, %s, 1;
    bra MDR_SUPER_LOOP;

MDR_SLOT_ACC:
    fma.rn.f32 %acc0, %ewt, %tacc0, %acc0;
    fma.rn.f32 %acc1, %ewt, %tacc1, %acc1;
    add.u32 %k, %k, 1;
    bra MDR_SLOT_LOOP;

MDR_REDUCE:
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;

    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra MDR_DONE;
    @!%pv0 bra MDR_WRITE1;
    cvt.u64.u32 %off, %row0;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %x, %off;
    ld.global.f32 %blk, [%t64];
    add.f32 %acc0, %acc0, %blk;
    st.global.f32 [%t64], %acc0;
MDR_WRITE1:
    @!%pv1 bra MDR_DONE;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off, %off32;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %x, %off;
    ld.global.f32 %blk, [%t64];
    add.f32 %acc1, %acc1, %blk;
    st.global.f32 [%t64], %acc1;
MDR_DONE:
    ret;
}

// ============================================================================
// 39. Fused Graph Step Epilogue: store token, clear tok_dev, bump iop (+ counts)
//     Grid=(1,1,1), Block=(1,1,1) (or (32,1,1))
// ============================================================================
.visible .entry store_tok_bump_f32(
    .param .u64 p_ring,
    .param .u64 p_tok_dev,
    .param .u64 p_iop,
    .param .u64 p_counts_opt,
    .param .u32 p_step_i
)
{
    .reg .u64 %ring, %tdev, %iop, %counts, %off, %addr, %zero;
    .reg .u32 %r_tid, %step_i, %tok, %a, %b, %old;
    .reg .pred %p;

    mov.u32 %r_tid, %tid.x;
    setp.ne.u32 %p, %r_tid, 0;
    @%p bra STB_DONE;

    ld.param.u64 %ring, [p_ring];
    ld.param.u64 %tdev, [p_tok_dev];
    ld.param.u64 %iop, [p_iop];
    ld.param.u64 %counts, [p_counts_opt];
    ld.param.u32 %step_i, [p_step_i];

    ld.global.u32 %tok, [%tdev];
    mov.u64 %zero, 0;
    st.global.u64 [%tdev], %zero;

    not.b32 %tok, %tok;
    cvt.u64.u32 %off, %step_i;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %ring, %off;
    st.global.u32 [%addr], %tok;

    ld.global.u32 %a, [%iop];
    ld.global.u32 %b, [%iop + 4];
    add.u32 %a, %a, 1;
    add.u32 %b, %b, 1;
    st.global.u32 [%iop], %a;
    st.global.u32 [%iop + 4], %b;

    setp.ne.u64 %p, %counts, 0;
    @!%p bra STB_DONE;
    cvt.u64.u32 %off, %tok;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %counts, %off;
    atom.global.add.u32 %old, [%addr], 1;
STB_DONE:
    ret;
}

// ============================================================================
// 40. Fused FP32 Inverted-Loop MoE Down Projection + Weighted Residual Add:
//     x[r] += sum_{k=0..n_slots-1} wts[k] * (W_down[eid[k]] * x_in[k])[r]
//     Grid=(ceil(rows/8), 1, 1), Block=(128, 1, 1)  [2 rows/warp, 1024+ warps]
// ============================================================================
.visible .entry moe_down_reduce_f32(
    .param .u64 p_x,
    .param .u64 p_w_base,
    .param .u64 p_x_base,
    .param .u64 p_exp_idx,
    .param .u64 p_exp_wts,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_exp_stride,
    .param .u64 p_x_stride,
    .param .u32 p_n_slots
)
{
    .shared .u32 s_eidx_f[16];
    .shared .f32 s_ewt_f[16];

    .reg .u64 %x, %w_base, %x_base, %eidx_ptr, %ewts_ptr, %estride, %x_stride;
    .reg .u64 %rb0, %a0, %saddr, %x_addr, %off, %rs64, %t64, %wg_off;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %wg_mrp, %pair, %pair_off, %pair_soff;
    .reg .u32 %rows, %n_super, %n_slots, %row0, %row_s, %k, %s, %eid;
    .reg .u32 %pk0, %pk1, %q, %sb, %suboff, %off32, %mask;
    .reg .u32 %sbase32, %saddr32, %soff32;
    .reg .f16 %scale_h;
    .reg .f32 %ewt, %scal, %sc0, %sc1, %acc0, %acc1, %tacc0, %tacc1, %blk, %fq, %other;
    .reg .f32 %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7;
    .reg .pred %p, %ps, %pv0, %pv1, %p_lt16;

    ld.param.u64 %x, [p_x];
    ld.param.u64 %w_base, [p_w_base];
    ld.param.u64 %x_base, [p_x_base];
    ld.param.u64 %eidx_ptr, [p_exp_idx];
    ld.param.u64 %ewts_ptr, [p_exp_wts];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %estride, [p_exp_stride];
    ld.param.u64 %x_stride, [p_x_stride];
    ld.param.u32 %n_slots, [p_n_slots];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;

    setp.lt.u32 %p, %r_tid, %n_slots;
    setp.lt.u32 %p_lt16, %r_tid, 16;
    and.pred %p, %p, %p_lt16;
    @!%p bra MDRF_BAR;
    cvt.u64.u32 %off, %r_tid;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %eidx_ptr, %off;
    ld.global.u32 %eid, [%t64];
    add.u64 %t64, %ewts_ptr, %off;
    ld.global.f32 %ewt, [%t64];
    shl.b32 %soff32, %r_tid, 2;
    mov.u32 %sbase32, s_eidx_f;
    add.u32 %saddr32, %sbase32, %soff32;
    st.shared.u32 [%saddr32], %eid;
    mov.u32 %sbase32, s_ewt_f;
    add.u32 %saddr32, %sbase32, %soff32;
    st.shared.f32 [%saddr32], %ewt;
MDRF_BAR:
    bar.sync 0;

    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    shl.b32 %row0, %wg, 1;
    setp.ge.u32 %p, %row0, %rows;
    @%p bra MDRF_DONE;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;

    shr.u32 %wg_mrp, %wg, 1;
    and.b32 %pair, %wg, 1;
    mul.lo.u32 %pair_off, %pair, 8;
    shl.b32 %pair_soff, %pair, 5;

    // group stride = n_pairs * 1152, n_pairs = ceil(n_super/2) (pair-packed)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg_mrp;
    mul.lo.u64 %wg_off, %t64, %rs64;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    setp.lt.u32 %p_lt16, %lane, 16;
    add.u32 %off32, %row0, %row_s;
    setp.lt.u32 %ps, %off32, %rows;
    and.pred %ps, %ps, %p_lt16;

    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.u32 %mask, 0xffffffff;
    mov.u32 %k, 0;

MDRF_SLOT_LOOP:
    setp.ge.u32 %p, %k, %n_slots;
    @%p bra MDRF_REDUCE;

    shl.b32 %soff32, %k, 2;
    mov.u32 %sbase32, s_eidx_f;
    add.u32 %saddr32, %sbase32, %soff32;
    ld.shared.u32 %eid, [%saddr32];
    mov.u32 %sbase32, s_ewt_f;
    add.u32 %saddr32, %sbase32, %soff32;
    ld.shared.f32 %ewt, [%saddr32];

    cvt.u64.u32 %t64, %eid;
    mul.lo.u64 %off, %t64, %estride;
    add.u64 %rb0, %w_base, %off;
    add.u64 %rb0, %rb0, %wg_off;

    mad.lo.u32 %q, %lane, 16, %pair_off;
    cvt.u64.u32 %t64, %q;
    add.u64 %a0, %rb0, %t64;

    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %pair_soff;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    cvt.u64.u32 %t64, %k;
    mul.lo.u64 %off, %t64, %x_stride;
    add.u64 %x_addr, %x_base, %off;
    shl.b32 %q, %lane, 3;
    cvt.u64.u32 %t64, %q;
    shl.b64 %t64, %t64, 2;
    add.u64 %x_addr, %x_addr, %t64;

    mov.f32 %tacc0, 0.0;
    mov.f32 %tacc1, 0.0;
    mov.u32 %s, 0;

MDRF_SUPER_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra MDRF_SLOT_ACC;

    // pair-packed fixups for superblock s: packed = a0 - (s&1)*64,
    // scale = saddr + 512 - (s&1)*512
    and.b32 %off32, %s, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    sub.u64 %off, %a0, %t64;
    ld.global.cs.v2.u32 {%pk0, %pk1}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 512;
    sub.u64 %off, %off, %t64;
    mov.f32 %scal, 0.0;
    @%ps ld.global.cs.b16 %scale_h, [%off];
    @%ps cvt.f32.f16 %scal, %scale_h;

    ld.global.nc.L2::128B.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr];
    ld.global.nc.L2::128B.v4.f32 {%x4, %x5, %x6, %x7}, [%x_addr + 16];

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;

    add.f32 %scal, %x0, %x1;
    add.f32 %blk, %x2, %x3;
    add.f32 %fq, %x4, %x5;
    add.f32 %other, %x6, %x7;
    add.f32 %scal, %scal, %blk;
    add.f32 %fq, %fq, %other;
    add.f32 %scal, %scal, %fq;
    mul.f32 %other, %scal, -8.0;

    @!%pv0 bra MDRF_R1;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk0, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %tacc0, %fq, %sc0, %tacc0;
MDRF_R1:
    @!%pv1 bra MDRF_SUPER_NEXT;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk1, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %tacc1, %fq, %sc1, %tacc1;
MDRF_SUPER_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 1024;
    add.u32 %s, %s, 1;
    bra MDRF_SUPER_LOOP;

MDRF_SLOT_ACC:
    fma.rn.f32 %acc0, %ewt, %tacc0, %acc0;
    fma.rn.f32 %acc1, %ewt, %tacc1, %acc1;
    add.u32 %k, %k, 1;
    bra MDRF_SLOT_LOOP;

MDRF_REDUCE:
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;

    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra MDRF_DONE;
    @!%pv0 bra MDRF_WRITE1;
    cvt.u64.u32 %off, %row0;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %x, %off;
    ld.global.f32 %blk, [%t64];
    add.f32 %acc0, %acc0, %blk;
    st.global.f32 [%t64], %acc0;
MDRF_WRITE1:
    @!%pv1 bra MDRF_DONE;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off, %off32;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %x, %off;
    ld.global.f32 %blk, [%t64];
    add.f32 %acc1, %acc1, %blk;
    st.global.f32 [%t64], %acc1;
MDRF_DONE:
    ret;
}

// ============================================================================
// 40c. Fused FP32 Inverted-Loop MoE Down Projection + Weighted Residual Add
//     with inline SwiGLU on the x-load path:
//     x[r] += sum_k wts[k] * (W_down[eid[k]] * swiglu(gate[k], up[k]))[r]
//     x_base points at the per-slot [gate (cols f32) | up (cols f32)] buffer
//     with slot stride p_x_stride (= 2*cols*4). The up element paired with
//     gate element e sits at byte offset cols*4 = n_super*1024 within the
//     slot. silu(g)*u uses the EXACT op sequence of swiglu_moe_f32
//     (neg -> mul 1.44269504 -> ex2.approx -> add 1 -> rcp.approx -> mul ->
//     mul), so results are bit-identical to swiglu_moe + moe_down_reduce_f32.
// ============================================================================
.visible .entry moe_down_reduce_swiglu_f32(
    .param .u64 p_x,
    .param .u64 p_w_base,
    .param .u64 p_x_base,
    .param .u64 p_exp_idx,
    .param .u64 p_exp_wts,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_exp_stride,
    .param .u64 p_x_stride,
    .param .u32 p_n_slots
)
{
    .shared .u32 s_eidx_f[16];
    .shared .f32 s_ewt_f[16];

    .reg .u64 %x, %w_base, %x_base, %eidx_ptr, %ewts_ptr, %estride, %x_stride;
    .reg .u64 %rb0, %a0, %saddr, %x_addr, %x_up, %up_off, %off, %rs64, %t64, %wg_off;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %wg_mrp, %pair, %pair_off, %pair_soff;
    .reg .u32 %rows, %n_super, %n_slots, %row0, %row_s, %k, %s, %eid;
    .reg .u32 %pk0, %pk1, %q, %sb, %suboff, %off32, %mask;
    .reg .u32 %sbase32, %saddr32, %soff32;
    .reg .f16 %scale_h;
    .reg .f32 %ewt, %scal, %sc0, %sc1, %acc0, %acc1, %tacc0, %tacc1, %blk, %fq, %other;
    .reg .f32 %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7;
    .reg .f32 %u0, %u1, %u2, %u3, %u4, %u5, %u6, %u7;
    .reg .f32 %ng, %esig, %rsig;
    .reg .pred %p, %ps, %pv0, %pv1, %p_lt16;

    ld.param.u64 %x, [p_x];
    ld.param.u64 %w_base, [p_w_base];
    ld.param.u64 %x_base, [p_x_base];
    ld.param.u64 %eidx_ptr, [p_exp_idx];
    ld.param.u64 %ewts_ptr, [p_exp_wts];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %estride, [p_exp_stride];
    ld.param.u64 %x_stride, [p_x_stride];
    ld.param.u32 %n_slots, [p_n_slots];

    // up-half byte offset within a slot = cols*4 = n_super*256*4.
    cvt.u64.u32 %t64, %n_super;
    shl.b64 %t64, %t64, 10;
    mov.u64 %up_off, %t64;

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;

    setp.lt.u32 %p, %r_tid, %n_slots;
    setp.lt.u32 %p_lt16, %r_tid, 16;
    and.pred %p, %p, %p_lt16;
    @!%p bra MDRS_BAR;
    cvt.u64.u32 %off, %r_tid;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %eidx_ptr, %off;
    ld.global.u32 %eid, [%t64];
    add.u64 %t64, %ewts_ptr, %off;
    ld.global.f32 %ewt, [%t64];
    shl.b32 %soff32, %r_tid, 2;
    mov.u32 %sbase32, s_eidx_f;
    add.u32 %saddr32, %sbase32, %soff32;
    st.shared.u32 [%saddr32], %eid;
    mov.u32 %sbase32, s_ewt_f;
    add.u32 %saddr32, %sbase32, %soff32;
    st.shared.f32 [%saddr32], %ewt;
MDRS_BAR:
    bar.sync 0;

    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    shl.b32 %row0, %wg, 1;
    setp.ge.u32 %p, %row0, %rows;
    @%p bra MDRS_DONE;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;

    shr.u32 %wg_mrp, %wg, 1;
    and.b32 %pair, %wg, 1;
    mul.lo.u32 %pair_off, %pair, 8;
    shl.b32 %pair_soff, %pair, 5;

    // group stride = n_pairs * 1152, n_pairs = ceil(n_super/2) (pair-packed)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg_mrp;
    mul.lo.u64 %wg_off, %t64, %rs64;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    setp.lt.u32 %p_lt16, %lane, 16;
    add.u32 %off32, %row0, %row_s;
    setp.lt.u32 %ps, %off32, %rows;
    and.pred %ps, %ps, %p_lt16;

    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.u32 %mask, 0xffffffff;
    mov.u32 %k, 0;

MDRS_SLOT_LOOP:
    setp.ge.u32 %p, %k, %n_slots;
    @%p bra MDRS_REDUCE;

    shl.b32 %soff32, %k, 2;
    mov.u32 %sbase32, s_eidx_f;
    add.u32 %saddr32, %sbase32, %soff32;
    ld.shared.u32 %eid, [%saddr32];
    mov.u32 %sbase32, s_ewt_f;
    add.u32 %saddr32, %sbase32, %soff32;
    ld.shared.f32 %ewt, [%saddr32];

    cvt.u64.u32 %t64, %eid;
    mul.lo.u64 %off, %t64, %estride;
    add.u64 %rb0, %w_base, %off;
    add.u64 %rb0, %rb0, %wg_off;

    mad.lo.u32 %q, %lane, 16, %pair_off;
    cvt.u64.u32 %t64, %q;
    add.u64 %a0, %rb0, %t64;

    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %pair_soff;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    cvt.u64.u32 %t64, %k;
    mul.lo.u64 %off, %t64, %x_stride;
    add.u64 %x_addr, %x_base, %off;
    shl.b32 %q, %lane, 3;
    cvt.u64.u32 %t64, %q;
    shl.b64 %t64, %t64, 2;
    add.u64 %x_addr, %x_addr, %t64;
    add.u64 %x_up, %x_addr, %up_off;

    mov.f32 %tacc0, 0.0;
    mov.f32 %tacc1, 0.0;
    mov.u32 %s, 0;

MDRS_SUPER_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra MDRS_SLOT_ACC;

    // pair-packed fixups for superblock s: packed = a0 - (s&1)*64,
    // scale = saddr + 512 - (s&1)*512
    and.b32 %off32, %s, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    sub.u64 %off, %a0, %t64;
    ld.global.cs.v2.u32 {%pk0, %pk1}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 512;
    sub.u64 %off, %off, %t64;
    mov.f32 %scal, 0.0;
    @%ps ld.global.cs.b16 %scale_h, [%off];
    @%ps cvt.f32.f16 %scal, %scale_h;

    // gate half loads (same as moe_down_reduce_f32) ...
    ld.global.nc.L2::128B.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr];
    ld.global.nc.L2::128B.v4.f32 {%x4, %x5, %x6, %x7}, [%x_addr + 16];
    // ... plus the paired up-half loads.
    ld.global.nc.L2::128B.v4.f32 {%u0, %u1, %u2, %u3}, [%x_up];
    ld.global.nc.L2::128B.v4.f32 {%u4, %u5, %u6, %u7}, [%x_up + 16];

    // Inline SwiGLU: xJ = silu(xJ) * uJ — identical op sequence to
    // swiglu_moe_f32 (neg -> *1.44269504 -> ex2.approx -> +1 -> rcp.approx
    // -> *sig -> *u), bit-exact.
    neg.f32 %ng, %x0;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %esig, %ng;
    add.f32 %esig, %esig, 1.0;
    rcp.approx.f32 %rsig, %esig;
    mul.f32 %x0, %x0, %rsig;
    mul.f32 %x0, %x0, %u0;
    neg.f32 %ng, %x1;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %esig, %ng;
    add.f32 %esig, %esig, 1.0;
    rcp.approx.f32 %rsig, %esig;
    mul.f32 %x1, %x1, %rsig;
    mul.f32 %x1, %x1, %u1;
    neg.f32 %ng, %x2;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %esig, %ng;
    add.f32 %esig, %esig, 1.0;
    rcp.approx.f32 %rsig, %esig;
    mul.f32 %x2, %x2, %rsig;
    mul.f32 %x2, %x2, %u2;
    neg.f32 %ng, %x3;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %esig, %ng;
    add.f32 %esig, %esig, 1.0;
    rcp.approx.f32 %rsig, %esig;
    mul.f32 %x3, %x3, %rsig;
    mul.f32 %x3, %x3, %u3;
    neg.f32 %ng, %x4;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %esig, %ng;
    add.f32 %esig, %esig, 1.0;
    rcp.approx.f32 %rsig, %esig;
    mul.f32 %x4, %x4, %rsig;
    mul.f32 %x4, %x4, %u4;
    neg.f32 %ng, %x5;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %esig, %ng;
    add.f32 %esig, %esig, 1.0;
    rcp.approx.f32 %rsig, %esig;
    mul.f32 %x5, %x5, %rsig;
    mul.f32 %x5, %x5, %u5;
    neg.f32 %ng, %x6;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %esig, %ng;
    add.f32 %esig, %esig, 1.0;
    rcp.approx.f32 %rsig, %esig;
    mul.f32 %x6, %x6, %rsig;
    mul.f32 %x6, %x6, %u6;
    neg.f32 %ng, %x7;
    mul.f32 %ng, %ng, 1.44269504;
    ex2.approx.f32 %esig, %ng;
    add.f32 %esig, %esig, 1.0;
    rcp.approx.f32 %rsig, %esig;
    mul.f32 %x7, %x7, %rsig;
    mul.f32 %x7, %x7, %u7;

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;

    add.f32 %scal, %x0, %x1;
    add.f32 %blk, %x2, %x3;
    add.f32 %fq, %x4, %x5;
    add.f32 %other, %x6, %x7;
    add.f32 %scal, %scal, %blk;
    add.f32 %fq, %fq, %other;
    add.f32 %scal, %scal, %fq;
    mul.f32 %other, %scal, -8.0;

    @!%pv0 bra MDRS_R1;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk0, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %tacc0, %fq, %sc0, %tacc0;
MDRS_R1:
    @!%pv1 bra MDRS_SUPER_NEXT;
    mov.f32 %blk, 0.0;
    and.b32 %q, %pk1, 0x0f;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %tacc1, %fq, %sc1, %tacc1;
MDRS_SUPER_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 1024;
    add.u64 %x_up, %x_up, 1024;
    add.u32 %s, %s, 1;
    bra MDRS_SUPER_LOOP;

MDRS_SLOT_ACC:
    fma.rn.f32 %acc0, %ewt, %tacc0, %acc0;
    fma.rn.f32 %acc1, %ewt, %tacc1, %acc1;
    add.u32 %k, %k, 1;
    bra MDRS_SLOT_LOOP;

MDRS_REDUCE:
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;

    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra MDRS_DONE;
    @!%pv0 bra MDRS_WRITE1;
    cvt.u64.u32 %off, %row0;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %x, %off;
    ld.global.f32 %blk, [%t64];
    add.f32 %acc0, %acc0, %blk;
    st.global.f32 [%t64], %acc0;
MDRS_WRITE1:
    @!%pv1 bra MDRS_DONE;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off, %off32;
    shl.b64 %off, %off, 2;
    add.u64 %t64, %x, %off;
    ld.global.f32 %blk, [%t64];
    add.f32 %acc1, %acc1, %blk;
    st.global.f32 [%t64], %acc1;
MDRS_DONE:
    ret;
}

// ============================================================================
// 40b. MoE Down-Projection PARTIAL writer (DP4A Q4_FWB MRP), slot-split:
//     Grid=(ceil(rows/8), n_slots, 1), Block=(128, 1, 1)
//     Each block computes the UNWEIGHTED dot-product partial for ONE slot k
//     (ctaid.y) and ALL rows it owns, writing out[k*rows + row] =
//     sum_j W_down[eid[k]][row][j] * qx[k][j].
//     A follow-up moe_reduce_add_f32 applies expert_weights and accumulates
//     into x. 9x more blocks than the fused variant -> far better latency
//     hiding on the memory-bound weight stream. No shared mem / bar.sync.
// ============================================================================
.visible .entry moe_down_part_dp4a_f32(
    .param .u64 p_out,
    .param .u64 p_w_base,
    .param .u64 p_qx_base,
    .param .u64 p_exp_idx,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_exp_stride,
    .param .u64 p_qx_stride,
    .param .u32 p_n_slots
)
{
    .reg .u64 %out, %w_base, %qx_base, %eidx_ptr, %estride, %qx_stride;
    .reg .u64 %rb0, %a0, %saddr, %x_addr, %oaddr, %off, %rs64, %t64, %wg_off;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %wg_mrp, %pair, %pair_off, %pair_soff;
    .reg .u32 %k, %rows, %n_super, %n_slots, %row0, %row_s, %s, %eid;
    .reg .u32 %q, %sb, %suboff, %off32, %mask;
    .reg .u32 %pk0, %pk1, %we, %wo;
    .reg .u32 %qxe_u, %qxo_u, %dx_u, %neg8_u;
    .reg .s32 %qxe, %qxo, %neg8s, %idot;
    .reg .f16 %scale_h;
    .reg .f32 %scal, %sc0, %sc1, %acc0, %acc1, %tacc0, %tacc1, %blk, %other, %dx;
    .reg .pred %p, %ps, %pv0, %pv1, %p_lt16;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %w_base, [p_w_base];
    ld.param.u64 %qx_base, [p_qx_base];
    ld.param.u64 %eidx_ptr, [p_exp_idx];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %estride, [p_exp_stride];
    ld.param.u64 %qx_stride, [p_qx_stride];
    ld.param.u32 %n_slots, [p_n_slots];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %k, %ctaid.y;
    setp.ge.u32 %p, %k, %n_slots;
    @%p ret;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, 4, %warp;
    shl.b32 %row0, %wg, 1;
    setp.ge.u32 %p, %row0, %rows;
    @%p ret;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;

    shr.u32 %wg_mrp, %wg, 1;
    and.b32 %pair, %wg, 1;
    mul.lo.u32 %pair_off, %pair, 8;
    shl.b32 %pair_soff, %pair, 5;

    // group stride = n_pairs * 1152, n_pairs = ceil(n_super/2) (pair-packed)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg_mrp;
    mul.lo.u64 %wg_off, %t64, %rs64;

    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;       // 0 for lanes 0..7, 1 for lanes 8..15
    setp.lt.u32 %p_lt16, %lane, 16;
    add.u32 %off32, %row0, %row_s;
    setp.lt.u32 %ps, %off32, %rows;
    and.pred %ps, %ps, %p_lt16;

    // Uniform expert-id load for this slot (all threads same address).
    shl.b32 %off32, %k, 2;
    cvt.u64.u32 %t64, %off32;
    add.u64 %saddr, %eidx_ptr, %t64;
    ld.global.u32 %eid, [%saddr];

    cvt.u64.u32 %t64, %eid;
    mul.lo.u64 %off, %t64, %estride;
    add.u64 %rb0, %w_base, %off;
    add.u64 %rb0, %rb0, %wg_off;

    mad.lo.u32 %q, %lane, 16, %pair_off;
    cvt.u64.u32 %t64, %q;
    add.u64 %a0, %rb0, %t64;

    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %pair_soff;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    cvt.u64.u32 %t64, %k;
    mul.lo.u64 %off, %t64, %qx_stride;
    add.u64 %x_addr, %qx_base, %off;
    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %x_addr, %x_addr, %t64;

    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %tacc0, 0.0;
    mov.f32 %tacc1, 0.0;
    mov.u32 %mask, 0xffffffff;
    mov.u32 %s, 0;

MDP_SUPER_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra MDP_REDUCE;

    // pair-packed fixups for superblock s: packed = a0 - (s&1)*64,
    // scale = saddr + 512 - (s&1)*512
    and.b32 %off32, %s, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    sub.u64 %off, %a0, %t64;
    ld.global.cs.v2.u32 {%pk0, %pk1}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 512;
    sub.u64 %off, %off, %t64;
    mov.f32 %scal, 0.0;
    @%ps ld.global.cs.b16 %scale_h, [%off];
    @%ps cvt.f32.f16 %scal, %scale_h;

    ld.global.nc.L2::128B.v4.u32 {%qxe_u, %qxo_u, %dx_u, %neg8_u}, [%x_addr];
    mov.b32 %qxe, %qxe_u;
    mov.b32 %qxo, %qxo_u;
    mov.b32 %dx, %dx_u;
    mov.b32 %neg8s, %neg8_u;

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    mul.f32 %sc0, %sc0, %dx;
    mul.f32 %sc1, %sc1, %dx;

    @!%pv0 bra MDP_R1;
    and.b32 %we, %pk0, 0x0F0F0F0F;
    shr.u32 %wo, %pk0, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %tacc0, %blk, %sc0, %tacc0;
MDP_R1:
    @!%pv1 bra MDP_SUPER_NEXT;
    and.b32 %we, %pk1, 0x0F0F0F0F;
    shr.u32 %wo, %pk1, 4;
    and.b32 %wo, %wo, 0x0F0F0F0F;
    mov.s32 %idot, %neg8s;
    dp4a.u32.s32 %idot, %we, %qxe, %idot;
    dp4a.u32.s32 %idot, %wo, %qxo, %idot;
    cvt.rn.f32.s32 %blk, %idot;
    fma.rn.f32 %tacc1, %blk, %sc1, %tacc1;
MDP_SUPER_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 512;
    add.u32 %s, %s, 1;
    bra MDP_SUPER_LOOP;

MDP_REDUCE:
    mov.f32 %acc0, %tacc0;
    mov.f32 %acc1, %tacc1;
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;

    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p ret;

    // out_elem = k*rows + row0  (then +1 for the second row)
    mad.lo.u32 %off32, %k, %rows, %row0;
    cvt.u64.u32 %t64, %off32;
    shl.b64 %t64, %t64, 2;
    add.u64 %oaddr, %out, %t64;

    @!%pv0 bra MDP_W1;
    st.global.f32 [%oaddr], %acc0;
MDP_W1:
    @!%pv1 ret;
    add.u32 %off32, %off32, 1;
    cvt.u64.u32 %t64, %off32;
    shl.b64 %t64, %t64, 2;
    add.u64 %oaddr, %out, %t64;
    st.global.f32 [%oaddr], %acc1;
    ret;
}

// ============================================================================
// 42. Fused QK-RMSNorm + RoPE + Q8_0 KV-cache-write (single-token decode)
//     One block per head: grid = nq + nkv, block = head_dim/2 threads.
//     Blocks [0, nq)      : Q head -> per-head RMSNorm + RoPE (in place).
//     Blocks [nq, nq+nkv) : K head -> RMSNorm + RoPE, then quantizes roped K
//                           and raw V to Q8_0 blocks of 32 (2B f16 scale +
//                           32B i8 = 34B/block) in kc/vc at position `pos`.
//     Requires: even head_dim, head_dim % 64 == 0, head_dim/2 threads, hd/64 <= 8.
// ============================================================================
.visible .entry qk_rope_kv_q8(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qw,
    .param .u64 p_kw,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_iop,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_max_seq,
    .param .f32 p_theta,
    .param .f32 p_eps
)
{
    .shared .f32 smem[8];
    .shared .f32 sinv;
    .reg .u64 %q, %k, %v, %qw, %kw, %kc, %vc, %iop, %base, %w;
    .reg .u64 %a0, %a1, %aw0, %aw1, %av0, %av1, %off, %boff0, %boff1;
    .reg .u64 %dst0, %dst1;
    .reg .u32 %r_bid, %r_tid, %nq, %nkv, %hd, %half, %pos, %hidx, %lane, %warp, %nwarps, %mask;
    .reg .u32 %g0, %g1, %tmp, %mseq, %nblk, %hblk, %u0, %u1;
    .reg .u32 %sbase32, %saddr32, %off32;
    .reg .s32 %qk0, %qk1, %qv0, %qv1;
    .reg .f32 %theta, %eps, %sum, %other, %inv, %wt0, %wt1, %v0, %v1, %val;
    .reg .f32 %ftid, %fhd, %fpos, %exp, %lgt, %freq, %angle, %c, %s, %y0, %y1;
    .reg .f32 %vv0, %vv1, %am, %d_sc, %inv_d, %c127, %ceps;
    .reg .b16 %hk0, %hk1, %hv0, %hv1;
    .reg .pred %pis_q, %p, %p_lane0;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %v, [p_v];
    ld.param.u64 %qw, [p_qw];
    ld.param.u64 %kw, [p_kw];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %iop, [p_iop];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %mseq, [p_max_seq];
    ld.param.f32 %theta, [p_theta];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %mask, 0xffffffff;
    ld.global.nc.u32 %pos, [%iop];
    // Context exhausted: skip norm/rope/KV-write entirely (avoids OOB cache write).
    setp.ge.u32 %p, %pos, %mseq;
    @%p bra FQK8_DONE;
    shr.u32 %half, %hd, 1;

    // head selection: r_bid < nq -> Q, else K head (r_bid - nq)
    setp.lt.u32 %pis_q, %r_bid, %nq;
    @%pis_q bra FQK8_Q;
    sub.u32 %hidx, %r_bid, %nq;
    mov.u64 %base, %k;
    mov.u64 %w, %kw;
    bra FQK8_SEL;
FQK8_Q:
    mov.u32 %hidx, %r_bid;
    mov.u64 %base, %q;
    mov.u64 %w, %qw;
FQK8_SEL:

    // global element indices: g0 = hidx*hd + tid, g1 = g0 + half
    mul.lo.u32 %tmp, %hidx, %hd;
    add.u32 %g0, %tmp, %r_tid;
    add.u32 %g1, %g0, %half;
    cvt.u64.u32 %off, %g0;
    shl.b64 %off, %off, 2;
    add.u64 %a0, %base, %off;
    cvt.u64.u32 %off, %g1;
    shl.b64 %off, %off, 2;
    add.u64 %a1, %base, %off;

    ld.global.f32 %v0, [%a0];
    ld.global.f32 %v1, [%a1];
    mov.f32 %sum, 0.0;
    fma.rn.f32 %sum, %v0, %v0, %sum;
    fma.rn.f32 %sum, %v1, %v1, %sum;

    // ---- warp reduce ----
    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    shr.u32 %nwarps, %half, 5;
    setp.eq.u32 %p_lane0, %lane, 0;
    @%p_lane0 bra FQK8_SW;
    bra FQK8_WC;
FQK8_SW:
    mov.u32 %sbase32, smem;
    shl.b32 %off32, %warp, 2;
    add.u32 %saddr32, %sbase32, %off32;
    st.shared.f32 [%saddr32], %sum;
FQK8_WC:
    bar.sync 0;
    setp.lt.u32 %p, %r_tid, 32;
    @!%p bra FQK8_WINV;
    mov.f32 %sum, 0.0;
    setp.lt.u32 %p, %r_tid, %nwarps;
    @!%p bra FQK8_W0;
    mov.u32 %sbase32, smem;
    shl.b32 %off32, %r_tid, 2;
    add.u32 %saddr32, %sbase32, %off32;
    ld.shared.f32 %sum, [%saddr32];
FQK8_W0:
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra FQK8_WINV;
    cvt.rn.f32.u32 %val, %hd;
    div.rn.f32 %val, %sum, %val;
    add.f32 %val, %val, %eps;
    rsqrt.approx.f32 %inv, %val;
    mov.u32 %saddr32, sinv;
    st.shared.f32 [%saddr32], %inv;
FQK8_WINV:
    bar.sync 0;
    mov.u32 %saddr32, sinv;
    ld.shared.f32 %inv, [%saddr32];

    // ---- apply norm: y = x * inv_rms * w (in-place) ----
    cvt.u64.u32 %off, %r_tid;
    shl.b64 %off, %off, 2;
    add.u64 %aw0, %w, %off;
    add.u32 %tmp, %r_tid, %half;
    cvt.u64.u32 %off, %tmp;
    shl.b64 %off, %off, 2;
    add.u64 %aw1, %w, %off;
    ld.global.f32 %wt0, [%aw0];
    ld.global.f32 %wt1, [%aw1];
    mul.f32 %y0, %v0, %inv;
    mul.f32 %y0, %y0, %wt0;
    mul.f32 %y1, %v1, %inv;
    mul.f32 %y1, %y1, %wt1;

    // ---- RoPE on pair (tid, tid+half) ----
    cvt.rn.f32.u32 %ftid, %r_tid;
    cvt.rn.f32.u32 %fhd, %hd;
    rcp.approx.f32 %fhd, %fhd;
    mul.f32 %fhd, %fhd, -2.0;
    mul.f32 %exp, %ftid, %fhd;
    lg2.approx.f32 %lgt, %theta;
    mul.f32 %exp, %exp, %lgt;
    ex2.approx.f32 %freq, %exp;
    cvt.rn.f32.u32 %fpos, %pos;
    mul.f32 %angle, %fpos, %freq;
    cos.approx.f32 %c, %angle;
    sin.approx.f32 %s, %angle;

    mov.f32 %vv0, %y0;
    mov.f32 %vv1, %y1;
    mul.f32 %y0, %vv0, %c;
    neg.f32 %val, %vv1;
    fma.rn.f32 %y0, %val, %s, %y0;
    mul.f32 %y1, %vv0, %s;
    fma.rn.f32 %y1, %vv1, %c, %y1;
    st.global.cs.f32 [%a0], %y0;
    st.global.cs.f32 [%a1], %y1;

    // Q heads done; K heads quantize roped-K + raw-V to Q8_0 cache
    @%pis_q bra FQK8_DONE;

    // v raw loads via original buffer indices g0/g1
    cvt.u64.u32 %off, %g0;
    shl.b64 %off, %off, 2;
    add.u64 %av0, %v, %off;
    cvt.u64.u32 %off, %g1;
    shl.b64 %off, %off, 2;
    add.u64 %av1, %v, %off;
    ld.global.f32 %vv0, [%av0];
    ld.global.f32 %vv1, [%av1];

    // Q8_0 block byte offsets: ((hidx*max_seq + pos)*(hd>>5) + blk) * 34
    mul.lo.u32 %tmp, %hidx, %mseq;
    add.u32 %tmp, %tmp, %pos;
    shr.u32 %nblk, %hd, 5;
    mul.lo.u32 %tmp, %tmp, %nblk;
    add.u32 %u0, %tmp, %warp;
    shr.u32 %hblk, %half, 5;
    add.u32 %u1, %u0, %hblk;
    mul.wide.u32 %boff0, %u0, 34;
    mul.wide.u32 %boff1, %u1, 34;

    mov.f32 %ceps, 1.0e-12;
    mov.f32 %c127, 127.0;

    // ---- quantize y0 (roped K block warp) ----
    abs.f32 %am, %y0;
    shfl.sync.bfly.b32 %other, %am, 16, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 8, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 4, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 2, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 1, 31, %mask;
    max.f32 %am, %am, %other;
    max.f32 %am, %am, %ceps;
    div.rn.f32 %d_sc, %am, %c127;
    div.rn.f32 %inv_d, %c127, %am;
    cvt.rn.f16.f32 %hk0, %d_sc;
    mul.f32 %val, %y0, %inv_d;
    cvt.rni.s32.f32 %qk0, %val;
    min.s32 %qk0, %qk0, 127;
    max.s32 %qk0, %qk0, -127;

    // ---- quantize y1 (roped K block warp + half/32) ----
    abs.f32 %am, %y1;
    shfl.sync.bfly.b32 %other, %am, 16, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 8, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 4, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 2, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 1, 31, %mask;
    max.f32 %am, %am, %other;
    max.f32 %am, %am, %ceps;
    div.rn.f32 %d_sc, %am, %c127;
    div.rn.f32 %inv_d, %c127, %am;
    cvt.rn.f16.f32 %hk1, %d_sc;
    mul.f32 %val, %y1, %inv_d;
    cvt.rni.s32.f32 %qk1, %val;
    min.s32 %qk1, %qk1, 127;
    max.s32 %qk1, %qk1, -127;

    // ---- quantize vv0 (raw V block warp) ----
    abs.f32 %am, %vv0;
    shfl.sync.bfly.b32 %other, %am, 16, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 8, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 4, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 2, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 1, 31, %mask;
    max.f32 %am, %am, %other;
    max.f32 %am, %am, %ceps;
    div.rn.f32 %d_sc, %am, %c127;
    div.rn.f32 %inv_d, %c127, %am;
    cvt.rn.f16.f32 %hv0, %d_sc;
    mul.f32 %val, %vv0, %inv_d;
    cvt.rni.s32.f32 %qv0, %val;
    min.s32 %qv0, %qv0, 127;
    max.s32 %qv0, %qv0, -127;

    // ---- quantize vv1 (raw V block warp + half/32) ----
    abs.f32 %am, %vv1;
    shfl.sync.bfly.b32 %other, %am, 16, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 8, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 4, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 2, 31, %mask;
    max.f32 %am, %am, %other;
    shfl.sync.bfly.b32 %other, %am, 1, 31, %mask;
    max.f32 %am, %am, %other;
    max.f32 %am, %am, %ceps;
    div.rn.f32 %d_sc, %am, %c127;
    div.rn.f32 %inv_d, %c127, %am;
    cvt.rn.f16.f32 %hv1, %d_sc;
    mul.f32 %val, %vv1, %inv_d;
    cvt.rni.s32.f32 %qv1, %val;
    min.s32 %qv1, %qv1, 127;
    max.s32 %qv1, %qv1, -127;

    // ---- store f16 scales (lane 0) and i8 quants (all lanes) ----
    add.u64 %dst0, %kc, %boff0;
    add.u64 %dst1, %kc, %boff1;
    @%p_lane0 st.global.u16 [%dst0], %hk0;
    @%p_lane0 st.global.u16 [%dst1], %hk1;

    add.u64 %a0, %vc, %boff0;
    add.u64 %a1, %vc, %boff1;
    @%p_lane0 st.global.u16 [%a0], %hv0;
    @%p_lane0 st.global.u16 [%a1], %hv1;

    cvt.u64.u32 %off, %lane;
    add.u64 %off, %off, 2;
    add.u64 %dst0, %dst0, %off;
    add.u64 %dst1, %dst1, %off;
    st.global.s8 [%dst0], %qk0;
    st.global.s8 [%dst1], %qk1;

    add.u64 %a0, %a0, %off;
    add.u64 %a1, %a1, %off;
    st.global.s8 [%a0], %qv0;
    st.global.s8 [%a1], %qv1;

FQK8_DONE:
    ret;
}

// ============================================================================
// 43. GQA Group Attention with Q8_0 KV cache (single-token decode, seq-parallel)
//     Identical algorithm & interface to gqa_attn_gqa_f16, except kc/vc hold
//     Q8_0 blocks of 32 (2B f16 scale + 32B i8 = 34B per block).
//     Requires: nq % nkv == 0, 1 <= nq/nkv <= 4, head_dim % 64 == 0,
//     64 <= head_dim <= 128 (head_dim power of two).
//     Grid: (nkv, n_splits), Block: (256, 1, 1)
// ============================================================================
.visible .entry gqa_attn_gqa_q8(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_part,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_head_dim,
    .param .u32 p_max_seq,
    .param .u64 p_iop,
    .param .u32 p_n_splits,
    .param .f32 p_inv_sqrt_d
)
{
    .shared .f32 s_k[4128];    // [32][129] padded rows
    .shared .f32 s_v[4128];    // [32][129] padded rows
    .shared .f32 s_q[516];     // [4][129] padded rows
    .shared .f32 s_acc[516];   // [4][129] padded rows
    .shared .f32 s_scores[128];// [4][32]
    .shared .f32 s_dot[256];    // [8][32] partial dots (dim-half split)
    .shared .f32 s_meta[12];   // [4][3]: running m, l, alpha

    .reg .u64 %q, %kc, %vc, %part, %gaddr, %kaddr, %vaddr, %paddr, %qaddr, %off64, %iop;
    .reg .u32 %r_tid, %warp, %lane, %kvh, %split, %nq, %nkv, %hd, %ng, %max_seq;
    .reg .u32 %seq_len, %nsplit, %chunk, %t0, %t1, %t, %j, %d, %d0, %d1, %dpb, %dh;
    .reg .u32 %e, %r, %idx, %tmp, %tmp2, %tmp3, %t2, %g, %is_v, %qsz, %kvb_blk, %nblk, %hdm;
    .reg .u32 %col, %blk, %off_blk, %qo, %ko, %mask;
    .reg .u32 %sbase32, %sbase2_32, %sb32;
    .reg .u32 %i, %itmax, %jgroup, %remw, %hdlg, %hshift, %jstep, %sstep, %srun;
    .reg .u32 %qpa, %kpa, %spv, %vvb;
    .reg .u64 %gb;
    .reg .s32 %q8;
    .reg .f32 %inv_sd, %dot, %other, %val, %vv, %pv, %acc0, %acc1, %sc, %fq;
    .reg .f32 %m_old, %m_new, %alpha, %s_old, %s_new, %m_tile;
    .reg .b16 %hlf;
    .reg .pred %p, %p2;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %part, [p_part];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u32 %max_seq, [p_max_seq];
    ld.param.u64 %iop, [p_iop];
    ld.global.u32 %seq_len, [%iop + 4];
    min.u32 %seq_len, %seq_len, %max_seq;
    ld.param.u32 %nsplit, [p_n_splits];
    ld.param.f32 %inv_sd, [p_inv_sqrt_d];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %kvh, %ctaid.x;
    mov.u32 %split, %ctaid.y;
    mov.u32 %mask, 0xffffffff;

    div.u32 %ng, %nq, %nkv;          // query heads per kv head (1..4)
    sub.u32 %hdm, %hd, 1;             // hd-1 (hd is power of two)
    shr.u32 %nblk, %hd, 5;            // Q8_0 blocks per head (hd / 32)
    shr.u32 %hdlg, %hd, 6;            // log2(nblk): hd64->1, hd128->2
    add.u32 %hshift, %hdlg, 5;        // log2(hd)
    mul.lo.u32 %kvb_blk, %kvh, %max_seq;
    mul.lo.u32 %kvb_blk, %kvb_blk, %nblk; // Q8_0 block offset of this kvh

    // ---- load this group's query heads into s_q ----
    mul.lo.u32 %qsz, %ng, %hd;
    mov.u32 %idx, %r_tid;
GAQ8_Q_LOOP:
    setp.ge.u32 %p, %idx, %qsz;
    @%p bra GAQ8_Q_DONE;
    mul.lo.u32 %tmp, %kvh, %ng;
    mul.lo.u32 %tmp, %tmp, %hd;
    add.u32 %tmp, %tmp, %idx;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %gaddr, %q, %gaddr;
    ld.global.f32 %val, [%gaddr];
    shr.u32 %g, %idx, %hshift;
    and.b32 %d, %idx, %hdm;
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase32, s_q;
    add.u32 %sbase32, %sbase32, %sb32;
    st.shared.f32 [%sbase32], %val;
    add.u32 %idx, %idx, 256;
    bra GAQ8_Q_LOOP;
GAQ8_Q_DONE:

    // ---- zero accumulators and per-head softmax state ----
    mov.u32 %idx, %r_tid;
GAQ8_ACC_INIT:
    setp.ge.u32 %p, %idx, %qsz;
    @%p bra GAQ8_ACC_DONE;
    shr.u32 %g, %idx, %hshift;
    and.b32 %d, %idx, %hdm;
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase32, s_acc;
    add.u32 %sbase32, %sbase32, %sb32;
    mov.f32 %val, 0.0;
    st.shared.f32 [%sbase32], %val;
    add.u32 %idx, %idx, 256;
    bra GAQ8_ACC_INIT;
GAQ8_ACC_DONE:

    mul.lo.u32 %tmp, %ng, 3;
    mov.u32 %idx, %r_tid;
GAQ8_META_INIT:
    setp.ge.u32 %p, %idx, %tmp;
    @%p bra GAQ8_META_DONE;
    div.u32 %g, %idx, 3;
    rem.u32 %d, %idx, 3;            // field: 0=m, 1=l, 2=alpha
    mul.lo.u32 %t2, %g, 3;
    add.u32 %t2, %t2, %d;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase32, s_meta;
    add.u32 %sbase32, %sbase32, %sb32;
    setp.ne.u32 %p2, %d, 0;
    @%p2 bra GAQ8_MI_L;
    mov.f32 %val, -1.0e30;
    bra GAQ8_MI_ST;
GAQ8_MI_L:
    setp.ne.u32 %p2, %d, 1;
    @%p2 bra GAQ8_MI_A;
    mov.f32 %val, 0.0;
    bra GAQ8_MI_ST;
GAQ8_MI_A:
    mov.f32 %val, 0.0;
GAQ8_MI_ST:
    st.shared.f32 [%sbase32], %val;
    add.u32 %idx, %idx, 256;
    bra GAQ8_META_INIT;
GAQ8_META_DONE:
    bar.sync 0;

    // ---- this split's position range [t0, t1) ----
    add.u32 %tmp, %seq_len, %nsplit;
    sub.u32 %tmp, %tmp, 1;
    div.u32 %chunk, %tmp, %nsplit;
    mul.lo.u32 %t0, %split, %chunk;
    add.u32 %tmp, %t0, %chunk;
    min.u32 %t1, %tmp, %seq_len;

    // ---- warp-invariant tile map (computed once per block) ----
    // blk = warp & (nblk-1); rem = warp >> log2(nblk); is_v = rem&1; jgroup = rem>>1
    // j = jgroup + jstep*i, jstep = 128/hd, iters = hd/4 per warp.
    // (%hdlg/%hshift already computed above)
    sub.u32 %tmp, %nblk, 1;
    and.b32 %blk, %warp, %tmp;      // Q8_0 block within head
    shr.u32 %remw, %warp, %hdlg;
    and.b32 %is_v, %remw, 1;
    shr.u32 %jgroup, %remw, 1;
    mov.u64 %gb, %kc;
    setp.ne.u32 %p, %is_v, 0;
    @%p mov.u64 %gb, %vc;
    // NOTE: the s_{k|v} smem staging base is NOT computed here — %sbase32 is
    // clobbered by the score/V phases inside the tile loop, so it is rebuilt
    // at the top of every GAQ8_TILE_LOOP iteration instead.
    // jstep = 128/hd (hd is 64 or 128); itmax = hd/4 iters; smem step = jstep*516B
    mov.u32 %jstep, 1;
    setp.eq.u32 %p2, %hd, 64;
    @%p2 mov.u32 %jstep, 2;
    mul.lo.u32 %sstep, %jstep, 516;
    shr.u32 %itmax, %hd, 2;
    // q8 payload byte offset inside a 34B Q8_0 block = lane + 2
    cvt.u64.u32 %off64, %lane;
    add.u64 %off64, %off64, 2;

GAQ8_TILE_LOOP:
    setp.ge.u32 %p, %t0, %t1;
    @%p bra GAQ8_PART_WRITE;

    // ---- stage Q8_0 K/V tile via warp-invariant map, all addrs recomputed ----
    // smem base: s_{k|v} + (jgroup*129 + blk*32 + lane)*4 bytes.
    // MUST be recomputed every tile: %sbase32 is clobbered by the score
    // (s_scores) and V (s_meta) phases later in the loop body.
    mul.lo.u32 %t2, %jgroup, 129;
    mad.lo.u32 %t2, %blk, 32, %t2;
    add.u32 %t2, %t2, %lane;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase32, s_k;
    setp.ne.u32 %p2, %is_v, 0;
    @%p2 mov.u32 %sbase32, s_v;
    add.u32 %sbase32, %sbase32, %sb32;
    // Running pointers (warp-invariant increments): position t advances by
    // jstep, the Q8_0 block index by jstep*nblk (byte stride jstep*nblk*34),
    // and the smem row by sstep bytes per iteration.
    add.u32 %t, %t0, %jgroup;
    mad.lo.u32 %tmp, %t, %nblk, %blk;
    add.u32 %tmp, %tmp, %kvb_blk;
    mul.wide.u32 %kaddr, %tmp, 34;
    add.u64 %kaddr, %gb, %kaddr;
    mul.lo.u32 %tmp, %jstep, %nblk;
    mul.wide.u32 %gaddr, %tmp, 34;    // %gaddr = per-iter global byte stride
    mov.u32 %srun, %sbase32;
    mov.u32 %i, 0;
GAQ8_STAGE_LOOP:
    setp.ge.u32 %p, %i, %itmax;
    @%p bra GAQ8_STAGE_DONE;
    setp.lt.u32 %p2, %t, %t1;
    mov.f32 %val, 0.0;
    add.u64 %qaddr, %kaddr, %off64;
    @%p2 ld.global.u16 %hlf, [%kaddr];
    @%p2 ld.global.s8 %q8, [%qaddr];
    @%p2 cvt.f32.f16 %sc, %hlf;
    @%p2 cvt.rn.f32.s32 %fq, %q8;
    @%p2 mul.f32 %val, %fq, %sc;
    st.shared.f32 [%srun], %val;
    add.u32 %i, %i, 1;
    add.u32 %t, %t, %jstep;
    add.u64 %kaddr, %kaddr, %gaddr;
    add.u32 %srun, %srun, %sstep;
    bra GAQ8_STAGE_LOOP;
GAQ8_STAGE_DONE:
    bar.sync 0;

    // ---- scores: warp w<ng -> head g=w, lane -> position j=lane (32 dots) ----
    setp.lt.u32 %p, %warp, %ng;
    @!%p bra GAQ8_SCORE_WAIT;
    mov.u32 %g, %warp;
    mov.u32 %j, %lane;
    add.u32 %t, %t0, %j;
    mov.f32 %dot, -1.0e30;
    setp.lt.u32 %p2, %t, %t1;
    @!%p2 bra GAQ8_SCORE_REDUCE;
    mov.f32 %dot, 0.0;
    mul.lo.u32 %qo, %g, 129;
    mul.lo.u32 %ko, %j, 129;
    shl.b32 %sb32, %qo, 2;
    mov.u32 %qpa, s_q;
    add.u32 %qpa, %qpa, %sb32;
    shl.b32 %sb32, %ko, 2;
    mov.u32 %kpa, s_k;
    add.u32 %kpa, %kpa, %sb32;
    mov.u32 %d, 0;
GAQ8_SCORE_DOT:
    setp.ge.u32 %p, %d, %hd;
    @%p bra GAQ8_SCORE_REDUCE;
    // 16 dims per iter via immediate offsets (requires hd % 16 == 0; the
    // grouped-attn path only admits head_dim in {64, 128}).
    ld.shared.f32 %val, [%qpa];
    ld.shared.f32 %vv, [%kpa];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 4];
    ld.shared.f32 %vv, [%kpa + 4];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 8];
    ld.shared.f32 %vv, [%kpa + 8];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 12];
    ld.shared.f32 %vv, [%kpa + 12];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 16];
    ld.shared.f32 %vv, [%kpa + 16];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 20];
    ld.shared.f32 %vv, [%kpa + 20];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 24];
    ld.shared.f32 %vv, [%kpa + 24];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 28];
    ld.shared.f32 %vv, [%kpa + 28];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 32];
    ld.shared.f32 %vv, [%kpa + 32];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 36];
    ld.shared.f32 %vv, [%kpa + 36];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 40];
    ld.shared.f32 %vv, [%kpa + 40];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 44];
    ld.shared.f32 %vv, [%kpa + 44];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 48];
    ld.shared.f32 %vv, [%kpa + 48];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 52];
    ld.shared.f32 %vv, [%kpa + 52];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 56];
    ld.shared.f32 %vv, [%kpa + 56];
    fma.rn.f32 %dot, %val, %vv, %dot;
    ld.shared.f32 %val, [%qpa + 60];
    ld.shared.f32 %vv, [%kpa + 60];
    fma.rn.f32 %dot, %val, %vv, %dot;
    add.u32 %qpa, %qpa, 64;
    add.u32 %kpa, %kpa, 64;
    add.u32 %d, %d, 16;
    bra GAQ8_SCORE_DOT;
GAQ8_SCORE_REDUCE:
    mul.f32 %dot, %dot, %inv_sd;
    mov.f32 %m_tile, %dot;
    shfl.sync.bfly.b32 %other, %m_tile, 16, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 8, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 4, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 2, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 1, 31, %mask;
    max.f32 %m_tile, %m_tile, %other;

    mul.lo.u32 %t2, %g, 3;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase2_32, s_meta;
    add.u32 %sbase2_32, %sbase2_32, %sb32;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra GAQ8_BCAST_MNEW;
    ld.shared.f32 %m_old, [%sbase2_32];
    max.f32 %m_new, %m_old, %m_tile;
    sub.f32 %val, %m_old, %m_new;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %alpha, %val;
    st.shared.f32 [%sbase2_32], %m_new;
    st.shared.f32 [%sbase2_32 + 8], %alpha;
GAQ8_BCAST_MNEW:
    shfl.sync.idx.b32 %m_new, %m_new, 0, 31, %mask;

    sub.f32 %val, %dot, %m_new;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %pv, %val;
    mul.lo.u32 %tmp2, %g, 32;
    add.u32 %tmp2, %tmp2, %lane;
    shl.b32 %sb32, %tmp2, 2;
    mov.u32 %sbase32, s_scores;
    add.u32 %sbase32, %sbase32, %sb32;
    st.shared.f32 [%sbase32], %pv;

    shfl.sync.bfly.b32 %other, %pv, 16, 31, %mask;
    add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 8, 31, %mask;
    add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 4, 31, %mask;
    add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 2, 31, %mask;
    add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 1, 31, %mask;
    add.f32 %pv, %pv, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra GAQ8_SCORE_WAIT;
    ld.shared.f32 %s_old, [%sbase2_32 + 4];
    mul.f32 %s_new, %s_old, %alpha;
    add.f32 %s_new, %s_new, %pv;
    st.shared.f32 [%sbase2_32 + 4], %s_new;
GAQ8_SCORE_WAIT:
    bar.sync 0;

    // ---- V accumulation: warp -> g=warp>>1, dh=warp&1; 2 warps per head ----
    shr.u32 %g, %warp, 1;
    and.b32 %dh, %warp, 1;
    setp.ge.u32 %p, %g, %ng;
    @%p bra GAQ8_V_BAR;
    shr.u32 %dpb, %hd, 6;            // dims per lane = hd/64 (1 or 2)
    shr.u32 %tmp, %hd, 1;
    mul.lo.u32 %tmp, %tmp, %dh;      // dh * hd/2
    add.u32 %d0, %tmp, %lane;
    // alpha = s_meta[g*3+2]
    mul.lo.u32 %t2, %g, 3;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase32, s_meta;
    add.u32 %sbase32, %sbase32, %sb32;
    ld.shared.f32 %alpha, [%sbase32 + 8];
    // acc0 = s_acc[g*129 + d0] * alpha
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d0;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase2_32, s_acc;
    add.u32 %sbase2_32, %sbase2_32, %sb32;
    ld.shared.f32 %acc0, [%sbase2_32];
    mul.f32 %acc0, %acc0, %alpha;
    mov.f32 %acc1, 0.0;
    mov.u32 %d1, %d0;
    setp.ne.u32 %p2, %dpb, 2;
    @%p2 bra GAQ8_V_J;
    add.u32 %d1, %d0, 32;
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d1;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase2_32, s_acc;
    add.u32 %sbase2_32, %sbase2_32, %sb32;
    ld.shared.f32 %acc1, [%sbase2_32];
    mul.f32 %acc1, %acc1, %alpha;
GAQ8_V_J:
    // running pointers: score row g (4B/j), V row j (516B/j), d1 = d0+32 -> +128B
    mul.lo.u32 %t2, %g, 128;
    mov.u32 %spv, s_scores;
    add.u32 %spv, %spv, %t2;
    shl.b32 %sb32, %d0, 2;
    mov.u32 %vvb, s_v;
    add.u32 %vvb, %vvb, %sb32;
    setp.eq.u32 %p2, %dpb, 2;       // p2 = (hd == 128): acc1 active (loop-invariant)
    mov.u32 %j, 0;
GAQ8_V_LOOP:
    setp.ge.u32 %p, %j, 32;
    @%p bra GAQ8_V_STORE;
    // 4 positions per iter via immediate offsets; fma order per accumulator
    // is unchanged (j ascending) so results are bit-identical.
    ld.shared.f32 %pv, [%spv];
    ld.shared.f32 %vv, [%vvb];
    fma.rn.f32 %acc0, %pv, %vv, %acc0;
    @%p2 ld.shared.f32 %vv, [%vvb + 128];
    @%p2 fma.rn.f32 %acc1, %pv, %vv, %acc1;
    ld.shared.f32 %pv, [%spv + 4];
    ld.shared.f32 %vv, [%vvb + 516];
    fma.rn.f32 %acc0, %pv, %vv, %acc0;
    @%p2 ld.shared.f32 %vv, [%vvb + 644];
    @%p2 fma.rn.f32 %acc1, %pv, %vv, %acc1;
    ld.shared.f32 %pv, [%spv + 8];
    ld.shared.f32 %vv, [%vvb + 1032];
    fma.rn.f32 %acc0, %pv, %vv, %acc0;
    @%p2 ld.shared.f32 %vv, [%vvb + 1160];
    @%p2 fma.rn.f32 %acc1, %pv, %vv, %acc1;
    ld.shared.f32 %pv, [%spv + 12];
    ld.shared.f32 %vv, [%vvb + 1548];
    fma.rn.f32 %acc0, %pv, %vv, %acc0;
    @%p2 ld.shared.f32 %vv, [%vvb + 1676];
    @%p2 fma.rn.f32 %acc1, %pv, %vv, %acc1;
    add.u32 %spv, %spv, 16;
    add.u32 %vvb, %vvb, 2064;
    add.u32 %j, %j, 4;
    bra GAQ8_V_LOOP;
GAQ8_V_STORE:
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d0;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase2_32, s_acc;
    add.u32 %sbase2_32, %sbase2_32, %sb32;
    st.shared.f32 [%sbase2_32], %acc0;
    setp.ne.u32 %p2, %dpb, 2;
    @%p2 bra GAQ8_V_BAR;
    mul.lo.u32 %t2, %g, 129;
    add.u32 %t2, %t2, %d1;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase2_32, s_acc;
    add.u32 %sbase2_32, %sbase2_32, %sb32;
    st.shared.f32 [%sbase2_32], %acc1;
GAQ8_V_BAR:
    bar.sync 0;
    add.u32 %t0, %t0, 32;
    bra GAQ8_TILE_LOOP;

    // ---- write partials: per g -> [m, l, acc[hd]] at (A+g)*(hd+2) ----
GAQ8_PART_WRITE:
    mul.lo.u32 %tmp, %split, %nkv;
    add.u32 %tmp, %tmp, %kvh;
    mul.lo.u32 %tmp, %tmp, %ng;      // A = (split*nkv + kvh)*ng
    mov.u32 %tmp2, %hd;
    add.u32 %tmp2, %tmp2, 2;         // hd+2 stride in elements
    setp.ge.u32 %p, %r_tid, %ng;
    @%p bra GAQ8_PA_ACC;
    mov.u32 %g, %r_tid;
    add.u32 %tmp3, %tmp, %g;
    mul.lo.u32 %tmp3, %tmp3, %tmp2;
    cvt.u64.u32 %gaddr, %tmp3;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;
    mul.lo.u32 %t2, %g, 3;
    shl.b32 %sb32, %t2, 2;
    mov.u32 %sbase32, s_meta;
    add.u32 %sbase32, %sbase32, %sb32;
    ld.shared.f32 %m_old, [%sbase32];
    ld.shared.f32 %s_old, [%sbase32 + 4];
    st.global.f32 [%paddr], %m_old;
    add.u64 %paddr, %paddr, 4;
    st.global.f32 [%paddr], %s_old;
GAQ8_PA_ACC:
    mov.u32 %idx, %r_tid;
GAQ8_PA_LOOP:
    setp.ge.u32 %p, %idx, %qsz;
    @%p bra GAQ8_DONE;
    shr.u32 %g, %idx, %hshift;
    and.b32 %d, %idx, %hdm;
    add.u32 %t2, %tmp, %g;
    mul.lo.u32 %t2, %t2, %tmp2;
    add.u32 %t2, %t2, %d;
    add.u32 %t2, %t2, 2;
    cvt.u64.u32 %gaddr, %t2;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;
    mul.lo.u32 %tmp3, %g, 129;
    add.u32 %tmp3, %tmp3, %d;
    shl.b32 %sb32, %tmp3, 2;
    mov.u32 %sbase32, s_acc;
    add.u32 %sbase32, %sbase32, %sb32;
    ld.shared.f32 %val, [%sbase32];
    st.global.f32 [%paddr], %val;
    add.u32 %idx, %idx, 256;
    bra GAQ8_PA_LOOP;
GAQ8_DONE:
    ret;
}

// ============================================================================
// NN. embed_q4_k_iop: identical math to embed_q4_k_f32, but the token id is
//     fetched indirectly so a single CUDA-graph capture works for ANY prompt:
//       idx = iop[0] (current pos) - p_base (prefill skip offset)
//       tok = !(toks[idx])   (toks holds inverted u32 ids, like embed_q4_k)
//     iop[0] advances via iop_step_bump between unrolled graph steps, so each
//     replayed step embeds the next prompt token automatically.
//     Grid: (cols/256, 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry embed_q4_k_iop(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_iop,
    .param .u32 p_cols,
    .param .u32 p_base
)
{
    .reg .u64 %out, %w, %toks, %iop, %blk, %addr, %off;
    .reg .u32 %cols, %base, %r_tid, %s, %tok, %idx, %pos, %nb, %sb, %j, %l, %is0, %b0, %b1, %b2, %sc_q, %mn_q, %qbyte, %qval;
    .reg .b16 %h16;
    .reg .f32 %d, %dmin, %sc, %mn, %qf, %val;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %toks, [p_toks];
    ld.param.u64 %iop, [p_iop];
    ld.param.u32 %cols, [p_cols];
    ld.param.u32 %base, [p_base];

    // tok_idx = iop.pos - base; tok = !(toks[tok_idx])
    ld.global.u32 %pos, [%iop];
    sub.u32 %idx, %pos, %base;
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %toks, %off;
    ld.global.u32 %tok, [%addr];
    not.b32 %tok, %tok;

    shr.u32 %nb, %cols, 8;
    mov.u32 %s, %ctaid.x;
    mov.u32 %r_tid, %tid.x;

    // blk = w + (tok * nb + s) * 144
    mad.lo.u32 %j, %tok, %nb, %s;
    cvt.u64.u32 %off, %j;
    mul.lo.u64 %off, %off, 144;
    add.u64 %blk, %w, %off;

    ld.global.u16 %h16, [%blk];
    cvt.f32.f16 %d, %h16;
    ld.global.u16 %h16, [%blk + 2];
    cvt.f32.f16 %dmin, %h16;

    // subblock sb = r_tid >> 5 (0..7); j = sb >> 1 (0..3); hi_nibble = sb & 1
    shr.u32 %sb, %r_tid, 5;
    shr.u32 %j, %sb, 1;
    and.b32 %l, %r_tid, 31;

    setp.lt.u32 %p, %sb, 4;
    @!%p bra EIQ4K_HI_SC;
    add.u32 %is0, %sb, 4;
    cvt.u64.u32 %off, %is0; add.u64 %addr, %blk, %off; ld.global.u8 %b0, [%addr];
    and.b32 %sc_q, %b0, 63;
    add.u32 %is0, %sb, 8;
    cvt.u64.u32 %off, %is0; add.u64 %addr, %blk, %off; ld.global.u8 %b1, [%addr];
    and.b32 %mn_q, %b1, 63;
    bra EIQ4K_SC_DONE;
EIQ4K_HI_SC:
    // sc = (scales[sb+4] & 0xF) | ((scales[sb-4] >> 6) << 4)
    // mn = (scales[sb+4] >> 4)  | ((scales[sb]   >> 6) << 4)
    add.u32 %is0, %sb, 8;
    cvt.u64.u32 %off, %is0; add.u64 %addr, %blk, %off; ld.global.u8 %b0, [%addr];
    cvt.u64.u32 %off, %sb;  add.u64 %addr, %blk, %off; ld.global.u8 %b1, [%addr];
    add.u32 %is0, %sb, 4;
    cvt.u64.u32 %off, %is0; add.u64 %addr, %blk, %off; ld.global.u8 %b2, [%addr];
    and.b32 %sc_q, %b0, 15;
    shr.u32 %b1, %b1, 6;
    shl.b32 %b1, %b1, 4;
    or.b32 %sc_q, %sc_q, %b1;
    shr.u32 %mn_q, %b0, 4;
    shr.u32 %b2, %b2, 6;
    shl.b32 %b2, %b2, 4;
    or.b32 %mn_q, %mn_q, %b2;
EIQ4K_SC_DONE:
    cvt.rn.f32.u32 %qf, %sc_q;
    mul.f32 %sc, %d, %qf;
    cvt.rn.f32.u32 %qf, %mn_q;
    mul.f32 %mn, %dmin, %qf;

    // qbyte = blk[16 + j*32 + l]
    shl.b32 %is0, %j, 5;
    add.u32 %is0, %is0, %l;
    add.u32 %is0, %is0, 16;
    cvt.u64.u32 %off, %is0;
    add.u64 %addr, %blk, %off;
    ld.global.u8 %qbyte, [%addr];
    and.b32 %is0, %sb, 1;
    setp.eq.u32 %p, %is0, 0;
    @%p and.b32 %qval, %qbyte, 15;
    @!%p shr.u32 %qval, %qbyte, 4;

    cvt.rn.f32.u32 %qf, %qval;
    mul.f32 %val, %sc, %qf;
    sub.f32 %val, %val, %mn;

    shl.b32 %is0, %s, 8;
    add.u32 %is0, %is0, %r_tid;
    cvt.u64.u32 %off, %is0;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %out, %off;
    st.global.f32 [%addr], %val;
    ret;
}
.visible .entry rmsnorm_gemv_q4_fwb_mrp(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_res,
    .param .u64 p_wn,
    .param .f32 p_eps
)
{
    .shared .f32 rn_warp_sums[8];
    .shared .align 16 .f32 rn_sx[4096];
    .reg .u64 %y, %w, %x, %res, %rb0, %a0, %saddr, %x_addr, %y_addr, %off, %rs64, %t64, %off32u;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %wg, %rows, %n_super, %s;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3;
    .reg .u32 %pk0n, %pk1n, %pk2n, %pk3n;
    .reg .u32 %pk0nn, %pk1nn, %pk2nn, %pk3nn;
    .reg .u32 %pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn;
    .reg .u32 %q, %sb, %suboff, %off32, %mask;
    .reg .f16 %scale_h, %scale_hn, %scale_hnn;
    .reg .f32 %scal, %scaln, %scalnn, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3;
    .reg .f32 %blk, %fq, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %other;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3, %pn;
    .reg .pred %rn_psmem;
    .reg .u64 %rn_wn, %rn_ax, %rn_aw, %rn_addr;
    .reg .u32 %rn_sbase, %rn_smem, %rn_n, %rn_nv4, %rn_tc, %rn_i, %rn_j, %rn_saddr, %rn_off, %sx32, %sxaddr;
    .reg .f32 %rn_eps, %rn_sum, %rn_a, %rn_b, %rn_c, %rn_d, %rn_o, %rn_val, %rn_wt, %rn_fn, %rn_inv, %rn_x0, %rn_x1, %rn_x2, %rn_x3, %rn_w0, %rn_w1, %rn_w2, %rn_w3;

    ld.param.u64 %y, [p_y];
    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];
    ld.param.u64 %res, [p_res];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;

    mad.lo.u32 %wg, %r_bid, 8, %warp;
    mad.lo.u32 %row0, %wg, 4, 0;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra FWBMRP_DONE;

    // group base: rb0 = w + wg * (n_pairs * 1152), n_pairs = ceil(n_super/2)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %off, %t64, %rs64;
    add.u64 %rb0, %w, %off;

    // validity preds (warp-uniform)
    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1;
    setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2;
    setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3;
    setp.lt.u32 %pv3, %off32, %rows;

    // lane-derived invariants & running pointers
    shr.u32 %sb, %lane, 2;
    and.b32 %suboff, %lane, 7;
    shl.b32 %suboff, %suboff, 1;
    shr.u32 %row_s, %lane, 3;
    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %suboff;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %rb0, %t64;

    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %rb0, %t64;

    shl.b32 %sx32, %lane, 5;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.u32 %mask, 0xffffffff;

    // Prime iteration-0..2 weight/scale loads (depth-3 pipeline) so three
    // superblocks of DRAM traffic are in flight.
    // Pair-packed: packed addr for superblock t = a0_t - (t&1)*64,
    // scale addr = saddr_t + 512 - (t&1)*512.
    setp.lt.u32 %pn, %s, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%a0];
    @%pn ld.global.cs.b16 %scale_h, [%saddr + 512];
    mov.f32 %scal, 0.0;
    @%ps cvt.f32.f16 %scal, %scale_h;

    add.u32 %off32, %s, 1;
    setp.lt.u32 %pn, %off32, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0n, %pk1n, %pk2n, %pk3n}, [%a0 + 512];
    @%pn ld.global.cs.b16 %scale_hn, [%saddr + 576];
    mov.f32 %scaln, 0.0;
    @%ps cvt.f32.f16 %scaln, %scale_hn;

    add.u32 %off32, %s, 2;
    setp.lt.u32 %pn, %off32, %n_super;
    @%pn ld.global.cs.v4.u32 {%pk0nn, %pk1nn, %pk2nn, %pk3nn}, [%a0 + 1152];
    @%pn ld.global.cs.b16 %scale_hnn, [%saddr + 1664];
    mov.f32 %scalnn, 0.0;
    @%ps cvt.f32.f16 %scalnn, %scale_hnn;

    // ================= fused RMSNorm prologue =================
    // Bit-identical to rmsnorm_f32: same 256-thread v4 staging order, same
    // shfl reduction tree, same rsqrt.approx. Normalized x lands in rn_sx.
    mov.u32 %mask, 0xffffffff;
    ld.param.u64 %rn_wn, [p_wn];
    ld.param.f32 %rn_eps, [p_eps];
    mov.u32 %rn_sbase, rn_sx;
    mov.u32 %rn_smem, rn_warp_sums;
    mov.u32 %rn_n, %n_super;
    shl.b32 %rn_n, %rn_n, 8;              // n = n_super * 256 (caller guarantees %256==0, n<=4096)
    shr.u32 %rn_nv4, %rn_n, 2;
    and.b32 %rn_tc, %rn_n, 3;
    mov.u32 %rn_j, %r_tid;
    mov.f32 %rn_sum, 0.0;

RN4_SUM:
    setp.ge.u32 %p, %rn_j, %rn_nv4;
    @%p bra RN4_TAIL;
    cvt.u64.u32 %rn_addr, %rn_j;
    shl.b64 %rn_addr, %rn_addr, 4;
    add.u64 %rn_ax, %x, %rn_addr;
    ld.global.nc.v4.f32 {%rn_a, %rn_b, %rn_c, %rn_d}, [%rn_ax];
    shl.b32 %rn_off, %rn_j, 4;
    add.u32 %rn_saddr, %rn_sbase, %rn_off;
    st.shared.v4.f32 [%rn_saddr], {%rn_a, %rn_b, %rn_c, %rn_d};
    fma.rn.f32 %rn_sum, %rn_a, %rn_a, %rn_sum;
    fma.rn.f32 %rn_sum, %rn_b, %rn_b, %rn_sum;
    fma.rn.f32 %rn_sum, %rn_c, %rn_c, %rn_sum;
    fma.rn.f32 %rn_sum, %rn_d, %rn_d, %rn_sum;
    add.u32 %rn_j, %rn_j, 256;
    bra RN4_SUM;

RN4_TAIL:
    setp.lt.u32 %p, %r_tid, %rn_tc;
    @!%p bra RN_REDUCE;
    shl.b32 %rn_i, %rn_nv4, 2;
    add.u32 %rn_i, %rn_i, %r_tid;
    cvt.u64.u32 %rn_addr, %rn_i;
    shl.b64 %rn_addr, %rn_addr, 2;
    add.u64 %rn_ax, %x, %rn_addr;
    ld.global.nc.f32 %rn_a, [%rn_ax];
    fma.rn.f32 %rn_sum, %rn_a, %rn_a, %rn_sum;

RN_REDUCE:
    shfl.sync.bfly.b32 %rn_o, %rn_sum, 16, 31, %mask;
    add.f32 %rn_sum, %rn_sum, %rn_o;
    shfl.sync.bfly.b32 %rn_o, %rn_sum, 8, 31, %mask;
    add.f32 %rn_sum, %rn_sum, %rn_o;
    shfl.sync.bfly.b32 %rn_o, %rn_sum, 4, 31, %mask;
    add.f32 %rn_sum, %rn_sum, %rn_o;
    shfl.sync.bfly.b32 %rn_o, %rn_sum, 2, 31, %mask;
    add.f32 %rn_sum, %rn_sum, %rn_o;
    shfl.sync.bfly.b32 %rn_o, %rn_sum, 1, 31, %mask;
    add.f32 %rn_sum, %rn_sum, %rn_o;

    shr.u32 %warp, %r_tid, 5;
    setp.eq.u32 %p, %lane, 0;
    @%p bra RN_STORE_WARP;
    bra RN_WAIT_WARPS;

RN_STORE_WARP:
    shl.b32 %rn_off, %warp, 2;
    add.u32 %rn_saddr, %rn_smem, %rn_off;
    st.shared.f32 [%rn_saddr], %rn_sum;

RN_WAIT_WARPS:
    bar.sync 0;
    setp.lt.u32 %p, %r_tid, 32;
    @!%p bra RN_WAIT_INV;
    mov.f32 %rn_sum, 0.0;
    setp.lt.u32 %p, %r_tid, 8;
    @!%p bra RN_WARP0_SHFL;
    shl.b32 %rn_off, %r_tid, 2;
    add.u32 %rn_saddr, %rn_smem, %rn_off;
    ld.shared.f32 %rn_sum, [%rn_saddr];
RN_WARP0_SHFL:
    shfl.sync.bfly.b32 %rn_o, %rn_sum, 4, 31, %mask;
    add.f32 %rn_sum, %rn_sum, %rn_o;
    shfl.sync.bfly.b32 %rn_o, %rn_sum, 2, 31, %mask;
    add.f32 %rn_sum, %rn_sum, %rn_o;
    shfl.sync.bfly.b32 %rn_o, %rn_sum, 1, 31, %mask;
    add.f32 %rn_sum, %rn_sum, %rn_o;

    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra RN_WAIT_INV;
    cvt.rn.f32.u32 %rn_fn, %rn_n;
    div.rn.f32 %rn_val, %rn_sum, %rn_fn;
    add.f32 %rn_val, %rn_val, %rn_eps;
    rsqrt.approx.f32 %rn_inv, %rn_val;
    st.shared.f32 [%rn_smem], %rn_inv;

RN_WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %rn_inv, [%rn_smem];

    // pass 2: normalized x = (x*inv_rms)*w written back over staged raw x
    mov.u32 %rn_j, %r_tid;
RNORM_SMEM:
    setp.ge.u32 %p, %rn_j, %rn_nv4;
    @%p bra RNORM_DONE;
    shl.b32 %rn_off, %rn_j, 4;
    add.u32 %rn_saddr, %rn_sbase, %rn_off;
    ld.shared.v4.f32 {%rn_x0, %rn_x1, %rn_x2, %rn_x3}, [%rn_saddr];
    cvt.u64.u32 %rn_addr, %rn_j;
    shl.b64 %rn_addr, %rn_addr, 4;
    add.u64 %rn_aw, %rn_wn, %rn_addr;
    ld.global.nc.v4.f32 {%rn_w0, %rn_w1, %rn_w2, %rn_w3}, [%rn_aw];
    mul.f32 %rn_x0, %rn_x0, %rn_inv;
    mul.f32 %rn_x0, %rn_x0, %rn_w0;
    mul.f32 %rn_x1, %rn_x1, %rn_inv;
    mul.f32 %rn_x1, %rn_x1, %rn_w1;
    mul.f32 %rn_x2, %rn_x2, %rn_inv;
    mul.f32 %rn_x2, %rn_x2, %rn_w2;
    mul.f32 %rn_x3, %rn_x3, %rn_inv;
    mul.f32 %rn_x3, %rn_x3, %rn_w3;
    st.shared.v4.f32 [%rn_saddr], {%rn_x0, %rn_x1, %rn_x2, %rn_x3};
    add.u32 %rn_j, %rn_j, 256;
    bra RNORM_SMEM;

RNORM_DONE:
    bar.sync 0;

FWBMRP_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra FWBMRP_REDUCE;

    // Software prefetch depth-3: issue superblock s+3's weights + scale now.
    add.u32 %off32, %s, 3;
    setp.lt.u32 %pn, %off32, %n_super;
    and.b32 %off32, %off32, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %a0, 1728;
    sub.u64 %off, %off, %t64;
    @%pn ld.global.cs.v4.u32 {%pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn}, [%off];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %off, %saddr, 2240;
    sub.u64 %off, %off, %t64;
    @%pn ld.global.cs.b16 %scale_hnn, [%off];

    add.u32 %sxaddr, %rn_sbase, %sx32;
    ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sxaddr];
    ld.shared.v4.f32 {%x4, %x5, %x6, %x7}, [%sxaddr + 16];

    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    // balanced-tree sum_x: m8 = -8 * sum(x0..x7)
    add.f32 %scal, %x0, %x1;
    add.f32 %blk, %x2, %x3;
    add.f32 %fq, %x4, %x5;
    add.f32 %other, %x6, %x7;
    add.f32 %scal, %scal, %blk;
    add.f32 %fq, %fq, %other;
    add.f32 %scal, %scal, %fq;
    mul.f32 %other, %scal, -8.0;

    // ================= row 0 unpack =================
    @!%pv0 bra FWBMRP_R1;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk0, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc0, %fq, %sc0, %acc0;
FWBMRP_R1:
    // ================= row 1 unpack =================
    @!%pv1 bra FWBMRP_R2;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk1, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc1, %fq, %sc1, %acc1;
FWBMRP_R2:
    // ================= row 2 unpack =================
    @!%pv2 bra FWBMRP_R3;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk2, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk2, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk2, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk2, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk2, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk2, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk2, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk2, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc2, %fq, %sc2, %acc2;
FWBMRP_R3:
    // ================= row 3 unpack =================
    @!%pv3 bra FWBMRP_NEXT;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk3, 0, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk3, 4, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk3, 8, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk3, 12, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk3, 16, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk3, 20, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk3, 24, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk3, 28, 4;
    cvt.rn.f32.u32 %fq, %q;
    fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc3, %fq, %sc3, %acc3;
FWBMRP_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u32 %sx32, %sx32, 1024;
    add.u32 %s, %s, 1;
    // Rotate depth-3 pipeline: cur<-nxt<-nn<-nnn.
    mov.u32 %pk0, %pk0n;
    mov.u32 %pk1, %pk1n;
    mov.u32 %pk2, %pk2n;
    mov.u32 %pk3, %pk3n;
    mov.u32 %pk0n, %pk0nn;
    mov.u32 %pk1n, %pk1nn;
    mov.u32 %pk2n, %pk2nn;
    mov.u32 %pk3n, %pk3nn;
    mov.u32 %pk0nn, %pk0nnn;
    mov.u32 %pk1nn, %pk1nnn;
    mov.u32 %pk2nn, %pk2nnn;
    mov.u32 %pk3nn, %pk3nnn;
    mov.f32 %scal, %scaln;
    mov.f32 %scaln, %scalnn;
    mov.f32 %scalnn, 0.0;
    @%ps cvt.f32.f16 %scalnn, %scale_hnn;
    bra FWBMRP_LOOP;

FWBMRP_REDUCE:
    mov.u32 %mask, 0xffffffff;
    // row 0
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask;
    add.f32 %acc0, %acc0, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRP_R1D;
    @!%pv0 bra FWBMRP_R1D;
    cvt.u64.u32 %off32u, %row0;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRP_R0S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc0, %acc0, %blk;
FWBMRP_R0S:
    st.global.f32 [%y_addr], %acc0;
FWBMRP_R1D:
    // row 1
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask;
    add.f32 %acc1, %acc1, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRP_R2D;
    @!%pv1 bra FWBMRP_R2D;
    add.u32 %off32, %row0, 1;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRP_R1S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc1, %acc1, %blk;
FWBMRP_R1S:
    st.global.f32 [%y_addr], %acc1;
FWBMRP_R2D:
    // row 2
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask;
    add.f32 %acc2, %acc2, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRP_R3D;
    @!%pv2 bra FWBMRP_R3D;
    add.u32 %off32, %row0, 2;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRP_R2S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc2, %acc2, %blk;
FWBMRP_R2S:
    st.global.f32 [%y_addr], %acc2;
FWBMRP_R3D:
    // row 3
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask;
    add.f32 %acc3, %acc3, %other;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRP_DONE;
    @!%pv3 bra FWBMRP_DONE;
    add.u32 %off32, %row0, 3;
    cvt.u64.u32 %off32u, %off32;
    shl.b64 %off32u, %off32u, 2;
    add.u64 %y_addr, %y, %off32u;
    setp.ne.u64 %p, %res, 0;
    @!%p bra FWBMRP_R3S;
    add.u64 %saddr, %res, %off32u;
    ld.global.f32 %blk, [%saddr];
    add.f32 %acc3, %acc3, %blk;
FWBMRP_R3S:
    st.global.f32 [%y_addr], %acc3;

FWBMRP_DONE:
    ret;
}



"#;

// ============================================================================
// Batched-prefill kernels (appended at runtime via `extra_ptx()` / `all_ptx()`).
//
// `gemm_q4_fwb_mrp_m{M}`: warp-packed Q4_FWB GEMM for M tokens at once.
// Identical math to `quant_gemv_q4_fwb_mrp` per token (same nibble->float
// dequant, same per-row FMA order, same -8*sum(x) correction tree, same
// butterfly reduction order), so results are bit-identical to running the
// GEMV M times — but each warp reads the weight superblock ONCE and reuses
// the dequantized nibbles across all M token x-vectors.
//
//   y[m, row]      = sum_c w[row, c] * x[m, c]   (+ res[m, row] when res != 0)
//   x token stride = p_x_stride elements (usually = cols)
//   y token stride = p_y_stride elements (usually = rows)
//   res stride     = p_res_stride elements (usually = rows)
// Stores for tokens m >= p_m are predicated off (padded tail chunk).
// ============================================================================

fn gemm_mrp_batch_ptx(m: usize) -> String {
    let name = format!("gemm_q4_fwb_mrp_m{m}");
    let lname = name.to_uppercase();

    // ---- register declarations ----
    let mut u64_regs = vec![
        "%y", "%w", "%x", "%res", "%rb0", "%a0", "%saddr", "%off", "%rs64", "%t64",
        "%off32u", "%y_addr", "%r_addr", "%x_lane", "%y_stride", "%x_stride", "%res_stride",
    ];
    for i in 0..m {
        u64_regs.push(Box::leak(format!("%xaddr{i}").into_boxed_str()));
    }
    let u32_regs = vec![
        "%r_bid", "%r_tid", "%warp", "%lane", "%wg", "%rows", "%n_super", "%s", "%mc",
        "%row0", "%row_s", "%pk0", "%pk1", "%pk2", "%pk3", "%q", "%sb", "%suboff",
        "%off32", "%mask", "%mm",
    ];
    let mut f32_regs: Vec<&str> = vec![
        "%scal", "%sc0", "%sc1", "%sc2", "%sc3", "%blk", "%fq", "%other",
        "%x0", "%x1", "%x2", "%x3", "%x4", "%x5", "%x6", "%x7",
    ];
    for r in 0..4 {
        for i in 0..8 {
            f32_regs.push(Box::leak(format!("%wt{r}{i}").into_boxed_str()));
        }
    }
    for t in 0..m {
        for r in 0..4 {
            f32_regs.push(Box::leak(format!("%acc{t}{r}").into_boxed_str()));
        }
    }

    let mut s = String::with_capacity(64 * 1024);
    s.push_str(&format!(
        ".visible .entry {name}(\n    .param .u64 p_y,\n    .param .u64 p_w,\n    .param .u64 p_x,\n    .param .u64 p_res,\n    .param .u32 p_rows,\n    .param .u32 p_n_super,\n    .param .u32 p_m,\n    .param .u64 p_y_stride,\n    .param .u64 p_x_stride,\n    .param .u64 p_res_stride\n)\n{{\n"
    ));
    s.push_str(&format!("    .reg .u64 {};\n", u64_regs.join(", ")));
    s.push_str(&format!("    .reg .u32 {};\n", u32_regs.join(", ")));
    s.push_str(&format!("    .reg .f16 %scale_h;\n"));
    s.push_str(&format!("    .reg .f32 {};\n", f32_regs.join(", ")));
    s.push_str("    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3;\n\n");

    // ---- prologue ----
    s.push_str(
        "    ld.param.u64 %y, [p_y];\n    ld.param.u64 %w, [p_w];\n    ld.param.u64 %x, [p_x];\n    ld.param.u64 %res, [p_res];\n    ld.param.u32 %rows, [p_rows];\n    ld.param.u32 %n_super, [p_n_super];\n    ld.param.u32 %mc, [p_m];\n    ld.param.u64 %y_stride, [p_y_stride];\n    ld.param.u64 %x_stride, [p_x_stride];\n    ld.param.u64 %res_stride, [p_res_stride];\n\n",
    );
    s.push_str(
        "    mov.u32 %r_bid, %ctaid.x;\n    mov.u32 %r_tid, %tid.x;\n    shr.u32 %warp, %r_tid, 5;\n    and.b32 %lane, %r_tid, 31;\n    mad.lo.u32 %wg, %r_bid, 4, %warp;\n    mad.lo.u32 %row0, %wg, 4, 0;\n\n    setp.ge.u32 %p, %row0, %rows;\n",
    );
    s.push_str(&format!("    @%p bra {LNAME}_DONE;\n\n", LNAME = lname));
    s.push_str(
        "    add.u32 %off32, %n_super, 1;\n    shr.u32 %off32, %off32, 1;\n    mul.wide.u32 %rs64, %off32, 1152;\n    cvt.u64.u32 %t64, %wg;\n    mul.lo.u64 %off, %t64, %rs64;\n    add.u64 %rb0, %w, %off;\n\n    setp.lt.u32 %pv0, %row0, %rows;\n    add.u32 %off32, %row0, 1;\n    setp.lt.u32 %pv1, %off32, %rows;\n    add.u32 %off32, %row0, 2;\n    setp.lt.u32 %pv2, %off32, %rows;\n    add.u32 %off32, %row0, 3;\n    setp.lt.u32 %pv3, %off32, %rows;\n\n    shr.u32 %sb, %lane, 2;\n    and.b32 %suboff, %lane, 7;\n    shl.b32 %suboff, %suboff, 1;\n    shr.u32 %row_s, %lane, 3;\n    mad.lo.u32 %q, %row_s, 16, 512;\n    add.u32 %q, %q, %suboff;\n    cvt.u64.u32 %t64, %q;\n    add.u64 %saddr, %rb0, %t64;\n\n    add.u32 %row_s, %row_s, %row0;\n    setp.lt.u32 %ps, %row_s, %rows;\n\n    cvt.u64.u32 %t64, %lane;\n    shl.b64 %t64, %t64, 4;\n    add.u64 %a0, %rb0, %t64;\n\n    shl.b32 %q, %lane, 3;\n    cvt.u64.u32 %t64, %q;\n    shl.b64 %t64, %t64, 2;\n    add.u64 %x_lane, %x, %t64;\n\n",
    );
    for t in 0..m {
        s.push_str(&format!(
            "    mov.u32 %mm, {t};\n    cvt.u64.u32 %t64, %mm;\n    mul.lo.u64 %off, %t64, %x_stride;\n    shl.b64 %off, %off, 2;\n    add.u64 %xaddr{t}, %x_lane, %off;\n"
        ));
    }
    s.push_str("    mov.u32 %s, 0;\n    mov.u32 %pk0, 0;\n    mov.u32 %pk1, 0;\n    mov.u32 %pk2, 0;\n    mov.u32 %pk3, 0;\n    mov.u32 %mask, 0xffffffff;\n");
    for t in 0..m {
        for r in 0..4 {
            s.push_str(&format!("    mov.f32 %acc{t}{r}, 0.0;\n"));
        }
    }
    s.push('\n');

    // ---- main superblock loop ----
    s.push_str(&format!("{LNAME}_LOOP:\n", LNAME = lname));
    s.push_str(
        "    setp.ge.u32 %p, %s, %n_super;\n",
    );
    s.push_str(&format!("    @%p bra {LNAME}_REDUCE;\n\n", LNAME = lname));
    s.push_str(
        "    and.b32 %off32, %s, 1;\n    shl.b32 %q, %off32, 6;\n    cvt.u64.u32 %t64, %q;\n    sub.u64 %off, %a0, %t64;\n    ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%off];\n    shl.b32 %q, %off32, 9;\n    cvt.u64.u32 %t64, %q;\n    add.u64 %off, %saddr, 512;\n    sub.u64 %off, %off, %t64;\n    mov.f32 %scal, 0.0;\n    @%ps ld.global.cs.b16 %scale_h, [%off];\n    @%ps cvt.f32.f16 %scal, %scale_h;\n\n    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;\n    add.u32 %q, %sb, 8;\n    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;\n    add.u32 %q, %sb, 16;\n    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;\n    add.u32 %q, %sb, 24;\n    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;\n\n",
    );
    // dequantize 4 rows x 8 nibbles once per superblock
    for r in 0..4 {
        for i in 0..8 {
            s.push_str(&format!(
                "    bfe.u32 %q, %pk{r}, {}, 4;\n    cvt.rn.f32.u32 %wt{r}{i}, %q;\n",
                i * 4
            ));
        }
    }
    s.push('\n');
    // per-token compute
    for t in 0..m {
        s.push_str(&format!(
            "    ld.global.nc.L2::128B.v4.f32 {{%x0, %x1, %x2, %x3}}, [%xaddr{t}];\n    ld.global.nc.L2::128B.v4.f32 {{%x4, %x5, %x6, %x7}}, [%xaddr{t} + 16];\n\n    add.f32 %scal, %x0, %x1;\n    add.f32 %blk, %x2, %x3;\n    add.f32 %fq, %x4, %x5;\n    add.f32 %other, %x6, %x7;\n    add.f32 %scal, %scal, %blk;\n    add.f32 %fq, %fq, %other;\n    add.f32 %scal, %scal, %fq;\n    mul.f32 %other, %scal, -8.0;\n\n",
            t = t
        ));
        for r in 0..4 {
            s.push_str(&format!("    mov.f32 %blk, 0.0;\n"));
            for i in 0..8 {
                s.push_str(&format!(
                    "    fma.rn.f32 %blk, %wt{r}{i}, %x{i}, %blk;\n"
                ));
            }
            s.push_str(&format!(
                "    add.f32 %fq, %blk, %other;\n    fma.rn.f32 %acc{t}{r}, %fq, %sc{r}, %acc{t}{r};\n",
                t = t, r = r
            ));
        }
        s.push('\n');
    }
    // advance pointers
    s.push_str("    add.u64 %a0, %a0, 576;\n    add.u64 %saddr, %saddr, 576;\n");
    for t in 0..m {
        s.push_str(&format!("    add.u64 %xaddr{t}, %xaddr{t}, 1024;\n"));
    }
    s.push_str(&format!("    add.u32 %s, %s, 1;\n    bra {LNAME}_LOOP;\n\n", LNAME = lname));

    // ---- reduce + store ----
    s.push_str(&format!("{LNAME}_REDUCE:\n", LNAME = lname));
    s.push_str("    mov.u32 %mask, 0xffffffff;\n");
    for t in 0..m {
        for r in 0..4 {
            for b in [16u32, 8, 4, 2, 1] {
                s.push_str(&format!(
                    "    shfl.sync.bfly.b32 %other, %acc{t}{r}, {b}, 31, %mask;\n    add.f32 %acc{t}{r}, %acc{t}{r}, %other;\n"
                ));
            }
        }
    }
    s.push('\n');
    for t in 0..m {
    
        s.push_str(&format!(
            "    mov.u32 %mm, {t};\n    setp.lt.u32 %p, %mm, %mc;\n    @!%p bra {LNAME}_M{t}_DONE;\n",
            LNAME = lname, t = t
        ));
        for r in 0..4 {
            s.push_str(&format!(
                "    setp.eq.u32 %p, %lane, 0;\n    @!%p bra {LNAME}_M{t}R{r}_NXT;\n    @!%pv{r} bra {LNAME}_M{t}R{r}_NXT;\n",
                LNAME = lname, t = t, r = r
            ));
            s.push_str(&format!(
                "    add.u32 %off32, %row0, {r};\n    cvt.u64.u32 %off32u, %off32;\n    shl.b64 %off32u, %off32u, 2;\n    cvt.u64.u32 %t64, %mm;\n    mul.lo.u64 %off, %t64, %y_stride;\n    shl.b64 %off, %off, 2;\n    add.u64 %y_addr, %y, %off;\n    add.u64 %y_addr, %y_addr, %off32u;\n",
                r = r
            ));
            s.push_str(&format!(
                "    setp.ne.u64 %p, %res, 0;\n    @!%p bra {LNAME}_M{t}R{r}_NORS;\n    mul.lo.u64 %off, %t64, %res_stride;\n    shl.b64 %off, %off, 2;\n    add.u64 %r_addr, %res, %off;\n    add.u64 %r_addr, %r_addr, %off32u;\n    ld.global.f32 %blk, [%r_addr];\n    add.f32 %acc{t}{r}, %acc{t}{r}, %blk;\n{LNAME}_M{t}R{r}_NORS:\n    st.global.f32 [%y_addr], %acc{t}{r};\n{LNAME}_M{t}R{r}_NXT:\n",
                LNAME = lname, t = t, r = r
            ));
        }
        s.push_str(&format!("{LNAME}_M{t}_DONE:\n", LNAME = lname, t = t));
    }
    s.push_str(&format!("{LNAME}_DONE:\n    ret;\n}}\n\n", LNAME = lname));
    s
}

/// PTX for the batched-prefill kernels. Appended to `PTX_KERNELS` by `all_ptx()`.
pub fn extra_ptx() -> String {
    let mut s = String::with_capacity(256 * 1024);
    s.push_str(
        r#"
// ============================================================================
// Batched RMSNorm rows: grid=(m,1,1), block=(256,1,1). Each block computes
// out[row] = rmsnorm(x[row]) with row = ctaid.x; identical math to
// rmsnorm_f32 (same reduction order, same rsqrt.approx).
// ============================================================================
.visible .entry rmsnorm_rows_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f32 p_eps,
    .param .u32 p_x_stride,
    .param .u32 p_y_stride
)
{
    .shared .f32 smem[8];
    .shared .align 16 .f32 s_x[4096];
    .reg .u64 %out, %x, %w, %addr, %ax, %aw, %ao, %rs64;
    .reg .u32 %r_tid, %n, %nv4, %tc, %i, %j, %lane, %warp, %mask, %row, %xs, %ys;
    .reg .u32 %sbase32, %saddr32, %off32;
    .reg .f32 %eps, %sum, %a, %b, %c, %d, %other, %inv_rms;
    .reg .f32 %x0, %x1, %x2, %x3, %w0, %w1, %w2, %w3;
    .reg .f32 %o0, %o1, %o2, %o3, %val, %wt, %fn;
    .reg .pred %p, %p_smem;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %x, [p_x];
    ld.param.u64 %w, [p_w];
    ld.param.u32 %n, [p_n];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %xs, [p_x_stride];
    ld.param.u32 %ys, [p_y_stride];

    mov.u32 %row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %mask, 0xffffffff;
    mov.f32 %sum, 0.0;

    mul.wide.u32 %rs64, %row, %xs;
    shl.b64 %rs64, %rs64, 2;
    add.u64 %x, %x, %rs64;
    mul.wide.u32 %rs64, %row, %ys;
    shl.b64 %rs64, %rs64, 2;
    add.u64 %out, %out, %rs64;

    shr.u32 %nv4, %n, 2;
    and.b32 %tc, %n, 3;
    setp.le.u32 %p_smem, %n, 4096;
    mov.u32 %sbase32, s_x;

    mov.u32 %j, %r_tid;
RRMS4_SUM:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra RRMS4_TAIL;
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %ax, %x, %addr;
    ld.global.v4.f32 {%a, %b, %c, %d}, [%ax];
    @%p_smem shl.b32 %off32, %j, 4;
    @%p_smem add.u32 %saddr32, %sbase32, %off32;
    @%p_smem st.shared.v4.f32 [%saddr32], {%a, %b, %c, %d};
    fma.rn.f32 %sum, %a, %a, %sum;
    fma.rn.f32 %sum, %b, %b, %sum;
    fma.rn.f32 %sum, %c, %c, %sum;
    fma.rn.f32 %sum, %d, %d, %sum;
    add.u32 %j, %j, 256;
    bra RRMS4_SUM;

RRMS4_TAIL:
    setp.lt.u32 %p, %r_tid, %tc;
    @!%p bra RRMS_REDUCE;
    shl.b32 %i, %nv4, 2;
    add.u32 %i, %i, %r_tid;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %ax, %x, %addr;
    ld.global.f32 %a, [%ax];
    fma.rn.f32 %sum, %a, %a, %sum;

RRMS_REDUCE:
    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    setp.eq.u32 %p, %lane, 0;
    @%p bra RRMS_STORE_WARP;
    bra RRMS_WAIT_WARPS;

RRMS_STORE_WARP:
    mov.u32 %saddr32, smem;
    shl.b32 %off32, %warp, 2;
    add.u32 %saddr32, %saddr32, %off32;
    st.shared.f32 [%saddr32], %sum;

RRMS_WAIT_WARPS:
    bar.sync 0;
    setp.lt.u32 %p, %r_tid, 32;
    @!%p bra RRMS_WAIT_INV;
    mov.f32 %sum, 0.0;
    setp.lt.u32 %p, %r_tid, 8;
    @!%p bra RRMS_WARP0_SHFL;
    mov.u32 %saddr32, smem;
    shl.b32 %off32, %r_tid, 2;
    add.u32 %saddr32, %saddr32, %off32;
    ld.shared.f32 %sum, [%saddr32];
RRMS_WARP0_SHFL:
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask;
    add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask;
    add.f32 %sum, %sum, %other;

    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra RRMS_WAIT_INV;
    cvt.rn.f32.u32 %fn, %n;
    div.rn.f32 %val, %sum, %fn;
    add.f32 %val, %val, %eps;
    rsqrt.approx.f32 %inv_rms, %val;
    st.shared.f32 [smem], %inv_rms;

RRMS_WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %inv_rms, [smem];

    mov.u32 %j, %r_tid;
    @!%p_smem bra RRMS4_WRITE_GLOB;
RRMS4_WRITE_SMEM:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra RRMS4_WTAIL;
    shl.b32 %off32, %j, 4;
    add.u32 %saddr32, %sbase32, %off32;
    ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%saddr32];
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %aw, %w, %addr;
    add.u64 %ao, %out, %addr;
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%aw];
    mul.f32 %o0, %x0, %inv_rms;
    mul.f32 %o0, %o0, %w0;
    mul.f32 %o1, %x1, %inv_rms;
    mul.f32 %o1, %o1, %w1;
    mul.f32 %o2, %x2, %inv_rms;
    mul.f32 %o2, %o2, %w2;
    mul.f32 %o3, %x3, %inv_rms;
    mul.f32 %o3, %o3, %w3;
    st.global.v4.f32 [%ao], {%o0, %o1, %o2, %o3};
    add.u32 %j, %j, 256;
    bra RRMS4_WRITE_SMEM;

RRMS4_WRITE_GLOB:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra RRMS4_WTAIL;
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %ax, %x, %addr;
    add.u64 %aw, %w, %addr;
    add.u64 %ao, %out, %addr;
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%ax];
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%aw];
    mul.f32 %o0, %x0, %inv_rms;
    mul.f32 %o0, %o0, %w0;
    mul.f32 %o1, %x1, %inv_rms;
    mul.f32 %o1, %o1, %w1;
    mul.f32 %o2, %x2, %inv_rms;
    mul.f32 %o2, %o2, %w2;
    mul.f32 %o3, %x3, %inv_rms;
    mul.f32 %o3, %o3, %w3;
    st.global.v4.f32 [%ao], {%o0, %o1, %o2, %o3};
    add.u32 %j, %j, 256;
    bra RRMS4_WRITE_GLOB;

RRMS4_WTAIL:
    setp.lt.u32 %p, %r_tid, %tc;
    @!%p bra RRMS_DONE;
    shl.b32 %i, %nv4, 2;
    add.u32 %i, %i, %r_tid;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %ax, %x, %addr;
    add.u64 %aw, %w, %addr;
    add.u64 %ao, %out, %addr;
    ld.global.f32 %val, [%ax];
    ld.global.f32 %wt, [%aw];
    mul.f32 %val, %val, %inv_rms;
    mul.f32 %val, %val, %wt;
    st.global.f32 [%ao], %val;

RRMS_DONE:
    ret;
}
"#,
    );
    s.push_str(
        r#"
// ============================================================================
// vec_copy_f32: out[i] = x[i] for i < n. Grid: (ceil(n/256),1,1), Block: (256)
// ============================================================================
.visible .entry vec_copy_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u32 p_n
)
{
    .reg .u64 %out, %x, %addr;
    .reg .u32 %r_tid, %n, %nv4, %tc, %i, %j;
    .reg .f32 %a, %b, %c, %d;
    .reg .pred %p;

    ld.param.u64 %out, [p_out];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %nv4, %n, 2;
    and.b32 %tc, %n, 3;

    mov.u32 %j, %r_tid;
VC4_LOOP:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra VC4_TAIL;
    cvt.u64.u32 %addr, %j;
    shl.b64 %addr, %addr, 4;
    add.u64 %x, %x, %addr;
    add.u64 %out, %out, %addr;
    ld.global.v4.f32 {%a, %b, %c, %d}, [%x];
    st.global.v4.f32 [%out], {%a, %b, %c, %d};
    sub.u64 %x, %x, %addr;
    sub.u64 %out, %out, %addr;
    add.u32 %j, %j, 256;
    bra VC4_LOOP;

VC4_TAIL:
    setp.lt.u32 %p, %r_tid, %tc;
    @!%p bra VC_DONE;
    shl.b32 %i, %nv4, 2;
    add.u32 %i, %i, %r_tid;
    cvt.u64.u32 %addr, %i;
    shl.b64 %addr, %addr, 2;
    add.u64 %x, %x, %addr;
    add.u64 %out, %out, %addr;
    ld.global.f32 %a, [%x];
    st.global.f32 [%out], %a;

VC_DONE:
    ret;
}

// ============================================================================
// iop_fill_seq: iop_arr[t] = (pos0+t) | ((pos0+t+1)<<32) for t < m.
// Stream-ordered replacement for the batched-prefill pinned->device iop
// upload: no host pinned buffer, so the host enqueueing the NEXT chunk can
// never overwrite values the GPU has not copied yet (the old path raced and
// produced nondeterministic RoPE/KV positions under launch-ahead load).
// Grid: (1,1,1), Block: (32,1,1). m <= 32.
// ============================================================================
.visible .entry iop_fill_seq(
    .param .u64 p_iop,
    .param .u32 p_pos0,
    .param .u32 p_m
)
{
    .reg .u64 %iop, %addr, %v;
    .reg .u32 %pos0, %m, %pos, %seq, %t;
    .reg .pred %p;

    ld.param.u64 %iop, [p_iop];
    ld.param.u32 %pos0, [p_pos0];
    ld.param.u32 %m, [p_m];
    mov.u32 %t, %tid.x;

    setp.ge.u32 %p, %t, %m;
    @%p ret;

    add.u32 %pos, %pos0, %t;
    add.u32 %seq, %pos, 1;
    cvt.u64.u32 %v, %pos;
    cvt.u64.u32 %addr, %seq;
    shl.b64 %addr, %addr, 32;
    or.b64 %v, %v, %addr;

    cvt.u64.u32 %addr, %t;
    shl.b64 %addr, %addr, 3;
    add.u64 %addr, %iop, %addr;
    st.global.u64 [%addr], %v;
    ret;
}

// ============================================================================
// Low-register depth-3 prefetch Q4_FWB warp-packed GEMV (quant_gemv_q4_fwb_mrp_d1)
// ============================================================================
.visible .entry quant_gemv_q4_fwb_mrp_d1(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_res
)
{
    .reg .u64 %w, %x, %a0, %saddr, %x_addr, %t64, %rs64, %res_p;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %nwarps, %wg, %rows, %n_super, %s;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3;
    .reg .u32 %pk0n, %pk1n, %pk2n, %pk3n;
    .reg .u32 %pk0nn, %pk1nn, %pk2nn, %pk3nn;
    .reg .u32 %pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn;
    .reg .u32 %q, %sb, %off32, %mask;
    .reg .b16 %sh0, %sh1, %sh2, %sh3;
    .reg .f32 %scal, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3;
    .reg .f32 %blk, %fq, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %other;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3, %pn, %pns;

    ld.param.u64 %w, [p_w];
    ld.param.u64 %x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %nwarps, %ntid.x;
    shr.u32 %nwarps, %nwarps, 5;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mad.lo.u32 %wg, %r_bid, %nwarps, %warp;
    shl.b32 %row0, %wg, 2;

    setp.ge.u32 %p, %row0, %rows;
    @%p bra FWBMRPD1_DONE;

    // group stride = n_pairs * 1152, n_pairs = ceil(n_super/2) (pair-packed)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;
    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %t64, %t64, %rs64;
    add.u64 %w, %w, %t64;

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1; setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2; setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3; setp.lt.u32 %pv3, %off32, %rows;

    shr.u32 %sb, %lane, 2;
    and.b32 %off32, %lane, 7;
    shl.b32 %off32, %off32, 1;
    shr.u32 %row_s, %lane, 3;
    mad.lo.u32 %q, %row_s, 16, 512;
    add.u32 %q, %q, %off32;
    cvt.u64.u32 %t64, %q;
    add.u64 %saddr, %w, %t64;

    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %w, %t64;

    shl.b32 %q, %lane, 5;
    cvt.u64.u32 %t64, %q;
    add.u64 %x_addr, %x, %t64;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.u32 %mask, 0xffffffff;

    mov.b16 %sh0, 0;
    setp.lt.u32 %pn, %s, %n_super;
    and.pred %pns, %pn, %ps;
    @%pn ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%a0];
    @%pns ld.global.cs.b16 %sh0, [%saddr + 512];

    add.u32 %off32, %s, 1;
    setp.lt.u32 %pn, %off32, %n_super;
    and.pred %pns, %pn, %ps;
    mov.b16 %sh1, 0;
    @%pn ld.global.cs.v4.u32 {%pk0n, %pk1n, %pk2n, %pk3n}, [%a0 + 512];
    @%pns ld.global.cs.b16 %sh1, [%saddr + 576];

    add.u32 %off32, %s, 2;
    setp.lt.u32 %pn, %off32, %n_super;
    and.pred %pns, %pn, %ps;
    mov.b16 %sh2, 0;
    @%pn ld.global.cs.v4.u32 {%pk0nn, %pk1nn, %pk2nn, %pk3nn}, [%a0 + 1152];
    @%pns ld.global.cs.b16 %sh2, [%saddr + 1664];

FWBMRPD1_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra FWBMRPD1_REDUCE;

    add.u32 %off32, %s, 3;
    setp.lt.u32 %pn, %off32, %n_super;
    and.pred %pns, %pn, %ps;
    mov.b16 %sh3, 0;
    // pair-packed fixups for t = s+3: packed = a0+1728 - (t&1)*64,
    // scale = saddr+2240 - (t&1)*512 (%w is dead here -> scratch)
    and.b32 %off32, %off32, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    add.u64 %w, %a0, 1728;
    sub.u64 %w, %w, %t64;
    @%pn ld.global.cs.v4.u32 {%pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn}, [%w];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %w, %saddr, 2240;
    sub.u64 %w, %w, %t64;
    @%pns ld.global.cs.b16 %sh3, [%w];

    ld.global.nc.L2::128B.v4.f32 {%x0, %x1, %x2, %x3}, [%x_addr];
    ld.global.nc.L2::128B.v4.f32 {%x4, %x5, %x6, %x7}, [%x_addr + 16];

    add.f32 %scal, %x0, %x1;
    add.f32 %blk, %x2, %x3;
    add.f32 %fq, %x4, %x5;
    add.f32 %other, %x6, %x7;
    add.f32 %scal, %scal, %blk;
    add.f32 %fq, %fq, %other;
    add.f32 %scal, %scal, %fq;
    mul.f32 %other, %scal, -8.0;

    cvt.f32.f16 %scal, %sh0;
    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    @!%pv0 bra FWBMRPD1_R1;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk0, 0, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc0, %fq, %sc0, %acc0;
FWBMRPD1_R1:
    @!%pv1 bra FWBMRPD1_R2;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk1, 0, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc1, %fq, %sc1, %acc1;
FWBMRPD1_R2:
    @!%pv2 bra FWBMRPD1_R3;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk2, 0, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk2, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk2, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk2, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk2, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk2, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk2, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk2, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc2, %fq, %sc2, %acc2;
FWBMRPD1_R3:
    @!%pv3 bra FWBMRPD1_NEXT;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk3, 0, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk3, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk3, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk3, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk3, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk3, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk3, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk3, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc3, %fq, %sc3, %acc3;
FWBMRPD1_NEXT:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u64 %x_addr, %x_addr, 1024;
    add.u32 %s, %s, 1;
    mov.u32 %pk0, %pk0n; mov.u32 %pk1, %pk1n; mov.u32 %pk2, %pk2n; mov.u32 %pk3, %pk3n;
    mov.u32 %pk0n, %pk0nn; mov.u32 %pk1n, %pk1nn; mov.u32 %pk2n, %pk2nn; mov.u32 %pk3n, %pk3nn;
    mov.u32 %pk0nn, %pk0nnn; mov.u32 %pk1nn, %pk1nnn; mov.u32 %pk2nn, %pk2nnn; mov.u32 %pk3nn, %pk3nnn;
    mov.b16 %sh0, %sh1;
    mov.b16 %sh1, %sh2;
    mov.b16 %sh2, %sh3;
    bra FWBMRPD1_LOOP;

FWBMRPD1_REDUCE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask; add.f32 %acc3, %acc3, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra FWBMRPD1_DONE;
    ld.param.u64 %a0, [p_y];
    ld.param.u64 %res_p, [p_res];
    cvt.u64.u32 %rs64, %row0;
    shl.b64 %rs64, %rs64, 2;
    add.u64 %a0, %a0, %rs64;
    setp.ne.u64 %pn, %res_p, 0;
    @%pn add.u64 %res_p, %res_p, %rs64;

    @!%pv0 bra FWBMRPD1_W1;
    @%pn ld.global.f32 %blk, [%res_p];
    @%pn add.f32 %acc0, %acc0, %blk;
    st.global.f32 [%a0], %acc0;
FWBMRPD1_W1:
    @!%pv1 bra FWBMRPD1_W2;
    @%pn ld.global.f32 %blk, [%res_p + 4];
    @%pn add.f32 %acc1, %acc1, %blk;
    st.global.f32 [%a0 + 4], %acc1;
FWBMRPD1_W2:
    @!%pv2 bra FWBMRPD1_W3;
    @%pn ld.global.f32 %blk, [%res_p + 8];
    @%pn add.f32 %acc2, %acc2, %blk;
    st.global.f32 [%a0 + 8], %acc2;
FWBMRPD1_W3:
    @!%pv3 bra FWBMRPD1_DONE;
    @%pn ld.global.f32 %blk, [%res_p + 12];
    @%pn add.f32 %acc3, %acc3, %blk;
    st.global.f32 [%a0 + 12], %acc3;
FWBMRPD1_DONE:
    ret;
}

// ============================================================================
// Grouped GQA attention v2 + optional self-merge:
// - Eliminates s_acc[516] (keeps acc0/acc1 purely in registers across tiles).
// - Pairs adjacent dims (d0=dh*64+2*lane, d1=d0+1) so each V load is a single
//   32-bit ld.shared.u32 (half as many smem loads, zero bank conflicts).
// - Keeps running (m, l) in registers of even-warp lane 0.
// - If p_out != 0: single-split fast-path writes out directly; multi-split
//   uses atomic done_cnt[kvh] so the last arriving block merges all ng heads
//   in parallel and writes p_out in ONE kernel launch (no gqa_merge launch!).
//   Grid: (n_kv_heads, n_splits, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry gqa_attn_gqa_merged_f16(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_part,
    .param .u64 p_cnt,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_head_dim,
    .param .u32 p_max_seq,
    .param .u64 p_iop,
    .param .u32 p_n_splits,
    .param .f32 p_inv_sqrt_d
)
{
    .shared .align 16 .u32 s_k[2176];  // [32][136] f16 rows
    .shared .align 16 .u32 s_v[2176];  // [32][136] f16 rows
    .shared .align 16 .f32 s_q[528];   // [4][132] f32 rows
    .shared .f32 s_scores[128];        // [4][32]
    .shared .align 16 .f32 s_dot[256]; // [4][2][32]
    .shared .f32 s_alpha[4];           // [4] per-tile alpha
    .shared .f32 s_ma[64];             // [4][16] merge alphas
    .shared .f32 s_mden[4];            // [4] merge inv_den
    .shared .u32 s_done;

    .reg .u64 %out, %q, %kc, %vc, %part, %cnt, %gaddr, %paddr;
    .reg .u64 %sbase, %sb, %gbase, %qp, %kp, %vp, %sp;
    .reg .u32 %r_tid, %warp, %lane, %kvh, %split, %nq, %nkv, %hd, %ng, %max_seq;
    .reg .u32 %seq_len, %nsplit, %chunk, %t0, %t1, %t, %j, %d, %d0, %d1, %dpb, %dh;
    .reg .u32 %dhalf, %dend, %e, %idx, %tmp, %tmp2, %tmp3, %t2, %g, %is_v, %qsz, %kvb_e;
    .reg .u32 %c, %g8, %nch, %kcc, %lgc, %cpr1, %w0, %w1, %w2, %w3, %mask, %pstride, %first_e;
    .reg .f32 %inv_sd, %dot, %other, %val, %pv, %acc0, %acc1, %m_acc, %l_acc;
    .reg .f32 %fq0, %fq1, %fq2, %fq3, %fk0, %fk1, %fk2, %fk3;
    .reg .f32 %m_new, %alpha, %s_new, %m_tile, %f0, %f1, %best, %den, %num;
    .reg .b16 %h0, %h1;
    .reg .pred %p, %p2, %p_dpb2, %p_act;

    ld.param.u64 %q, [p_q];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %part, [p_part];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_head_dim];
    ld.param.u32 %max_seq, [p_max_seq];
    ld.param.u64 %gaddr, [p_iop];
    ld.global.u32 %seq_len, [%gaddr + 4];
    min.u32 %seq_len, %seq_len, %max_seq;
    ld.param.u32 %nsplit, [p_n_splits];
    ld.param.f32 %inv_sd, [p_inv_sqrt_d];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %kvh, %ctaid.x;
    mov.u32 %split, %ctaid.y;
    mov.u32 %mask, 0xffffffff;

    div.u32 %ng, %nq, %nkv;
    mul.lo.u32 %kvb_e, %kvh, %max_seq;
    mul.lo.u32 %kvb_e, %kvb_e, %hd;

    shr.u32 %g, %warp, 1;
    and.b32 %dh, %warp, 1;
    setp.lt.u32 %p_act, %g, %ng;
    shr.u32 %dpb, %hd, 6;
    setp.eq.u32 %p_dpb2, %dpb, 2;

    // Warp dim indices: paired (2*lane, 2*lane+1) when dpb==2, else (lane, lane)
    @%p_dpb2 shl.b32 %tmp, %lane, 1;
    @!%p_dpb2 mov.u32 %tmp, %lane;
    shr.u32 %tmp2, %hd, 1;
    mul.lo.u32 %tmp2, %tmp2, %dh;
    add.u32 %d0, %tmp2, %tmp;
    add.u32 %d1, %d0, 1;

    // Load s_q[g][d]
    mul.lo.u32 %qsz, %ng, %hd;
    mov.u32 %idx, %r_tid;
GAM_Q_LOOP:
    setp.ge.u32 %p, %idx, %qsz;
    @%p bra GAM_Q_DONE;
    mul.lo.u32 %tmp, %kvh, %ng;
    mul.lo.u32 %tmp, %tmp, %hd;
    add.u32 %tmp, %tmp, %idx;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %gaddr, %q, %gaddr;
    ld.global.f32 %val, [%gaddr];
    div.u32 %tmp2, %idx, %hd;
    rem.u32 %d, %idx, %hd;
    mul.lo.u32 %t2, %tmp2, 132;
    add.u32 %t2, %t2, %d;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_q;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %val;
    add.u32 %idx, %idx, 256;
    bra GAM_Q_LOOP;
GAM_Q_DONE:
    bar.sync 0;

    // Register accumulators + softmax state (ZERO s_acc / s_meta!)
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %m_acc, -1.0e30;
    mov.f32 %l_acc, 0.0;

    add.u32 %tmp, %seq_len, %nsplit;
    sub.u32 %tmp, %tmp, 1;
    div.u32 %chunk, %tmp, %nsplit;
    mul.lo.u32 %t0, %split, %chunk;
    add.u32 %tmp, %t0, %chunk;
    min.u32 %t1, %tmp, %seq_len;

    mul.lo.u32 %nch, %hd, 8;
    mul.lo.u32 %kcc, %hd, 4;
    mov.u32 %lgc, 3;
    setp.eq.u32 %p, %hd, 128;
    @%p mov.u32 %lgc, 4;
    shr.u32 %cpr1, %hd, 3;
    sub.u32 %cpr1, %cpr1, 1;
    shr.u32 %dhalf, %hd, 1;

GAM_TILE_LOOP:
    setp.ge.u32 %p, %t0, %t1;
    @%p bra GAM_FINISH;

    // Stage K/V tile -> shared
    mov.u32 %e, %r_tid;
GAM_STAGE_LOOP:
    setp.ge.u32 %p, %e, %nch;
    @%p bra GAM_STAGE_DONE;
    mov.u32 %is_v, 0;
    mov.u32 %c, %e;
    setp.ge.u32 %p2, %e, %kcc;
    @%p2 mov.u32 %is_v, 1;
    @%p2 sub.u32 %c, %e, %kcc;
    shr.u32 %j, %c, %lgc;
    and.b32 %g8, %c, %cpr1;
    shl.b32 %d, %g8, 3;
    add.u32 %t, %t0, %j;
    mul.lo.u32 %tmp, %t, %hd;
    add.u32 %tmp, %tmp, %d;
    add.u32 %tmp, %tmp, %kvb_e;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 1;
    mov.u64 %gbase, %kc;
    setp.ne.u32 %p2, %is_v, 0;
    @%p2 mov.u64 %gbase, %vc;
    add.u64 %gaddr, %gbase, %gaddr;
    mov.u32 %w0, 0; mov.u32 %w1, 0; mov.u32 %w2, 0; mov.u32 %w3, 0;
    setp.lt.u32 %p, %t, %t1;
    @%p ld.global.cg.v4.u32 {%w0, %w1, %w2, %w3}, [%gaddr];
    mul.lo.u32 %t2, %j, 136;
    add.u32 %t2, %t2, %d;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 1;
    mov.u64 %sbase, s_k;
    setp.ne.u32 %p2, %is_v, 0;
    @%p2 mov.u64 %sbase, s_v;
    add.u64 %sbase, %sbase, %sb;
    st.shared.v4.u32 [%sbase], {%w0, %w1, %w2, %w3};
    add.u32 %e, %e, 256;
    bra GAM_STAGE_LOOP;
GAM_STAGE_DONE:
    bar.sync 0;

    // Scores: warp pair -> head g, dim half dh
    @!%p_act bra GAM_SCORE_BAR;
    add.u32 %t, %t0, %lane;
    mov.f32 %dot, -1.0e30;
    setp.lt.u32 %p2, %t, %t1;
    @!%p2 bra GAM_SCORE_STORE;
    mov.f32 %dot, 0.0;
    mul.lo.u32 %tmp, %dh, %dhalf;
    add.u32 %dend, %tmp, %dhalf;
    mul.lo.u32 %t2, %g, 132;
    add.u32 %t2, %t2, %tmp;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %qp, s_q;
    add.u64 %qp, %qp, %sb;
    mul.lo.u32 %t2, %lane, 136;
    add.u32 %t2, %t2, %tmp;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 1;
    mov.u64 %kp, s_k;
    add.u64 %kp, %kp, %sb;
    mov.u32 %d, %tmp;
GAM_SCORE_DOT:
    setp.ge.u32 %p, %d, %dend;
    @%p bra GAM_SCORE_STORE;
    ld.shared.v4.f32 {%fq0, %fq1, %fq2, %fq3}, [%qp];
    ld.shared.v4.u32 {%w0, %w1, %w2, %w3}, [%kp];
    mov.b32 {%h0, %h1}, %w0; cvt.f32.f16 %fk0, %h0; cvt.f32.f16 %fk1, %h1;
    mov.b32 {%h0, %h1}, %w1; cvt.f32.f16 %fk2, %h0; cvt.f32.f16 %fk3, %h1;
    fma.rn.f32 %dot, %fq0, %fk0, %dot;
    fma.rn.f32 %dot, %fq1, %fk1, %dot;
    fma.rn.f32 %dot, %fq2, %fk2, %dot;
    fma.rn.f32 %dot, %fq3, %fk3, %dot;
    ld.shared.v4.f32 {%fq0, %fq1, %fq2, %fq3}, [%qp + 16];
    mov.b32 {%h0, %h1}, %w2; cvt.f32.f16 %fk0, %h0; cvt.f32.f16 %fk1, %h1;
    mov.b32 {%h0, %h1}, %w3; cvt.f32.f16 %fk2, %h0; cvt.f32.f16 %fk3, %h1;
    fma.rn.f32 %dot, %fq0, %fk0, %dot;
    fma.rn.f32 %dot, %fq1, %fk1, %dot;
    fma.rn.f32 %dot, %fq2, %fk2, %dot;
    fma.rn.f32 %dot, %fq3, %fk3, %dot;
    add.u64 %qp, %qp, 32;
    add.u64 %kp, %kp, 16;
    add.u32 %d, %d, 8;
    bra GAM_SCORE_DOT;
GAM_SCORE_STORE:
    mul.lo.u32 %t2, %g, 64;
    mul.lo.u32 %tmp3, %dh, 32;
    add.u32 %t2, %t2, %tmp3;
    add.u32 %t2, %t2, %lane;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_dot;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %dot;
GAM_SCORE_BAR:
    bar.sync 0;

    @!%p_act bra GAM_SCORE_WAIT;
    setp.ne.u32 %p, %dh, 0;
    @%p bra GAM_SCORE_WAIT;
    mul.lo.u32 %t2, %g, 64;
    add.u32 %t2, %t2, %lane;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_dot;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %f0, [%sbase];
    ld.shared.f32 %f1, [%sbase + 128];
    add.f32 %dot, %f0, %f1;

    mul.f32 %dot, %dot, %inv_sd;
    mov.f32 %m_tile, %dot;
    shfl.sync.bfly.b32 %other, %m_tile, 16, 31, %mask; max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 8, 31, %mask; max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 4, 31, %mask; max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 2, 31, %mask; max.f32 %m_tile, %m_tile, %other;
    shfl.sync.bfly.b32 %other, %m_tile, 1, 31, %mask; max.f32 %m_tile, %m_tile, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra GAM_BCAST_MNEW;
    max.f32 %m_new, %m_acc, %m_tile;
    sub.f32 %val, %m_acc, %m_new;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %alpha, %val;
    mov.f32 %m_acc, %m_new;
    cvt.u64.u32 %sb, %g;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_alpha;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %alpha;
GAM_BCAST_MNEW:
    shfl.sync.idx.b32 %m_new, %m_new, 0, 31, %mask;

    sub.f32 %val, %dot, %m_new;
    mul.f32 %val, %val, 1.44269504;
    ex2.approx.f32 %pv, %val;
    mul.lo.u32 %tmp2, %g, 32;
    add.u32 %tmp2, %tmp2, %lane;
    cvt.u64.u32 %sb, %tmp2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_scores;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %pv;

    shfl.sync.bfly.b32 %other, %pv, 16, 31, %mask; add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 8, 31, %mask; add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 4, 31, %mask; add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 2, 31, %mask; add.f32 %pv, %pv, %other;
    shfl.sync.bfly.b32 %other, %pv, 1, 31, %mask; add.f32 %pv, %pv, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra GAM_SCORE_WAIT;
    mul.f32 %s_new, %l_acc, %alpha;
    add.f32 %l_acc, %s_new, %pv;
GAM_SCORE_WAIT:
    bar.sync 0;

    // V accumulation directly in registers %acc0, %acc1!
    @!%p_act bra GAM_V_BAR;
    cvt.u64.u32 %sb, %g;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_alpha;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %alpha, [%sbase];
    mul.f32 %acc0, %acc0, %alpha;
    mul.f32 %acc1, %acc1, %alpha;

    mul.lo.u32 %t2, %g, 32;
    cvt.u64.u32 %sb, %t2;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sp, s_scores;
    add.u64 %sp, %sp, %sb;
    cvt.u64.u32 %sb, %d0;
    shl.b64 %sb, %sb, 1;
    mov.u64 %vp, s_v;
    add.u64 %vp, %vp, %sb;
    mov.u32 %j, 0;
    @!%p_dpb2 bra GAM_V_DPB1;
GAM_V_DPB2:
    setp.ge.u32 %p, %j, 32;
    @%p bra GAM_V_BAR;
    ld.shared.f32 %pv, [%sp];
    ld.shared.u32 %w0, [%vp];
    mov.b32 {%h0, %h1}, %w0;
    cvt.f32.f16 %fk0, %h0;
    cvt.f32.f16 %fk1, %h1;
    fma.rn.f32 %acc0, %pv, %fk0, %acc0;
    fma.rn.f32 %acc1, %pv, %fk1, %acc1;
    ld.shared.f32 %pv, [%sp + 4];
    ld.shared.u32 %w0, [%vp + 272];
    mov.b32 {%h0, %h1}, %w0;
    cvt.f32.f16 %fk0, %h0;
    cvt.f32.f16 %fk1, %h1;
    fma.rn.f32 %acc0, %pv, %fk0, %acc0;
    fma.rn.f32 %acc1, %pv, %fk1, %acc1;
    add.u64 %vp, %vp, 544;
    add.u64 %sp, %sp, 8;
    add.u32 %j, %j, 2;
    bra GAM_V_DPB2;
GAM_V_DPB1:
    setp.ge.u32 %p, %j, 32;
    @%p bra GAM_V_BAR;
    ld.shared.f32 %pv, [%sp];
    ld.shared.u16 %h0, [%vp];
    cvt.f32.f16 %fk0, %h0;
    fma.rn.f32 %acc0, %pv, %fk0, %acc0;
    ld.shared.f32 %pv, [%sp + 4];
    ld.shared.u16 %h0, [%vp + 272];
    cvt.f32.f16 %fk0, %h0;
    fma.rn.f32 %acc0, %pv, %fk0, %acc0;
    add.u64 %vp, %vp, 544;
    add.u64 %sp, %sp, 8;
    add.u32 %j, %j, 2;
    bra GAM_V_DPB1;
GAM_V_BAR:
    bar.sync 0;
    add.u32 %t0, %t0, 32;
    bra GAM_TILE_LOOP;

GAM_FINISH:
    ld.param.u64 %out, [p_out];
    // Fast path: p_out != 0 && n_splits == 1 -> write directly to out (zero part traffic!)
    setp.ne.u64 %p, %out, 0;
    setp.eq.u32 %p2, %nsplit, 1;
    and.pred %p, %p, %p2;
    @!%p bra GAM_WRITE_PART;

    @!%p_act bra GAM_S1_BAR;
    setp.ne.u32 %p, %dh, 0;
    @%p bra GAM_S1_BAR;
    setp.ne.u32 %p, %lane, 0;
    @%p bra GAM_S1_BAR;
    rcp.approx.f32 %den, %l_acc;
    cvt.u64.u32 %sb, %g;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_alpha;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %den;
GAM_S1_BAR:
    bar.sync 0;
    @!%p_act bra GAM_DONE;
    cvt.u64.u32 %sb, %g;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_alpha;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %den, [%sbase];
    mul.f32 %acc0, %acc0, %den;
    mul.f32 %acc1, %acc1, %den;
    mul.lo.u32 %tmp, %kvh, %ng;
    add.u32 %tmp, %tmp, %g;
    mul.lo.u32 %tmp, %tmp, %hd;
    add.u32 %tmp, %tmp, %d0;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %out, %gaddr;
    @%p_dpb2 st.global.v2.f32 [%paddr], {%acc0, %acc1};
    @!%p_dpb2 st.global.f32 [%paddr], %acc0;
    ret;

GAM_WRITE_PART:
    // part offset A = (split*nkv + kvh)*ng, stride = hd+2
    mul.lo.u32 %tmp, %split, %nkv;
    add.u32 %tmp, %tmp, %kvh;
    mul.lo.u32 %tmp, %tmp, %ng;
    add.u32 %tmp2, %hd, 2;

    @!%p_act bra GAM_WP_BAR;
    add.u32 %tmp3, %tmp, %g;
    mul.lo.u32 %tmp3, %tmp3, %tmp2;
    cvt.u64.u32 %gaddr, %tmp3;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;

    setp.eq.u32 %p, %dh, 0;
    setp.eq.u32 %p2, %lane, 0;
    and.pred %p, %p, %p2;
    @%p st.global.f32 [%paddr], %m_acc;
    @%p st.global.f32 [%paddr + 4], %l_acc;

    add.u32 %tmp3, %d0, 2;
    cvt.u64.u32 %gaddr, %tmp3;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %paddr, %gaddr;
    @%p_dpb2 st.global.v2.f32 [%paddr], {%acc0, %acc1};
    @!%p_dpb2 st.global.f32 [%paddr], %acc0;
GAM_WP_BAR:
    bar.sync 0;

    setp.eq.u64 %p, %out, 0;
    @%p bra GAM_DONE;

    // Atomic arrival counter: last arriving split of this kvh merges all ng heads
    ld.param.u64 %cnt, [p_cnt];
    cvt.u64.u32 %gaddr, %kvh;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %cnt, %cnt, %gaddr;
    setp.ne.u32 %p, %r_tid, 0;
    @%p bra GAM_CNT_BAR;
    membar.gl;
    atom.global.add.u32 %tmp, [%cnt], 1;
    st.shared.u32 [s_done], %tmp;
GAM_CNT_BAR:
    bar.sync 0;
    ld.shared.u32 %tmp, [s_done];
    sub.u32 %tmp2, %nsplit, 1;
    setp.ne.u32 %p, %tmp, %tmp2;
    @%p bra GAM_DONE;

    // Last split! Reset counter to 0 for next kernel invocation.
    setp.eq.u32 %p, %r_tid, 0;
    @%p st.global.u32 [%cnt], 0;

    // Warps g = 0..ng-1 compute softmax merge factors in parallel (nsplit <= 16)
    add.u32 %tmp2, %hd, 2;
    mul.lo.u32 %pstride, %nkv, %ng;
    mul.lo.u32 %pstride, %pstride, %tmp2;
    mul.lo.u32 %first_e, %kvh, %ng;
    mul.lo.u32 %first_e, %first_e, %tmp2;

    setp.ge.u32 %p, %warp, %ng;
    @%p bra GAM_M_BAR;
    mov.f32 %m_acc, -1.0e30;
    mov.f32 %l_acc, 0.0;
    setp.lt.u32 %p, %lane, %nsplit;
    @!%p bra GAM_M_SHFL;
    mul.lo.u32 %tmp, %warp, %tmp2;
    add.u32 %tmp, %tmp, %first_e;
    mad.lo.u32 %tmp, %lane, %pstride, %tmp;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;
    ld.global.f32 %m_acc, [%paddr];
    ld.global.f32 %l_acc, [%paddr + 4];
GAM_M_SHFL:
    mov.f32 %best, %m_acc;
    setp.gt.u32 %p2, %nsplit, 8;
    @%p2 shfl.sync.bfly.b32 %other, %best, 8, 31, %mask;
    @%p2 max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 4, 31, %mask; max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 2, 31, %mask; max.f32 %best, %best, %other;
    shfl.sync.bfly.b32 %other, %best, 1, 31, %mask; max.f32 %best, %best, %other;

    sub.f32 %alpha, %m_acc, %best;
    mul.f32 %alpha, %alpha, 1.44269504;
    ex2.approx.f32 %alpha, %alpha;
    @!%p mov.f32 %alpha, 0.0;

    // store s_ma[warp * 16 + lane] for lane < 16
    setp.lt.u32 %p2, %lane, 16;
    @!%p2 bra GAM_M_DEN;
    shl.b32 %tmp3, %warp, 4;
    add.u32 %tmp3, %tmp3, %lane;
    cvt.u64.u32 %sb, %tmp3;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_ma;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %alpha;
GAM_M_DEN:
    mul.f32 %den, %l_acc, %alpha;
    setp.gt.u32 %p2, %nsplit, 8;
    @%p2 shfl.sync.bfly.b32 %other, %den, 8, 31, %mask;
    @%p2 add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 4, 31, %mask; add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 2, 31, %mask; add.f32 %den, %den, %other;
    shfl.sync.bfly.b32 %other, %den, 1, 31, %mask; add.f32 %den, %den, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra GAM_M_BAR;
    rcp.approx.f32 %den, %den;
    cvt.u64.u32 %sb, %warp;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_mden;
    add.u64 %sbase, %sbase, %sb;
    st.shared.f32 [%sbase], %den;
GAM_M_BAR:
    bar.sync 0;

    // All 256 threads reduce ng * hd output floats in parallel!
    mov.u32 %idx, %r_tid;
    cvt.u64.u32 %gbase, %pstride;
    shl.b64 %gbase, %gbase, 2;        // split byte stride
GAM_M_OUT:
    setp.ge.u32 %p, %idx, %qsz;
    @%p bra GAM_DONE;
    div.u32 %g, %idx, %hd;
    rem.u32 %d, %idx, %hd;
    mul.lo.u32 %tmp, %g, %tmp2;
    add.u32 %tmp, %tmp, %first_e;
    add.u32 %tmp, %tmp, %d;
    add.u32 %tmp, %tmp, 2;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %part, %gaddr;

    shl.b32 %tmp3, %g, 4;
    cvt.u64.u32 %sb, %tmp3;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_ma;
    add.u64 %sbase, %sbase, %sb;

    mov.f32 %num, 0.0;
    mov.u32 %t, 0;
GAM_M_SLOOP:
    setp.ge.u32 %p, %t, %nsplit;
    @%p bra GAM_M_WRITE;
    ld.global.f32 %val, [%paddr];
    ld.shared.f32 %alpha, [%sbase];
    fma.rn.f32 %num, %val, %alpha, %num;
    add.u64 %paddr, %paddr, %gbase;
    add.u64 %sbase, %sbase, 4;
    add.u32 %t, %t, 1;
    bra GAM_M_SLOOP;
GAM_M_WRITE:
    cvt.u64.u32 %sb, %g;
    shl.b64 %sb, %sb, 2;
    mov.u64 %sbase, s_mden;
    add.u64 %sbase, %sbase, %sb;
    ld.shared.f32 %den, [%sbase];
    mul.f32 %num, %num, %den;
    mul.lo.u32 %tmp, %kvh, %ng;
    add.u32 %tmp, %tmp, %g;
    mul.lo.u32 %tmp, %tmp, %hd;
    add.u32 %tmp, %tmp, %d;
    cvt.u64.u32 %gaddr, %tmp;
    shl.b64 %gaddr, %gaddr, 2;
    add.u64 %paddr, %out, %gaddr;
    st.global.f32 [%paddr], %num;
    add.u32 %idx, %idx, 256;
    bra GAM_M_OUT;

GAM_DONE:
    ret;
}

// ============================================================================
// Batched SwiGLU across m rows of stride p_stride floats:
//   gu[row][i] = silu(gu[row][i]) * gu[row][i + inter]
// Grid: (inter.div_ceil(1024), m, 1), Block: (256, 1, 1). Assumes inter%4==0.
// ============================================================================
.visible .entry swiglu_batch_f32(
    .param .u64 p_gu,
    .param .u32 p_inter,
    .param .u32 p_stride_elems
)
{
    .reg .u64 %gu, %off, %ag, %au;
    .reg .u32 %inter, %stride, %row, %nv, %idx, %r_off, %r_bid, %r_tid;
    .reg .f32 %g, %ng, %e, %denom, %sig, %res;
    .reg .f32 %g0, %g1, %g2, %g3, %u0, %u1, %u2, %u3;
    .reg .f32 %r0, %r1, %r2, %r3;
    .reg .pred %p;

    ld.param.u64 %gu, [p_gu];
    ld.param.u32 %inter, [p_inter];
    ld.param.u32 %stride, [p_stride_elems];

    mov.u32 %row, %ctaid.y;
    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mul.lo.u32 %r_off, %row, %stride;
    shr.u32 %nv, %inter, 2;
    mad.lo.u32 %idx, %r_bid, 256, %r_tid;
    setp.ge.u32 %p, %idx, %nv;
    @%p bra SWIB_DONE;

    shl.b32 %idx, %idx, 2;
    add.u32 %idx, %idx, %r_off;
    cvt.u64.u32 %off, %idx;
    shl.b64 %off, %off, 2;
    add.u64 %ag, %gu, %off;
    cvt.u64.u32 %off, %inter;
    shl.b64 %off, %off, 2;
    add.u64 %au, %ag, %off;

    ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%ag];
    ld.global.nc.v4.f32 {%u0, %u1, %u2, %u3}, [%au];

    mov.f32 %g, %g0; neg.f32 %ng, %g; mul.f32 %ng, %ng, 1.44269504; ex2.approx.f32 %e, %ng; add.f32 %denom, %e, 1.0; rcp.approx.f32 %sig, %denom; mul.f32 %res, %g, %sig; mul.f32 %r0, %res, %u0;
    mov.f32 %g, %g1; neg.f32 %ng, %g; mul.f32 %ng, %ng, 1.44269504; ex2.approx.f32 %e, %ng; add.f32 %denom, %e, 1.0; rcp.approx.f32 %sig, %denom; mul.f32 %res, %g, %sig; mul.f32 %r1, %res, %u1;
    mov.f32 %g, %g2; neg.f32 %ng, %g; mul.f32 %ng, %ng, 1.44269504; ex2.approx.f32 %e, %ng; add.f32 %denom, %e, 1.0; rcp.approx.f32 %sig, %denom; mul.f32 %res, %g, %sig; mul.f32 %r2, %res, %u2;
    mov.f32 %g, %g3; neg.f32 %ng, %g; mul.f32 %ng, %ng, 1.44269504; ex2.approx.f32 %e, %ng; add.f32 %denom, %e, 1.0; rcp.approx.f32 %sig, %denom; mul.f32 %res, %g, %sig; mul.f32 %r3, %res, %u3;

    st.global.v4.f32 [%ag], {%r0, %r1, %r2, %r3};
SWIB_DONE:
    ret;
}

// ============================================================================
// Persistent SMEM-cached (optional RMSNorm) + Q4_FWB warp-packed depth-3 GEMV:
// Launches grid=(80,1,1), block=(256,1,1) (or 128) with shared_mem=cols*4 B.
// - Each block computes rmsnorm(x)*wn (if p_wn!=0) or stages x (if p_wn==0)
//   into dynamic shared memory s_x[] ONCE per block (not per 16 rows!).
// - Warps then iterate wg = (bid*nwarps+warp) += total_warps streaming
//   weights continuously while reading s_x from shared memory (zero x DRAM/L2).
// ============================================================================
.visible .entry rmsnorm_gemv_q4_fwb_mrp_d1_persist(
    .param .u64 p_y,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_wn,
    .param .u32 p_rows,
    .param .u32 p_n_super,
    .param .u64 p_res,
    .param .f32 p_eps
)
{
    .shared .f32 rn_smem[8];
    .shared .align 16 .f32 s_x[2560];

    .reg .u64 %w, %x, %wn, %a0, %saddr, %t64, %rs64, %res_p, %ax;
    .reg .u32 %r_bid, %r_tid, %warp, %lane, %nwarps, %total_warps, %wg, %total_wg;
    .reg .u32 %rows, %n_super, %s, %n, %nv4, %j, %sx_base, %saddr32, %off32;
    .reg .u32 %row0, %row_s, %pk0, %pk1, %pk2, %pk3, %pk0n, %pk1n, %pk2n, %pk3n, %pk0nn, %pk1nn, %pk2nn, %pk3nn;
    .reg .u32 %pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn;
    .reg .u32 %q, %sb, %mask, %nt, %sx_off, %r_off;
    .reg .b16 %sh0, %sh1, %sh2, %sh3;
    .reg .f32 %eps, %sum, %other, %inv, %fn, %a, %b, %c, %d, %w0, %w1, %w2, %w3;
    .reg .f32 %scal, %sc0, %sc1, %sc2, %sc3, %acc0, %acc1, %acc2, %acc3;
    .reg .f32 %blk, %fq, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7;
    .reg .pred %p, %ps, %pv0, %pv1, %pv2, %pv3, %pn, %pns, %has_wn;

    ld.param.u64 %x, [p_x];
    ld.param.u64 %wn, [p_wn];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %n_super, [p_n_super];

    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %nt, %ntid.x;
    shr.u32 %nwarps, %nt, 5;
    shr.u32 %warp, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    mov.u32 %mask, 0xffffffff;

    mov.u32 %sx_base, s_x;
    shl.b32 %n, %n_super, 8;
    shr.u32 %nv4, %n, 2;

    setp.ne.u64 %has_wn, %wn, 0;
    @!%has_wn bra P_STAGE_PLAIN;

    // ---- Phase 1A: RMSNorm x * wn -> s_x (bit-identical to rmsnorm_f32) ----
    ld.param.f32 %eps, [p_eps];
    mov.u32 %j, %r_tid;
    mov.f32 %sum, 0.0;
P_RN_SUM:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra P_RN_RED;
    cvt.u64.u32 %t64, %j;
    shl.b64 %t64, %t64, 4;
    add.u64 %ax, %x, %t64;
    ld.global.nc.v4.f32 {%a, %b, %c, %d}, [%ax];
    shl.b32 %off32, %j, 4;
    add.u32 %saddr32, %sx_base, %off32;
    st.shared.v4.f32 [%saddr32], {%a, %b, %c, %d};
    fma.rn.f32 %sum, %a, %a, %sum;
    fma.rn.f32 %sum, %b, %b, %sum;
    fma.rn.f32 %sum, %c, %c, %sum;
    fma.rn.f32 %sum, %d, %d, %sum;
    add.u32 %j, %j, %nt;
    bra P_RN_SUM;

P_RN_RED:
    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask; add.f32 %sum, %sum, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra P_RN_WAIT;
    mov.u32 %saddr32, rn_smem;
    shl.b32 %off32, %warp, 2;
    add.u32 %saddr32, %saddr32, %off32;
    st.shared.f32 [%saddr32], %sum;
P_RN_WAIT:
    bar.sync 0;
    setp.lt.u32 %p, %r_tid, 32;
    @!%p bra P_RN_BAR2;
    mov.f32 %sum, 0.0;
    setp.lt.u32 %p, %r_tid, %nwarps;
    @!%p bra P_RN_W0;
    mov.u32 %saddr32, rn_smem;
    shl.b32 %off32, %r_tid, 2;
    add.u32 %saddr32, %saddr32, %off32;
    ld.shared.f32 %sum, [%saddr32];
P_RN_W0:
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask; add.f32 %sum, %sum, %other;
    setp.eq.u32 %p, %r_tid, 0;
    @!%p bra P_RN_BAR2;
    cvt.rn.f32.u32 %fn, %n;
    div.rn.f32 %inv, %sum, %fn;
    add.f32 %inv, %inv, %eps;
    rsqrt.approx.f32 %inv, %inv;
    st.shared.f32 [rn_smem], %inv;
P_RN_BAR2:
    bar.sync 0;
    ld.shared.f32 %inv, [rn_smem];

    mov.u32 %j, %r_tid;
P_RN_NORM:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra P_READY;
    shl.b32 %off32, %j, 4;
    add.u32 %saddr32, %sx_base, %off32;
    ld.shared.v4.f32 {%a, %b, %c, %d}, [%saddr32];
    cvt.u64.u32 %t64, %off32;
    add.u64 %ax, %wn, %t64;
    ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%ax];
    mul.f32 %a, %a, %inv; mul.f32 %a, %a, %w0;
    mul.f32 %b, %b, %inv; mul.f32 %b, %b, %w1;
    mul.f32 %c, %c, %inv; mul.f32 %c, %c, %w2;
    mul.f32 %d, %d, %inv; mul.f32 %d, %d, %w3;
    st.shared.v4.f32 [%saddr32], {%a, %b, %c, %d};
    add.u32 %j, %j, %nt;
    bra P_RN_NORM;

P_STAGE_PLAIN:
    mov.u32 %j, %r_tid;
P_PLAIN_L:
    setp.ge.u32 %p, %j, %nv4;
    @%p bra P_READY;
    cvt.u64.u32 %t64, %j;
    shl.b64 %t64, %t64, 4;
    add.u64 %ax, %x, %t64;
    ld.global.nc.v4.f32 {%a, %b, %c, %d}, [%ax];
    shl.b32 %off32, %j, 4;
    add.u32 %saddr32, %sx_base, %off32;
    st.shared.v4.f32 [%saddr32], {%a, %b, %c, %d};
    add.u32 %j, %j, %nt;
    bra P_PLAIN_L;

P_READY:
    bar.sync 0;

    // ---- Phase 2: Persistent grid-strided Q4_FWB warp GEMV reading s_x[] ----
    ld.param.u64 %w, [p_w];
    mov.u32 %j, %nctaid.x;
    mul.lo.u32 %total_warps, %j, %nwarps;
    add.u32 %total_wg, %rows, 3;
    shr.u32 %total_wg, %total_wg, 2;
    mad.lo.u32 %wg, %r_bid, %nwarps, %warp;
    // group stride = n_pairs * 1152, n_pairs = ceil(n_super/2) (pair-packed)
    add.u32 %off32, %n_super, 1;
    shr.u32 %off32, %off32, 1;
    mul.wide.u32 %rs64, %off32, 1152;

    // Lane invariants for s_x and weight/scale offsets
    shr.u32 %sb, %lane, 2;
    and.b32 %r_off, %lane, 7;
    shl.b32 %r_off, %r_off, 1;
    shr.u32 %q, %lane, 3;
    mad.lo.u32 %q, %q, 16, 512;
    add.u32 %r_off, %q, %r_off;         // scale byte offset in superblock

P_WG_LOOP:
    setp.ge.u32 %p, %wg, %total_wg;
    @%p bra P_DONE;
    shl.b32 %row0, %wg, 2;

    cvt.u64.u32 %t64, %wg;
    mul.lo.u64 %t64, %t64, %rs64;
    add.u64 %ax, %w, %t64;              // row-group weight base

    setp.lt.u32 %pv0, %row0, %rows;
    add.u32 %off32, %row0, 1; setp.lt.u32 %pv1, %off32, %rows;
    add.u32 %off32, %row0, 2; setp.lt.u32 %pv2, %off32, %rows;
    add.u32 %off32, %row0, 3; setp.lt.u32 %pv3, %off32, %rows;

    shr.u32 %row_s, %lane, 3;
    add.u32 %row_s, %row_s, %row0;
    setp.lt.u32 %ps, %row_s, %rows;

    cvt.u64.u32 %t64, %r_off;
    add.u64 %saddr, %ax, %t64;

    cvt.u64.u32 %t64, %lane;
    shl.b64 %t64, %t64, 4;
    add.u64 %a0, %ax, %t64;

    shl.b32 %q, %lane, 5;
    add.u32 %sx_off, %sx_base, %q;

    mov.u32 %s, 0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;

    mov.b16 %sh0, 0;
    setp.lt.u32 %pn, %s, %n_super;
    and.pred %pns, %pn, %ps;
    @%pn ld.global.cs.v4.u32 {%pk0, %pk1, %pk2, %pk3}, [%a0];
    @%pns ld.global.cs.b16 %sh0, [%saddr + 512];

    add.u32 %off32, %s, 1;
    setp.lt.u32 %pn, %off32, %n_super;
    and.pred %pns, %pn, %ps;
    mov.b16 %sh1, 0;
    @%pn ld.global.cs.v4.u32 {%pk0n, %pk1n, %pk2n, %pk3n}, [%a0 + 512];
    @%pns ld.global.cs.b16 %sh1, [%saddr + 576];

    add.u32 %off32, %s, 2;
    setp.lt.u32 %pn, %off32, %n_super;
    and.pred %pns, %pn, %ps;
    mov.b16 %sh2, 0;
    @%pn ld.global.cs.v4.u32 {%pk0nn, %pk1nn, %pk2nn, %pk3nn}, [%a0 + 1152];
    @%pns ld.global.cs.b16 %sh2, [%saddr + 1664];

P_S_LOOP:
    setp.ge.u32 %p, %s, %n_super;
    @%p bra P_REDUCE;

    add.u32 %off32, %s, 3;
    setp.lt.u32 %pn, %off32, %n_super;
    and.pred %pns, %pn, %ps;
    mov.b16 %sh3, 0;
    // pair-packed fixups for t = s+3: packed = a0+1728 - (t&1)*64,
    // scale = saddr+2240 - (t&1)*512 (%ax is dead here -> scratch)
    and.b32 %off32, %off32, 1;
    shl.b32 %q, %off32, 6;
    cvt.u64.u32 %t64, %q;
    add.u64 %ax, %a0, 1728;
    sub.u64 %ax, %ax, %t64;
    @%pn ld.global.cs.v4.u32 {%pk0nnn, %pk1nnn, %pk2nnn, %pk3nnn}, [%ax];
    shl.b32 %q, %off32, 9;
    cvt.u64.u32 %t64, %q;
    add.u64 %ax, %saddr, 2240;
    sub.u64 %ax, %ax, %t64;
    @%pns ld.global.cs.b16 %sh3, [%ax];

    ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sx_off];
    ld.shared.v4.f32 {%x4, %x5, %x6, %x7}, [%sx_off + 16];

    add.f32 %scal, %x0, %x1;
    add.f32 %blk, %x2, %x3;
    add.f32 %fq, %x4, %x5;
    add.f32 %other, %x6, %x7;
    add.f32 %scal, %scal, %blk;
    add.f32 %fq, %fq, %other;
    add.f32 %scal, %scal, %fq;
    mul.f32 %other, %scal, -8.0;

    cvt.f32.f16 %scal, %sh0;
    shfl.sync.idx.b32 %sc0, %scal, %sb, 31, %mask;
    add.u32 %q, %sb, 8;
    shfl.sync.idx.b32 %sc1, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 16;
    shfl.sync.idx.b32 %sc2, %scal, %q, 31, %mask;
    add.u32 %q, %sb, 24;
    shfl.sync.idx.b32 %sc3, %scal, %q, 31, %mask;

    @!%pv0 bra P_R1;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk0, 0, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk0, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk0, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk0, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk0, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk0, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk0, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk0, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc0, %fq, %sc0, %acc0;
P_R1:
    @!%pv1 bra P_R2;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk1, 0, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk1, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk1, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk1, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk1, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk1, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk1, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk1, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc1, %fq, %sc1, %acc1;
P_R2:
    @!%pv2 bra P_R3;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk2, 0, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk2, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk2, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk2, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk2, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk2, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk2, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk2, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc2, %fq, %sc2, %acc2;
P_R3:
    @!%pv3 bra P_NEXT_S;
    mov.f32 %blk, 0.0;
    bfe.u32 %q, %pk3, 0, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x0, %blk;
    bfe.u32 %q, %pk3, 4, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x1, %blk;
    bfe.u32 %q, %pk3, 8, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x2, %blk;
    bfe.u32 %q, %pk3, 12, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x3, %blk;
    bfe.u32 %q, %pk3, 16, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x4, %blk;
    bfe.u32 %q, %pk3, 20, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x5, %blk;
    bfe.u32 %q, %pk3, 24, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x6, %blk;
    bfe.u32 %q, %pk3, 28, 4; cvt.rn.f32.u32 %fq, %q; fma.rn.f32 %blk, %fq, %x7, %blk;
    add.f32 %fq, %blk, %other;
    fma.rn.f32 %acc3, %fq, %sc3, %acc3;
P_NEXT_S:
    add.u64 %a0, %a0, 576;
    add.u64 %saddr, %saddr, 576;
    add.u32 %sx_off, %sx_off, 1024;
    add.u32 %s, %s, 1;
    mov.u32 %pk0, %pk0n; mov.u32 %pk1, %pk1n; mov.u32 %pk2, %pk2n; mov.u32 %pk3, %pk3n;
    mov.u32 %pk0n, %pk0nn; mov.u32 %pk1n, %pk1nn; mov.u32 %pk2n, %pk2nn; mov.u32 %pk3n, %pk3nn;
    mov.u32 %pk0nn, %pk0nnn; mov.u32 %pk1nn, %pk1nnn; mov.u32 %pk2nn, %pk2nnn; mov.u32 %pk3nn, %pk3nnn;
    mov.b16 %sh0, %sh1;
    mov.b16 %sh1, %sh2;
    mov.b16 %sh2, %sh3;
    bra P_S_LOOP;

P_REDUCE:
    shfl.sync.bfly.b32 %other, %acc0, 16, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 8, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 4, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 2, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc0, 1, 31, %mask; add.f32 %acc0, %acc0, %other;
    shfl.sync.bfly.b32 %other, %acc1, 16, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 8, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 4, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 2, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc1, 1, 31, %mask; add.f32 %acc1, %acc1, %other;
    shfl.sync.bfly.b32 %other, %acc2, 16, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 8, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 4, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 2, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc2, 1, 31, %mask; add.f32 %acc2, %acc2, %other;
    shfl.sync.bfly.b32 %other, %acc3, 16, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 8, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 4, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 2, 31, %mask; add.f32 %acc3, %acc3, %other;
    shfl.sync.bfly.b32 %other, %acc3, 1, 31, %mask; add.f32 %acc3, %acc3, %other;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra P_NEXT_WG;
    ld.param.u64 %a0, [p_y];
    ld.param.u64 %res_p, [p_res];
    cvt.u64.u32 %t64, %row0;
    shl.b64 %t64, %t64, 2;
    add.u64 %a0, %a0, %t64;
    setp.ne.u64 %pn, %res_p, 0;
    @%pn add.u64 %res_p, %res_p, %t64;

    @!%pv0 bra P_W1;
    @%pn ld.global.f32 %blk, [%res_p];
    @%pn add.f32 %acc0, %acc0, %blk;
    st.global.f32 [%a0], %acc0;
P_W1:
    @!%pv1 bra P_W2;
    @%pn ld.global.f32 %blk, [%res_p + 4];
    @%pn add.f32 %acc1, %acc1, %blk;
    st.global.f32 [%a0 + 4], %acc1;
P_W2:
    @!%pv2 bra P_W3;
    @%pn ld.global.f32 %blk, [%res_p + 8];
    @%pn add.f32 %acc2, %acc2, %blk;
    st.global.f32 [%a0 + 8], %acc2;
P_W3:
    @!%pv3 bra P_NEXT_WG;
    @%pn ld.global.f32 %blk, [%res_p + 12];
    @%pn add.f32 %acc3, %acc3, %blk;
    st.global.f32 [%a0 + 12], %acc3;

P_NEXT_WG:
    add.u32 %wg, %wg, %total_warps;
    bra P_WG_LOOP;
P_DONE:
    ret;
}

// ============================================================================
// Batched QK-RMSNorm + Neox RoPE + FP16 KV Cache Write for Prefill Chunks:
// Replaces m sequential qk_rope_kv_f16 launches per layer with 1 launch.
// Grid: (nq + nkv, m, 1), Block: (hd / 2, 1, 1)
// iop_arr[row] (8 bytes each: pos, seq_len) is row-indexed by %ctaid.y.
// q/k stride = (nq + 2*nkv)*hd floats (s_qkv), q/k/v start at offsets in qkv.
// ============================================================================
.visible .entry qk_rope_kv_batch_f16(
    .param .u64 p_qkv,
    .param .u64 p_qw,
    .param .u64 p_kw,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_iop_arr,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_max_seq,
    .param .f32 p_theta,
    .param .f32 p_eps
)
{
    .shared .f32 smem[8];
    .shared .f32 sinv;
    .reg .u64 %qkv, %qw, %kw, %kc, %vc, %iop_arr, %base, %w;
    .reg .u64 %a0, %a1, %aw0, %aw1, %av0, %av1, %sbase, %off, %tmp64;
    .reg .u64 %dst0, %dst1;
    .reg .u32 %bid, %row, %r_tid, %nq, %nkv, %hd, %half, %pos, %hidx, %lane, %warp, %nwarps, %mask;
    .reg .u32 %g0, %g1, %tmp, %mseq, %u0, %u1, %sqkv, %qdim, %kvdim, %r_base;
    .reg .f32 %theta, %eps, %sum, %other, %inv, %wt0, %wt1, %v0, %v1, %val;
    .reg .f32 %ftid, %fhd, %fpos, %exp, %lgt, %freq, %angle, %c, %s, %y0, %y1;
    .reg .f32 %vv0, %vv1;
    .reg .b16 %hk0, %hk1, %hv0, %hv1;
    .reg .pred %pis_q, %p;

    ld.param.u64 %qkv, [p_qkv];
    ld.param.u64 %qw, [p_qw];
    ld.param.u64 %kw, [p_kw];
    ld.param.u64 %kc, [p_kc];
    ld.param.u64 %vc, [p_vc];
    ld.param.u64 %iop_arr, [p_iop_arr];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %mseq, [p_max_seq];
    ld.param.f32 %theta, [p_theta];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %row, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %mask, 0xffffffff;

    cvt.u64.u32 %off, %row;
    shl.b64 %off, %off, 3;
    add.u64 %off, %iop_arr, %off;
    ld.global.nc.u32 %pos, [%off];
    setp.ge.u32 %p, %pos, %mseq;
    @%p bra FQKB_DONE;
    shr.u32 %half, %hd, 1;

    mul.lo.u32 %qdim, %nq, %hd;
    mul.lo.u32 %kvdim, %nkv, %hd;
    add.u32 %sqkv, %qdim, %kvdim;
    add.u32 %sqkv, %sqkv, %kvdim;
    mul.lo.u32 %r_base, %row, %sqkv;

    setp.lt.u32 %pis_q, %bid, %nq;
    @%pis_q bra FQKB_Q;
    sub.u32 %hidx, %bid, %nq;
    add.u32 %tmp, %r_base, %qdim;
    cvt.u64.u32 %off, %tmp;
    shl.b64 %off, %off, 2;
    add.u64 %base, %qkv, %off;
    mov.u64 %w, %kw;
    bra FQKB_SEL;
FQKB_Q:
    mov.u32 %hidx, %bid;
    cvt.u64.u32 %off, %r_base;
    shl.b64 %off, %off, 2;
    add.u64 %base, %qkv, %off;
    mov.u64 %w, %qw;
FQKB_SEL:

    mul.lo.u32 %tmp, %hidx, %hd;
    add.u32 %g0, %tmp, %r_tid;
    add.u32 %g1, %g0, %half;
    cvt.u64.u32 %off, %g0;
    shl.b64 %off, %off, 2;
    add.u64 %a0, %base, %off;
    cvt.u64.u32 %off, %g1;
    shl.b64 %off, %off, 2;
    add.u64 %a1, %base, %off;

    ld.global.f32 %v0, [%a0];
    ld.global.f32 %v1, [%a1];
    mov.f32 %sum, 0.0;
    fma.rn.f32 %sum, %v0, %v0, %sum;
    fma.rn.f32 %sum, %v1, %v1, %sum;

    shfl.sync.bfly.b32 %other, %sum, 16, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 8, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 4, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 2, 31, %mask; add.f32 %sum, %sum, %other;
    shfl.sync.bfly.b32 %other, %sum, 1, 31, %mask; add.f32 %sum, %sum, %other;

    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    shr.u32 %nwarps, %half, 5;
    setp.eq.u32 %p, %lane, 0;
    @!%p bra FQKB_WSKIP;
    cvt.u64.u32 %off, %warp;
    shl.b64 %off, %off, 2;
    mov.u64 %sbase, smem;
    add.u64 %sbase, %sbase, %off;
    st.shared.f32 [%sbase], %sum;
FQKB_WSKIP:
    bar.sync 0;

    setp.ne.u32 %p, %r_tid, 0;
    @%p bra FQKB_BSKIP;
    mov.f32 %sum, 0.0;
    mov.u32 %tmp, 0;
FQKB_SLOOP:
    setp.ge.u32 %p, %tmp, %nwarps;
    @%p bra FQKB_SDONE;
    cvt.u64.u32 %off, %tmp;
    shl.b64 %off, %off, 2;
    mov.u64 %sbase, smem;
    add.u64 %sbase, %sbase, %off;
    ld.shared.f32 %val, [%sbase];
    add.f32 %sum, %sum, %val;
    add.u32 %tmp, %tmp, 1;
    bra FQKB_SLOOP;
FQKB_SDONE:
    cvt.rn.f32.u32 %fhd, %hd;
    div.rn.f32 %inv, %sum, %fhd;
    add.f32 %inv, %inv, %eps;
    rsqrt.approx.f32 %inv, %inv;
    st.shared.f32 [sinv], %inv;
FQKB_BSKIP:
    bar.sync 0;
    ld.shared.f32 %inv, [sinv];

    cvt.u64.u32 %off, %r_tid;
    shl.b64 %off, %off, 2;
    add.u64 %aw0, %w, %off;
    cvt.u64.u32 %tmp64, %half;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %aw1, %aw0, %tmp64;
    ld.global.nc.f32 %wt0, [%aw0];
    ld.global.nc.f32 %wt1, [%aw1];
    mul.f32 %v0, %v0, %inv;
    mul.f32 %v0, %v0, %wt0;
    mul.f32 %v1, %v1, %inv;
    mul.f32 %v1, %v1, %wt1;

    cvt.rn.f32.u32 %ftid, %r_tid;
    cvt.rn.f32.u32 %fhd, %hd;
    rcp.approx.f32 %fhd, %fhd;
    mul.f32 %fhd, %fhd, -2.0;
    mul.f32 %exp, %ftid, %fhd;
    lg2.approx.f32 %lgt, %theta;
    mul.f32 %exp, %exp, %lgt;
    ex2.approx.f32 %freq, %exp;
    cvt.rn.f32.u32 %fpos, %pos;
    mul.f32 %angle, %fpos, %freq;
    cos.approx.f32 %c, %angle;
    sin.approx.f32 %s, %angle;

    neg.f32 %val, %s;
    mul.f32 %y0, %v0, %c;
    fma.rn.f32 %y0, %v1, %val, %y0;
    mul.f32 %y1, %v0, %s;
    fma.rn.f32 %y1, %v1, %c, %y1;

    st.global.cs.f32 [%a0], %y0;
    st.global.cs.f32 [%a1], %y1;

    @%pis_q bra FQKB_DONE;

    add.u32 %tmp, %r_base, %qdim;
    add.u32 %tmp, %tmp, %kvdim;
    add.u32 %tmp, %tmp, %g0;
    cvt.u64.u32 %off, %tmp;
    shl.b64 %off, %off, 2;
    add.u64 %av0, %qkv, %off;
    cvt.u64.u32 %tmp64, %half;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %av1, %av0, %tmp64;
    ld.global.f32 %vv0, [%av0];
    ld.global.f32 %vv1, [%av1];

    cvt.rn.f16.f32 %hk0, %y0;
    cvt.rn.f16.f32 %hk1, %y1;
    cvt.rn.f16.f32 %hv0, %vv0;
    cvt.rn.f16.f32 %hv1, %vv1;

    mul.lo.u32 %tmp, %hidx, %mseq;
    add.u32 %tmp, %tmp, %pos;
    mul.lo.u32 %tmp, %tmp, %hd;
    add.u32 %tmp, %tmp, %r_tid;
    cvt.u64.u32 %off, %tmp;
    shl.b64 %off, %off, 1;
    add.u64 %dst0, %kc, %off;
    cvt.u64.u32 %tmp64, %half;
    shl.b64 %tmp64, %tmp64, 1;
    add.u64 %dst1, %dst0, %tmp64;
    st.global.u16 [%dst0], %hk0;
    st.global.u16 [%dst1], %hk1;

    add.u64 %dst0, %vc, %off;
    add.u64 %dst1, %dst0, %tmp64;
    st.global.u16 [%dst0], %hv0;
    st.global.u16 [%dst1], %hv1;

FQKB_DONE:
    ret;
}
"#
    );
    for m in [4usize, 8, 16] {
        s.push_str(&gemm_mrp_batch_ptx(m));
    }
    s
}

/// Full PTX source: base kernels + batched-prefill extras.
pub fn all_ptx() -> String {
    let mut s = String::with_capacity(PTX_KERNELS.len() + 320 * 1024);
    s.push_str(PTX_KERNELS);
    s.push_str(&extra_ptx());
    s
}

