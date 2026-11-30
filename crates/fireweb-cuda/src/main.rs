mod cuda;
mod dequant;
mod loader;
mod model;
mod ptx;
mod quant;
mod run;

use std::os::raw::c_void;
use std::time::Instant;

use cuda::{CudaContext, CudaEvent};
use model::{Kernels, TransformerConfig, TransformerEngine};
use quant::{
    dequantize_q4_0, dequantize_q4_fwb, dequantize_q8_0, f16_to_f32 as quant_f16_to_f32,
    f32_slice_to_f16_bytes, quantize_q4_0, quantize_q4_fwb, quantize_q8_0, Q4_0_BYTES,
    Q4_FWB_BYTES, Q8_0_BYTES,
};

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
}

/// f32 -> f16 bits (round-to-nearest-even, flush subnormals to zero).
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x007f_ffff;
    if exp <= 0 {
        return sign; // flush subnormal/zero
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    // round-to-nearest-even on the 13 dropped mantissa bits
    let mut m = man >> 13;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            return sign | (((exp + 1) as u16) << 10);
        }
    }
    sign | ((exp as u16) << 10) | (m as u16)
}

/// f16 bits -> f32 (exact).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = ((h & 0x3ff) as u32) << 13;
    let bits = if exp == 0 {
        sign | man // subnormal or zero
    } else if exp == 31 {
        sign | 0x7f80_0000 | man
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | man
    };
    f32::from_bits(bits)
}

fn verify_kernels(ctx: &CudaContext, kernels: &Kernels<'_>) -> Result<(), String> {
    let stream = ctx.create_stream()?;

    // 1. RMSNorm verification
    {
        let n = 4096usize;
        let x: Vec<f32> = (0..n).map(|i| ((i % 97) as f32 - 48.0) * 0.03).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
        let eps = 1e-5f32;
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (n as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        let cpu_out: Vec<f32> = x.iter().zip(w.iter()).map(|(&a, &b)| a * inv_rms * b).collect();

        let d_x = ctx.upload_f32(&x)?;
        let d_w = ctx.upload_f32(&w)?;
        let d_out = ctx.alloc_f32(n)?;
        kernels.rmsnorm(&stream, d_out.ptr, d_x.ptr, d_w.ptr, n as u32, eps)?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(n)?;
        let err = max_abs_err(&cpu_out, &gpu_out);
        assert!(err < 1e-4, "RMSNorm max_err={err}");
        println!("  [PASS] rmsnorm_f32          max_abs_err = {err:.2e}");
    }

    // 2. RoPE verification
    {
        let nq = 8usize;
        let nk = 2usize;
        let hd = 128usize;
        let pos = 17u32;
        let theta = 10000.0f32;
        let mut q: Vec<f32> = (0..nq * hd).map(|i| ((i % 31) as f32 - 15.0) * 0.1).collect();
        let mut k: Vec<f32> = (0..nk * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();

        let d_q = ctx.upload_f32(&q)?;
        let d_k = ctx.upload_f32(&k)?;
        let iop_bytes = (pos as u64 | ((pos as u64) << 32)).to_le_bytes();
        let d_iop = ctx.upload_bytes(&iop_bytes)?;
        kernels.rope(&stream, d_q.ptr, d_k.ptr, nq as u32, nk as u32, hd as u32, d_iop.ptr, theta)?;
        stream.sync()?;

        let apply_cpu = |buf: &mut [f32], heads: usize| {
            let half = hd / 2;
            for h in 0..heads {
                for i in 0..half {
                    let freq = theta.powf(-2.0 * (i as f32) / (hd as f32));
                    let angle = (pos as f32) * freq;
                    let (s, c) = angle.sin_cos();
                    let x0 = buf[h * hd + i];
                    let x1 = buf[h * hd + i + half];
                    buf[h * hd + i] = x0 * c - x1 * s;
                    buf[h * hd + i + half] = x0 * s + x1 * c;
                }
            }
        };
        apply_cpu(&mut q, nq);
        apply_cpu(&mut k, nk);

        let gpu_q = d_q.download_f32(nq * hd)?;
        let gpu_k = d_k.download_f32(nk * hd)?;
        let err = max_abs_err(&q, &gpu_q).max(max_abs_err(&k, &gpu_k));
        assert!(err < 1e-4, "RoPE max_err={err}");
        println!("  [PASS] rope_f32             max_abs_err = {err:.2e}");
    }

    // 3. SwiGLU verification
    {
        let n = 11008usize;
        let gate: Vec<f32> = (0..n).map(|i| ((i % 41) as f32 - 20.0) * 0.15).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i % 37) as f32 - 18.0) * 0.1).collect();
        let cpu_out: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();

        let d_gate = ctx.upload_f32(&gate)?;
        let d_up = ctx.upload_f32(&up)?;
        let d_out = ctx.alloc_f32(n)?;
        kernels.swiglu(&stream, d_out.ptr, d_gate.ptr, d_up.ptr, n as u32)?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(n)?;
        let err = max_abs_err(&cpu_out, &gpu_out);
        assert!(err < 1e-4, "SwiGLU max_err={err}");
        println!("  [PASS] swiglu_f32           max_abs_err = {err:.2e}");
    }

    // 4. Q4_0 GEMV verification
    {
        let rows = 256usize;
        let cols = 1024usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7 + 3) % 101) as f32 * 0.01 - 0.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i * 13) % 53) as f32 * 0.02 - 0.5).collect();
        let w_q4 = quantize_q4_0(&w_f32);
        let w_deq = dequantize_q4_0(&w_q4, rows * cols);

        let mut cpu_y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum += w_deq[r * cols + c] * x[c];
            }
            cpu_y[r] = sum;
        }

        let d_w = ctx.upload_bytes(&w_q4)?;
        let d_x = ctx.upload_f32(&x)?;
        let d_y = ctx.alloc_f32(rows)?;
        kernels.gemv_q4_0(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows as u32, cols as u32)?;
        stream.sync()?;
        let gpu_y = d_y.download_f32(rows)?;
        let err = max_abs_err(&cpu_y, &gpu_y);
        assert!(err < 1e-3, "Q4_0 GEMV max_err={err}");
        println!("  [PASS] quant_gemv_q4_0      max_abs_err = {err:.2e}");
    }

    // 4b. FireWeb (.fwb) Coalesced Q4 GEMV verification (v1 + v2, incl. n_super%4 tail)
    for &cols in &[1024usize, 2560usize] {
        let rows = 256usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7 + 3) % 101) as f32 * 0.01 - 0.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i * 13) % 53) as f32 * 0.02 - 0.5).collect();
        let w_fwb = quantize_q4_fwb(&w_f32);
        let w_deq = dequantize_q4_fwb(&w_fwb, rows * cols);

        let mut cpu_y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum += w_deq[r * cols + c] * x[c];
            }
            cpu_y[r] = sum;
        }

        let d_w = ctx.upload_bytes(&w_fwb)?;
        let d_x = ctx.upload_f32(&x)?;
        let d_y = ctx.alloc_f32(rows)?;
        let d_y2 = ctx.alloc_f32(rows)?;
        kernels.gemv_q4_fwb(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows as u32, cols as u32)?;
        kernels.gemv_q4_fwb_mr(&stream, d_y2.ptr, d_w.ptr, d_x.ptr, rows as u32, cols as u32)?;
        stream.sync()?;
        let gpu_y = d_y.download_f32(rows)?;
        let gpu_y2 = d_y2.download_f32(rows)?;
        let err = max_abs_err(&cpu_y, &gpu_y);
        assert!(err < 1e-3, "Q4_FWB GEMV v1 max_err={err} cols={cols}");
        let err2 = max_abs_err(&cpu_y, &gpu_y2);
        assert!(err2 < 1e-3, "Q4_FWB GEMV v2 max_err={err2} cols={cols}");
        println!("  [PASS] quant_gemv_q4_fwb    cols={cols:<5} v1={err:.2e} v2={err2:.2e}");
    }

    // 5. Q8_0 GEMV verification
    {
        let rows = 256usize;
        let cols = 1024usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 11 + 5) % 89) as f32 * 0.01 - 0.44)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i * 17) % 47) as f32 * 0.02 - 0.45).collect();
        let w_q8 = quantize_q8_0(&w_f32);
        let w_deq = dequantize_q8_0(&w_q8, rows * cols);

        let mut cpu_y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum += w_deq[r * cols + c] * x[c];
            }
            cpu_y[r] = sum;
        }

        let d_w = ctx.upload_bytes(&w_q8)?;
        let d_x = ctx.upload_f32(&x)?;
        let d_y = ctx.alloc_f32(rows)?;
        kernels.gemv_q8_0(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows as u32, cols as u32)?;
        stream.sync()?;
        let gpu_y = d_y.download_f32(rows)?;
        let err = max_abs_err(&cpu_y, &gpu_y);
        assert!(err < 1e-3, "Q8_0 GEMV max_err={err}");
        println!("  [PASS] quant_gemv_q8_0      max_abs_err = {err:.2e}");
    }

    // 5b. KV cache write verification (f16 store at iop pos)
    {
        let nkv = 2usize;
        let hd = 64usize;
        let max_seq = 128usize;
        let pos = 37u32;
        let k: Vec<f32> = (0..nkv * hd).map(|i| ((i % 17) as f32 - 8.0) * 0.11).collect();
        let v: Vec<f32> = (0..nkv * hd).map(|i| ((i % 13) as f32 - 6.0) * 0.09).collect();
        let d_k = ctx.upload_f32(&k)?;
        let d_v = ctx.upload_f32(&v)?;
        let d_kc = ctx.alloc_bytes(nkv * max_seq * hd * 2)?;
        let d_vc = ctx.alloc_bytes(nkv * max_seq * hd * 2)?;
        d_kc.zero()?;
        d_vc.zero()?;
        let iop_bytes = (pos as u64 | (40u64 << 32)).to_le_bytes();
        let d_iop = ctx.upload_bytes(&iop_bytes)?;
        kernels.kv_cache_write(
            &stream, d_kc.ptr, d_vc.ptr, d_k.ptr, d_v.ptr,
            nkv as u32, max_seq as u32, hd as u32, d_iop.ptr,
        )?;
        stream.sync()?;
        let words = d_kc.download_u32(nkv * max_seq * hd / 2)?;
        let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut err = 0.0f32;
        for h in 0..nkv {
            for d in 0..hd {
                let e = ((h * max_seq + pos as usize) * hd + d) * 2;
                let got = f16_to_f32(u16::from_le_bytes([raw[e], raw[e + 1]]));
                let want = f16_to_f32(f32_to_f16(k[h * hd + d]));
                err = err.max((got - want).abs());
                // ensure nothing written elsewhere: spot-check pos-1 slot is zero
                if pos > 0 {
                    let e0 = ((h * max_seq + (pos as usize - 1)) * hd + d) * 2;
                    assert_eq!(&raw[e0..e0 + 2], &[0, 0], "KV write touched wrong slot");
                }
            }
        }
        assert!(err < 1e-6, "KV write max_err={err}");
        println!("  [PASS] kv_cache_write_f16  max_abs_err = {err:.2e}");
    }

    // 5c. argmax_f32 verification: max at high index + penalty + ban
    {
        let n = 151936usize;
        let mut logits = vec![0.1f32; n];
        logits[13] = 20.0;
        logits[151645] = 32.38; // true argmax, high index
        logits[100] = 25.0;
        let d_in = ctx.upload_f32(&logits)?;
        let d_counts = ctx.alloc_bytes(n * 4)?;
        d_counts.zero()?;
        let d_ban = ctx.alloc_bytes(20)?;
        // ban layout: [nban=0, 0xffffffff x4]
        let ban_host = [0u32, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff];
        let ban_bytes: Vec<u8> = ban_host.iter().flat_map(|w| w.to_le_bytes()).collect();
        let d_ban2 = ctx.upload_bytes(&ban_bytes)?;
        let _ = d_ban;
        let d_out = ctx.alloc_bytes(8)?;
        d_out.zero()?;
        kernels.argmax(&stream, d_out.ptr, d_in.ptr, d_counts.ptr, d_ban2.ptr, n as u32, 1.0)?;
        stream.sync()?;
        let words = d_out.download_u32(2)?;
        let packed = ((words[1] as u64) << 32) | words[0] as u64;
        let idx = (!(packed as u32)) as u32;
        assert_eq!(idx, 151645, "argmax picked {idx} packed={packed:#x}");
        println!("  [PASS] argmax_f32           idx=151645 packed={packed:#x}");

        // ban test: ban 151645 -> expect 100
        let ban_host2 = [1u32, 151645u32, 0xffffffff, 0xffffffff, 0xffffffff];
        let ban_bytes2: Vec<u8> = ban_host2.iter().flat_map(|w| w.to_le_bytes()).collect();
        let d_ban3 = ctx.upload_bytes(&ban_bytes2)?;
        d_out.zero()?;
        kernels.argmax(&stream, d_out.ptr, d_in.ptr, d_counts.ptr, d_ban3.ptr, n as u32, 1.0)?;
        stream.sync()?;
        let words = d_out.download_u32(2)?;
        let packed = ((words[1] as u64) << 32) | words[0] as u64;
        let idx = (!(packed as u32)) as u32;
        assert_eq!(idx, 100, "argmax-ban picked {idx}");
        println!("  [PASS] argmax_f32 ban       idx=100");
    }

    // 6. GQA Attention verification (across multiple tiles: seq_len = 150 > 64)
    {
        let nq = 8usize;
        let nkv = 2usize;
        let hd = 64usize;
        let max_seq = 256usize;
        let seq_len = 150usize;
        let inv_sd = 1.0f32 / (hd as f32).sqrt();

        let q: Vec<f32> = (0..nq * hd).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
        let kc: Vec<f32> = (0..nkv * max_seq * hd)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
            .collect();
        let vc: Vec<f32> = (0..nkv * max_seq * hd)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.06)
            .collect();

        // KV cache is fp16: quantize reference values identically on CPU.
        let kc16: Vec<f32> = kc.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
        let vc16: Vec<f32> = vc.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
        let pack_f16 = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
            b
        };

        let mut cpu_out = vec![0.0f32; nq * hd];
        for qh in 0..nq {
            let kvh = (qh * nkv) / nq;
            let mut scores = vec![0.0f32; seq_len];
            let mut m = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q[qh * hd + d] * kc16[(kvh * max_seq + t) * hd + d];
                }
                scores[t] = dot * inv_sd;
                m = m.max(scores[t]);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                sum += *s;
            }
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..seq_len {
                    acc += (scores[t] / sum) * vc16[(kvh * max_seq + t) * hd + d];
                }
                cpu_out[qh * hd + d] = acc;
            }
        }

        let d_q = ctx.upload_f32(&q)?;
        let d_kc = ctx.upload_bytes(&pack_f16(&kc))?;
        let d_vc = ctx.upload_bytes(&pack_f16(&vc))?;
        let d_out = ctx.alloc_f32(nq * hd)?;
        // gqa_attention_f16 reads seq_len from the iop device buffer ([pos|seq<<32]).
        let iop_bytes = (0u64 | ((seq_len as u64) << 32)).to_le_bytes();
        let d_iop = ctx.upload_bytes(&iop_bytes)?;
        kernels.gqa_attention(
            &stream,
            d_out.ptr,
            d_q.ptr,
            d_kc.ptr,
            d_vc.ptr,
            nq as u32,
            nkv as u32,
            hd as u32,
            max_seq as u32,
            d_iop.ptr,
            inv_sd,
        )?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(nq * hd)?;
        let err = max_abs_err(&cpu_out, &gpu_out);
        assert!(err < 1e-4, "GQA max_err={err}");
        println!("  [PASS] gqa_attention_f16    max_abs_err = {err:.2e}");
    }

    // 6b. Grouped-GQA attention (gqa_attn_gqa_f16 + gqa_merge_f32) verification
    {
        let nq = 8usize;
        let nkv = 2usize;
        let hd = 64usize;
        let max_seq = 256usize;
        let seq_len = 150usize;
        let n_splits = 4u32;
        let inv_sd = 1.0f32 / (hd as f32).sqrt();
        let ng = nq / nkv;

        let q: Vec<f32> = (0..nq * hd).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
        let kc: Vec<f32> = (0..nkv * max_seq * hd)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
            .collect();
        let vc: Vec<f32> = (0..nkv * max_seq * hd)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.06)
            .collect();
        let kc16: Vec<f32> = kc.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
        let vc16: Vec<f32> = vc.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
        let pack_f16 = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
            b
        };

        // CPU reference: full softmax attention per query head
        let mut cpu_out = vec![0.0f32; nq * hd];
        for qh in 0..nq {
            let kvh = qh / ng;
            let mut scores = vec![0.0f32; seq_len];
            let mut m = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q[qh * hd + d] * kc16[(kvh * max_seq + t) * hd + d];
                }
                scores[t] = dot * inv_sd;
                m = m.max(scores[t]);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                sum += *s;
            }
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..seq_len {
                    acc += (scores[t] / sum) * vc16[(kvh * max_seq + t) * hd + d];
                }
                cpu_out[qh * hd + d] = acc;
            }
        }

        let d_q = ctx.upload_f32(&q)?;
        let d_kc = ctx.upload_bytes(&pack_f16(&kc))?;
        let d_vc = ctx.upload_bytes(&pack_f16(&vc))?;
        let d_part = ctx.alloc_f32(n_splits as usize * nkv * ng * (hd + 2))?;
        let d_out = ctx.alloc_f32(nq * hd)?;
        let iop_bytes = (0u64 | ((seq_len as u64) << 32)).to_le_bytes();
        let d_iop = ctx.upload_bytes(&iop_bytes)?;
        kernels.gqa_attn_group(
            &stream, d_q.ptr, d_kc.ptr, d_vc.ptr, d_part.ptr,
            nq as u32, nkv as u32, hd as u32, max_seq as u32,
            d_iop.ptr, n_splits, inv_sd,
        )?;
        kernels.gqa_merge(
            &stream, d_out.ptr, d_part.ptr,
            nq as u32, nkv as u32, hd as u32, n_splits,
        )?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(nq * hd)?;
        let err = max_abs_err(&cpu_out, &gpu_out);
        assert!(err < 1e-3, "GQA-group max_err={err}");
        println!("  [PASS] gqa_attn_gqa_f16    max_abs_err = {err:.2e}");
    }

    // 7. MoE Top-K Softmax verification
    {
        let logits = [1.2f32, 3.5, 0.4, 2.8, -0.5, 1.9, 0.1, 2.2];
        let d_logits = ctx.upload_f32(&logits)?;
        let d_ind = ctx.alloc_f32(2)?;
        let d_wt = ctx.alloc_f32(2)?;
        kernels.moe_topk_softmax(&stream, d_ind.ptr, d_wt.ptr, d_logits.ptr, 8, 2)?;
        stream.sync()?;

        let idx = d_ind.download_u32(2)?;
        let wt = d_wt.download_f32(2)?;
        let (idx0, idx1) = (idx[0], idx[1]);
        assert_eq!((idx0, idx1), (1, 3), "Expected experts (1, 3), got ({idx0}, {idx1})");
        assert!((wt[0] + wt[1] - 1.0).abs() < 1e-5);
        println!(
            "  [PASS] moe_topk_softmax_f32 top2 = [{idx0} ({:.4}), {idx1} ({:.4})]",
            wt[0], wt[1]
        );
    }

    // 8. BailingMoEV3 Router (sigmoid + bias + group_limited_topk + scale)
    {
        let logits = [0.2f32, 2.0, -1.0, 0.5,  1.5, 1.4, -2.0, 0.1];
        let bias   = [0.0f32, 0.1,  0.0, 0.0,  0.5, 0.5,  0.0, 0.0];
        let sig: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
        let rt: Vec<f32> = sig.iter().zip(bias.iter()).map(|(&s, &b)| s + b).collect();
        // group 0: [0..4] top2 sum; group 1: [4..8] top2 sum -> group 1 wins!
        let mut g0 = rt[0..4].to_vec(); g0.sort_by(|a,b| b.partial_cmp(a).unwrap());
        let mut g1 = rt[4..8].to_vec(); g1.sort_by(|a,b| b.partial_cmp(a).unwrap());
        assert!(g1[0] + g1[1] > g0[0] + g0[1]);
        let d_l = ctx.upload_f32(&logits)?;
        let d_b = ctx.upload_f32(&bias)?;
        let d_i = ctx.alloc_f32(2)?;
        let d_w = ctx.alloc_f32(2)?;
        kernels.moe_topk_bailing(&stream, d_i.ptr, d_w.ptr, d_l.ptr, d_b.ptr, 8, 2, 2, 1, 2.5)?;
        stream.sync()?;
        let idx = d_i.download_u32(2)?;
        let wt = d_w.download_f32(2)?;
        assert_eq!((idx[0], idx[1]), (4, 5), "bailing router got {:?}", idx);
        let sum_sig = sig[4] + sig[5];
        assert!((wt[0] - sig[4] / sum_sig * 2.5).abs() < 1e-4);
        assert!((wt[1] - sig[5] / sum_sig * 2.5).abs() < 1e-4);
        println!("  [PASS] moe_topk_bailing_f32 top2 = {:?} wt=[{:.4}, {:.4}]", idx, wt[0], wt[1]);
    }

    // 9. conv1d_silu_f32 + kda_step_f32 + rmsnorm_gated_f32
    {
        let dim = 256u32; // 2 heads x 128
        let x_in: Vec<f32> = (0..dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let st_in: Vec<f32> = (0..dim * 3).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let w_in: Vec<f32> = (0..dim * 4).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
        let mut cpu_conv = vec![0.0f32; dim as usize];
        for c in 0..dim as usize {
            let s0 = st_in[c*3]; let s1 = st_in[c*3+1]; let s2 = st_in[c*3+2];
            let acc = w_in[c*4]*s0 + w_in[c*4+1]*s1 + w_in[c*4+2]*s2 + w_in[c*4+3]*x_in[c];
            cpu_conv[c] = acc / (1.0 + (-acc).exp());
        }
        let d_out = ctx.alloc_f32(dim as usize)?;
        let d_x = ctx.upload_f32(&x_in)?;
        let d_st = ctx.upload_f32(&st_in)?;
        let d_w = ctx.upload_f32(&w_in)?;
        kernels.conv1d_silu(&stream, d_out.ptr, d_x.ptr, d_st.ptr, d_w.ptr, dim)?;
        stream.sync()?;
        let gpu_conv = d_out.download_f32(dim as usize)?;
        let cerr = max_abs_err(&cpu_conv, &gpu_conv);
        assert!(cerr < 1e-5, "conv1d_silu err={cerr}");

        // kda_step_f32 test (2 heads, hd=128)
        let qv = cpu_conv.clone();
        let kv: Vec<f32> = (0..256).map(|i| ((i % 11) as f32 - 5.0) * 0.08).collect();
        let vv: Vec<f32> = (0..256).map(|i| ((i % 9) as f32 - 4.0) * 0.12).collect();
        let gv: Vec<f32> = (0..256).map(|i| ((i % 6) as f32 - 3.0) * 0.3).collect();
        let dt_b: Vec<f32> = (0..256).map(|_| -2.0f32).collect();
        let a_log = [1.2f32, 1.5];
        let beta_raw = [0.3f32, -0.4];
        let st_kda: Vec<f32> = (0..2 * 128 * 128).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let inv_sd = 1.0f32 / (128.0f32).sqrt();
        let lb = -5.0f32;
        let mut cpu_kda_out = vec![0.0f32; 256];
        let mut cpu_st = st_kda.clone();
        for h in 0..2 {
            let nq: f32 = qv[h*128..(h+1)*128].iter().map(|x| x*x).sum();
            let nk: f32 = kv[h*128..(h+1)*128].iter().map(|x| x*x).sum();
            let qn: Vec<f32> = qv[h*128..(h+1)*128].iter().map(|x| x / (nq + 1e-12).sqrt() * inv_sd).collect();
            let kn: Vec<f32> = kv[h*128..(h+1)*128].iter().map(|x| x / (nk + 1e-12).sqrt()).collect();
            let al: Vec<f32> = (0..128).map(|r| {
                let g = lb * (1.0 / (1.0 + (-a_log[h] * (gv[h*128+r] + dt_b[h*128+r])).exp()));
                g.exp()
            }).collect();
            let beta = 1.0 / (1.0 + (-beta_raw[h]).exp());
            for c in 0..128 {
                let mut vhat = 0.0f32;
                for r in 0..128 {
                    let idx = h * 16384 + r * 128 + c;
                    cpu_st[idx] *= al[r];
                    vhat += cpu_st[idx] * kn[r];
                }
                let delta = beta * (vv[h*128 + c] - vhat);
                let mut o = 0.0f32;
                for r in 0..128 {
                    let idx = h * 16384 + r * 128 + c;
                    cpu_st[idx] += kn[r] * delta;
                    o += cpu_st[idx] * qn[r];
                }
                cpu_kda_out[h*128 + c] = o;
            }
        }
        let d_ko = ctx.alloc_f32(256)?;
        let d_kq = ctx.upload_f32(&qv)?;
        let d_kk = ctx.upload_f32(&kv)?;
        let d_kv = ctx.upload_f32(&vv)?;
        let d_kg = ctx.upload_f32(&gv)?;
        let d_kb = ctx.upload_f32(&beta_raw)?;
        let d_ka = ctx.upload_f32(&a_log)?;
        let d_kdt = ctx.upload_f32(&dt_b)?;
        let d_kst = ctx.upload_f32(&st_kda)?;
        kernels.kda_step(&stream, d_ko.ptr, d_kq.ptr, d_kk.ptr, d_kv.ptr, d_kg.ptr, d_kb.ptr, d_ka.ptr, d_kdt.ptr, d_kst.ptr, 2, inv_sd, lb)?;
        stream.sync()?;
        let gpu_kda_out = d_ko.download_f32(256)?;
        let kerr = max_abs_err(&cpu_kda_out, &gpu_kda_out);
        assert!(kerr < 1e-4, "kda_step err={kerr}");
        println!("  [PASS] conv1d_silu+kda_step  conv_err={cerr:.2e} kda_err={kerr:.2e}");
    }

    // 10. MLA: rope_interleave + batched_gemv_f32 + mla_attn_f16
    {
        let n_heads = 4u32;
        let kv_lora = 64u32;
        let rope_d = 32u32;
        let k_dim = kv_lora + rope_d;
        let seq = 5u32;
        let mut q_all = vec![0.0f32; (n_heads * k_dim) as usize];
        for (i, v) in q_all.iter_mut().enumerate() { *v = ((i % 19) as f32 - 9.0) * 0.07; }
        let mut kc_f32 = vec![0.0f32; (seq * k_dim) as usize];
        for (i, v) in kc_f32.iter_mut().enumerate() { *v = ((i % 17) as f32 - 8.0) * 0.06; }
        let kc_f16: Vec<u16> = kc_f32.iter().map(|&x| f32_to_f16(x)).collect();
        let kc_f16_deq: Vec<f32> = kc_f16.iter().map(|&h| f16_to_f32(h)).collect();
        let inv_sd = 1.0f32 / 192.0f32.sqrt();
        let mut cpu_mla = vec![0.0f32; (n_heads * kv_lora) as usize];
        for h in 0..n_heads as usize {
            let mut scores = vec![0.0f32; seq as usize];
            for t in 0..seq as usize {
                let mut dot = 0.0f32;
                for d in 0..k_dim as usize {
                    dot += q_all[h * k_dim as usize + d] * kc_f16_deq[t * k_dim as usize + d];
                }
                scores[t] = dot * inv_sd;
            }
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sm: f32 = ex.iter().sum();
            for d in 0..kv_lora as usize {
                let mut acc = 0.0f32;
                for t in 0..seq as usize {
                    acc += (ex[t] / sm) * kc_f16_deq[t * k_dim as usize + d];
                }
                cpu_mla[h * kv_lora as usize + d] = acc;
            }
        }
        let d_iop = ctx.alloc_bytes(8)?;
        let pin = ctx.alloc_pinned(8)?;
        pin.store_u64(4u64 | ((seq as u64) << 32));
        d_iop.upload_async(&pin, 8, &stream)?;
        let d_q = ctx.upload_f32(&q_all)?;
        let kc_bytes: Vec<u8> = kc_f16.iter().flat_map(|h| h.to_le_bytes()).collect();
        let d_kc = ctx.upload_bytes(&kc_bytes)?;
        let d_out = ctx.alloc_f32((n_heads * kv_lora) as usize)?;
        kernels.mla_attn(&stream, d_out.ptr, d_q.ptr, d_kc.ptr, n_heads, k_dim, kv_lora, d_iop.ptr, inv_sd, seq)?;
        stream.sync()?;
        let gpu_mla = d_out.download_f32((n_heads * kv_lora) as usize)?;
        let merr = max_abs_err(&cpu_mla, &gpu_mla);
        assert!(merr < 1e-5, "mla_attn_f16 err={merr}");
        println!("  [PASS] mla_attn_f16          max_abs_err = {merr:.2e}");
    }

    // 11. Indexed Q4_FWB MoE GEMV + batched_gemv_f32 + rmsnorm_gated_f32 + rope_interleave_f32
    {
        // quant_gemv_q4_fwb_mrp_indexed with 3 experts, picking expert 2 via exp_idx[1]
        let rows = 64u32;
        let cols = 512u32;
        let n_exp = 3usize;
        let x_in: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let mut all_w_packed = Vec::new();
        let mut ref_e2 = vec![0.0f32; rows as usize];
        let mut exp_stride = 0usize;
        for e in 0..n_exp {
            let w: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| (((i + e * 37) % 19) as f32 - 9.0) * 0.05)
                .collect();
            let q4 = quantize_q4_fwb(&w);
            let w_deq = dequantize_q4_fwb(&q4, (rows * cols) as usize);
            if e == 2 {
                for r in 0..rows as usize {
                    ref_e2[r] = w_deq[r * cols as usize..(r + 1) * cols as usize]
                        .iter()
                        .zip(&x_in)
                        .map(|(&a, &b)| a * b)
                        .sum();
                }
            }
            // repack warp-packed for rows x cols
            let n_super = cols as usize / 256;
            let srow = n_super * 144;
            let ng = (rows as usize).div_ceil(4);
            let gs = n_super * 576;
            let mut packed = vec![0u8; ng * gs];
            for g in 0..ng {
                for s in 0..n_super {
                    let d = g * gs + s * 576;
                    for r in 0..4 {
                        let row = g * 4 + r;
                        if row < rows as usize {
                            let sb = row * srow + s * 144;
                            for l in 0..32 {
                                let dd = d + l * 16 + r * 4;
                                packed[dd..dd + 4]
                                    .copy_from_slice(&q4[sb + 16 + l * 4..sb + 16 + l * 4 + 4]);
                            }
                            packed[d + 512 + r * 16..d + 512 + r * 16 + 16]
                                .copy_from_slice(&q4[sb..sb + 16]);
                        }
                    }
                }
            }
            exp_stride = packed.len();
            all_w_packed.extend_from_slice(&packed);
        }
        let d_w = ctx.upload_bytes(&all_w_packed)?;
        let d_x = ctx.upload_f32(&x_in)?;
        let d_y = ctx.alloc_f32(rows as usize)?;
        let exp_indices_u32 = [0u32, 2u32];
        let exp_bytes: Vec<u8> = exp_indices_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_eidx = ctx.upload_bytes(&exp_bytes)?;
        kernels.gemv_q4_fwb_mrp_indexed(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols, d_eidx.ptr, 1, exp_stride as u64, 0, 1, 0, 0)?;
        stream.sync()?;
        let gpu_y = d_y.download_f32(rows as usize)?;
        let ierr = max_abs_err(&ref_e2, &gpu_y);
        assert!(ierr < 1e-4, "indexed mrp err={ierr}");

        // batched MoE SwiGLU + reduce_add test (top_k=2, m=32, h=64)
        let bm = 32u32; let bh = 64u32; let btk = 2u32;
        let mut h_gu = vec![0.0f32; (btk * 2 * bm) as usize];
        for s in 0..btk as usize {
            for i in 0..bm as usize {
                h_gu[s * (2 * bm as usize) + i] = ((i % 7) as f32 - 3.0) * 0.25 + (s as f32) * 0.1;
                h_gu[s * (2 * bm as usize) + (bm as usize) + i] = ((i % 5) as f32 - 2.0) * 0.3;
            }
        }
        let d_gu = ctx.upload_f32(&h_gu)?;
        kernels.swiglu_moe(&stream, d_gu.ptr, bm, btk)?;
        let h_tmp: Vec<f32> = (0..(btk * bh) as usize).map(|i| ((i % 13) as f32 - 6.0) * 0.15).collect();
        let h_wts = [0.6f32, 0.4f32];
        let h_x = vec![1.0f32; bh as usize];
        let d_tmp = ctx.upload_f32(&h_tmp)?;
        let d_wts = ctx.upload_f32(&h_wts)?;
        let d_bx = ctx.upload_f32(&h_x)?;
        kernels.moe_reduce_add(&stream, d_bx.ptr, d_tmp.ptr, d_wts.ptr, bh, btk)?;
        stream.sync()?;
        let g_gu = d_gu.download_f32((btk * 2 * bm) as usize)?;
        let g_bx = d_bx.download_f32(bh as usize)?;
        let mut smoe_err = 0.0f32;
        for s in 0..btk as usize {
            for i in 0..bm as usize {
                let g = h_gu[s * (2 * bm as usize) + i];
                let u = h_gu[s * (2 * bm as usize) + bm as usize + i];
                let want = (g / (1.0 + (-g).exp())) * u;
                smoe_err = smoe_err.max((want - g_gu[s * (2 * bm as usize) + i]).abs());
            }
        }
        let mut mred_err = 0.0f32;
        for i in 0..bh as usize {
            let want = h_x[i] + h_wts[0] * h_tmp[i] + h_wts[1] * h_tmp[bh as usize + i];
            mred_err = mred_err.max((want - g_bx[i]).abs());
        }
        assert!(smoe_err < 1e-5 && mred_err < 1e-5, "swiglu_moe={smoe_err} moe_reduce={mred_err}");

        // batched_gemv_f32 test (n_heads=4, out=16, in=32, y_stride=20, x_stride=40, x_off=4)
        let nh = 4u32; let od = 16u32; let id = 32u32; let ys = 20u32; let xs = 40u32; let xoff = 4u32;
        let bw: Vec<f32> = (0..(nh * od * id) as usize).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let bx: Vec<f32> = (0..(nh * xs) as usize).map(|i| ((i % 9) as f32 - 4.0) * 0.2).collect();
        let mut by_cpu = vec![0.0f32; (nh * ys) as usize];
        for h in 0..nh as usize {
            for r in 0..od as usize {
                let mut acc = 0.0f32;
                for c in 0..id as usize {
                    acc += bw[(h * od as usize + r) * id as usize + c] * bx[h * xs as usize + xoff as usize + c];
                }
                by_cpu[h * ys as usize + r] = acc;
            }
        }
        let d_bw = ctx.upload_f32(&bw)?;
        let d_bx = ctx.upload_f32(&bx)?;
        let d_by = ctx.alloc_f32((nh * ys) as usize)?;
        d_by.zero()?;
        kernels.batched_gemv_f32(&stream, d_by.ptr, d_bw.ptr, d_bx.ptr, nh, od, id, ys, xs, xoff)?;
        stream.sync()?;
        let by_gpu = d_by.download_f32((nh * ys) as usize)?;
        let berr = max_abs_err(&by_cpu, &by_gpu);
        assert!(berr < 1e-5, "batched_gemv_f32 err={berr}");

        // rmsnorm_gated_f32 test
        let rx: Vec<f32> = (0..256).map(|i| ((i % 15) as f32 - 7.0) * 0.15).collect();
        let rg: Vec<f32> = (0..256).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let rw: Vec<f32> = (0..128).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let mut r_cpu = vec![0.0f32; 256];
        for h in 0..2 {
            let ss: f32 = rx[h*128..(h+1)*128].iter().map(|v| v*v).sum::<f32>() / 128.0 + 1e-6;
            let inv = 1.0 / ss.sqrt();
            for t in 0..128 {
                let sg = 1.0 / (1.0 + (-rg[h*128+t]).exp());
                r_cpu[h*128+t] = rx[h*128+t] * inv * rw[t] * sg;
            }
        }
        let d_rx = ctx.upload_f32(&rx)?;
        let d_rg = ctx.upload_f32(&rg)?;
        let d_rw = ctx.upload_f32(&rw)?;
        let d_ro = ctx.alloc_f32(256)?;
        kernels.rmsnorm_gated(&stream, d_ro.ptr, d_rx.ptr, d_rg.ptr, d_rw.ptr, 2, 128, 1e-6)?;
        stream.sync()?;
        let r_gpu = d_ro.download_f32(256)?;
        let rerr = max_abs_err(&r_cpu, &r_gpu);
        assert!(rerr < 1e-5, "rmsnorm_gated err={rerr}");

        // rope_interleave_f32 test (pos=7, theta=6000000.0, head_stride=192, offset=128, rot=64)
        let rv: Vec<f32> = (0..2*192).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let mut rv_cpu = rv.clone();
        for h in 0..2usize {
            for i in 0..32usize {
                let freq = 7.0f32 * 6000000.0f32.powf(-((2 * i) as f32) / 64.0);
                let (s, c) = freq.sin_cos();
                let base = h * 192 + 128 + 2 * i;
                let x0 = rv_cpu[base]; let x1 = rv_cpu[base+1];
                rv_cpu[base] = x0 * c - x1 * s;
                rv_cpu[base+1] = x1 * c + x0 * s;
            }
        }
        let d_iop = ctx.alloc_bytes(8)?;
        let p_iop = ctx.alloc_pinned(8)?;
        p_iop.store_u64(7u64 | (8u64 << 32));
        d_iop.upload_async(&p_iop, 8, &stream)?;
        let d_rv = ctx.upload_f32(&rv)?;
        kernels.rope_interleave(&stream, d_rv.ptr, 2, 192, 128, 64, d_iop.ptr, 6000000.0)?;
        stream.sync()?;
        let rv_gpu = d_rv.download_f32(2*192)?;
        let rperr = max_abs_err(&rv_cpu, &rv_gpu);
        assert!(rperr < 1e-4, "rope_interleave err={rperr}");
        println!("  [PASS] indexed_mrp+batched+rmsnorm_g+rope_i errs=[{ierr:.2e}, {berr:.2e}, {rerr:.2e}, {rperr:.2e}]");
    }

    let test_mod = ctx.load_ptx(&ptx::all_ptx())?;
    let repack_q4_fwb_mrp = |q4: &[u8], rows: usize, cols: usize| -> Vec<u8> {
        let n_super = cols / 256;
        let srow = n_super * 144;
        let ng = rows.div_ceil(4);
        let gs = n_super * 576;
        let mut packed = vec![0u8; ng * gs];
        for g in 0..ng {
            for s in 0..n_super {
                let d = g * gs + s * 576;
                for r in 0..4 {
                    let row = g * 4 + r;
                    if row < rows {
                        let sb = row * srow + s * 144;
                        for l in 0..32 {
                            let dd = d + l * 16 + r * 4;
                            packed[dd..dd + 4]
                                .copy_from_slice(&q4[sb + 16 + l * 4..sb + 16 + l * 4 + 4]);
                        }
                        packed[d + 512 + r * 16..d + 512 + r * 16 + 16]
                            .copy_from_slice(&q4[sb..sb + 16]);
                    }
                }
            }
        }
        packed
    };

    // 12. kda_step_sharded_f32 (n_heads=4, head_dim=128) vs kda_step_f32
    {
        let fn_kda_sharded = test_mod.get_fn("kda_step_sharded_f32")?;
        let mut n_heads = 4u32;
        let mut head_dim = 128u32;
        let n = (n_heads * head_dim) as usize;
        let st_len = (n_heads * head_dim * head_dim) as usize;

        let qv: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.07).collect();
        let kv: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.08).collect();
        let vv: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.12).collect();
        let gv: Vec<f32> = (0..n).map(|i| ((i % 6) as f32 - 3.0) * 0.3).collect();
        let dt_b: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.25 - 1.5).collect();
        let a_log = [1.1f32, 1.3, 0.9, 1.5];
        let beta_raw = [0.3f32, -0.4, 0.7, -0.1];
        let st_init: Vec<f32> = (0..st_len).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let inv_sd = 1.0f32 / (head_dim as f32).sqrt();
        let mut lb = -5.0f32;

        let d_q = ctx.upload_f32(&qv)?;
        let d_k = ctx.upload_f32(&kv)?;
        let d_v = ctx.upload_f32(&vv)?;
        let d_g = ctx.upload_f32(&gv)?;
        let d_dt = ctx.upload_f32(&dt_b)?;
        let d_alog = ctx.upload_f32(&a_log)?;
        let d_beta = ctx.upload_f32(&beta_raw)?;

        let d_out_ref = ctx.alloc_f32(n)?;
        let d_st_ref = ctx.upload_f32(&st_init)?;
        kernels.kda_step(
            &stream, d_out_ref.ptr, d_q.ptr, d_k.ptr, d_v.ptr, d_g.ptr, d_beta.ptr, d_alog.ptr,
            d_dt.ptr, d_st_ref.ptr, n_heads, inv_sd, lb,
        )?;

        let d_out_sh = ctx.alloc_f32(n)?;
        let d_st_sh = ctx.upload_f32(&st_init)?;
        let mut p_out = d_out_sh.ptr;
        let mut p_st = d_st_sh.ptr;
        let mut p_q = d_q.ptr;
        let mut p_k = d_k.ptr;
        let mut p_v = d_v.ptr;
        let mut p_g = d_g.ptr;
        let mut p_beta = d_beta.ptr;
        let mut p_alog = d_alog.ptr;
        let mut p_dt = d_dt.ptr;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_st as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_beta as *mut u64 as *mut c_void,
            &mut p_alog as *mut u64 as *mut c_void,
            &mut p_dt as *mut u64 as *mut c_void,
            &mut n_heads as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut lb as *mut f32 as *mut c_void,
        ];
        unsafe {
            fn_kda_sharded.launch(
                (n_heads, head_dim / 16, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )?;
        }
        stream.sync()?;

        let out_ref = d_out_ref.download_f32(n)?;
        let out_sh = d_out_sh.download_f32(n)?;
        let st_ref = d_st_ref.download_f32(st_len)?;
        let st_sh = d_st_sh.download_f32(st_len)?;
        let out_err = max_abs_err(&out_ref, &out_sh);
        let st_err = max_abs_err(&st_ref, &st_sh);
        assert!(
            out_err < 1e-5 && st_err < 1e-5,
            "kda_step_sharded err out={out_err} state={st_err}"
        );
        println!("  [PASS] kda_step_sharded_f32  out_err={out_err:.2e} st_err={st_err:.2e}");
    }

    // 13. conv1d_silu_qkv_f32 (dim=256)
    {
        let fn_conv_qkv = test_mod.get_fn("conv1d_silu_qkv_f32")?;
        let mut dim = 256u32;
        let d = dim as usize;
        let q_in: Vec<f32> = (0..d).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let k_in: Vec<f32> = (0..d).map(|i| ((i % 17) as f32 - 8.0) * 0.08).collect();
        let v_in: Vec<f32> = (0..d).map(|i| ((i % 11) as f32 - 5.0) * 0.12).collect();
        let stq_in: Vec<f32> = (0..d * 3).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let stk_in: Vec<f32> = (0..d * 3).map(|i| ((i % 9) as f32 - 4.0) * 0.06).collect();
        let stv_in: Vec<f32> = (0..d * 3).map(|i| ((i % 5) as f32 - 2.0) * 0.07).collect();
        let wq_in: Vec<f32> = (0..d * 4).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
        let wk_in: Vec<f32> = (0..d * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.15).collect();
        let wv_in: Vec<f32> = (0..d * 4).map(|i| ((i % 9) as f32 - 4.0) * 0.12).collect();

        let cpu_conv = |x: &[f32], st: &[f32], w: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut out = vec![0.0f32; d];
            let mut new_st = vec![0.0f32; d * 3];
            for c in 0..d {
                let s0 = st[c * 3];
                let s1 = st[c * 3 + 1];
                let s2 = st[c * 3 + 2];
                let acc = w[c * 4] * s0 + w[c * 4 + 1] * s1 + w[c * 4 + 2] * s2 + w[c * 4 + 3] * x[c];
                out[c] = acc / (1.0 + (-acc).exp());
                new_st[c * 3] = s1;
                new_st[c * 3 + 1] = s2;
                new_st[c * 3 + 2] = x[c];
            }
            (out, new_st)
        };
        let (cpu_cq, cpu_stq) = cpu_conv(&q_in, &stq_in, &wq_in);
        let (cpu_ck, cpu_stk) = cpu_conv(&k_in, &stk_in, &wk_in);
        let (cpu_cv, cpu_stv) = cpu_conv(&v_in, &stv_in, &wv_in);

        let d_cq = ctx.alloc_f32(d)?;
        let d_ck = ctx.alloc_f32(d)?;
        let d_cv = ctx.alloc_f32(d)?;
        let d_q = ctx.upload_f32(&q_in)?;
        let d_k = ctx.upload_f32(&k_in)?;
        let d_v = ctx.upload_f32(&v_in)?;
        let d_stq = ctx.upload_f32(&stq_in)?;
        let d_stk = ctx.upload_f32(&stk_in)?;
        let d_stv = ctx.upload_f32(&stv_in)?;
        let d_wq = ctx.upload_f32(&wq_in)?;
        let d_wk = ctx.upload_f32(&wk_in)?;
        let d_wv = ctx.upload_f32(&wv_in)?;

        let mut p_cq = d_cq.ptr;
        let mut p_ck = d_ck.ptr;
        let mut p_cv = d_cv.ptr;
        let mut p_q = d_q.ptr;
        let mut p_k = d_k.ptr;
        let mut p_v = d_v.ptr;
        let mut p_stq = d_stq.ptr;
        let mut p_stk = d_stk.ptr;
        let mut p_stv = d_stv.ptr;
        let mut p_wq = d_wq.ptr;
        let mut p_wk = d_wk.ptr;
        let mut p_wv = d_wv.ptr;
        let mut params = [
            &mut p_cq as *mut u64 as *mut c_void,
            &mut p_ck as *mut u64 as *mut c_void,
            &mut p_cv as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_stq as *mut u64 as *mut c_void,
            &mut p_stk as *mut u64 as *mut c_void,
            &mut p_stv as *mut u64 as *mut c_void,
            &mut p_wq as *mut u64 as *mut c_void,
            &mut p_wk as *mut u64 as *mut c_void,
            &mut p_wv as *mut u64 as *mut c_void,
            &mut dim as *mut u32 as *mut c_void,
        ];
        unsafe {
            fn_conv_qkv.launch(
                (dim.div_ceil(256), 3, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )?;
        }
        stream.sync()?;

        let err_q = max_abs_err(&cpu_cq, &d_cq.download_f32(d)?);
        let err_k = max_abs_err(&cpu_ck, &d_ck.download_f32(d)?);
        let err_v = max_abs_err(&cpu_cv, &d_cv.download_f32(d)?);
        let err_sq = max_abs_err(&cpu_stq, &d_stq.download_f32(d * 3)?);
        let err_sk = max_abs_err(&cpu_stk, &d_stk.download_f32(d * 3)?);
        let err_sv = max_abs_err(&cpu_stv, &d_stv.download_f32(d * 3)?);
        let max_err = err_q.max(err_k).max(err_v).max(err_sq).max(err_sk).max(err_sv);
        assert!(max_err < 1e-5, "conv1d_silu_qkv err={max_err}");
        println!("  [PASS] conv1d_silu_qkv_f32   max_abs_err = {max_err:.2e}");
    }

    // 14. gemv_f16_f32 (rows=64, cols=256)
    {
        let fn_gemv_f16 = test_mod.get_fn("gemv_f16_f32")?;
        let mut rows = 64u32;
        let mut cols = 256u32;
        let w_f32: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| ((i * 7 + 3) % 53) as f32 * 0.02 - 0.52)
            .collect();
        let w_f16_bytes = f32_slice_to_f16_bytes(&w_f32);
        let w_ref: Vec<f32> = w_f16_bytes
            .chunks_exact(2)
            .map(|b| quant_f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let x: Vec<f32> = (0..cols as usize)
            .map(|i| ((i * 11 + 1) % 37) as f32 * 0.03 - 0.54)
            .collect();
        let mut cpu_y = vec![0.0f32; rows as usize];
        for r in 0..rows as usize {
            cpu_y[r] = w_ref[r * cols as usize..(r + 1) * cols as usize]
                .iter()
                .zip(&x)
                .map(|(&a, &b)| a * b)
                .sum();
        }

        let d_y = ctx.alloc_f32(rows as usize)?;
        let d_w = ctx.upload_bytes(&w_f16_bytes)?;
        let d_x = ctx.upload_f32(&x)?;
        let mut p_y = d_y.ptr;
        let mut p_w = d_w.ptr;
        let mut p_x = d_x.ptr;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
        ];
        unsafe {
            fn_gemv_f16.launch(
                (rows.div_ceil(4), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )?;
        }
        stream.sync()?;
        let gpu_y = d_y.download_f32(rows as usize)?;
        let err = max_abs_err(&cpu_y, &gpu_y);
        assert!(err < 1e-4, "gemv_f16_f32 err={err}");
        println!("  [PASS] gemv_f16_f32          max_abs_err = {err:.2e}");
    }

    // 15. batched_gemv_f16_f32 with gate_opt != 0 (n_heads=4, out=16, in=64)
    {
        let fn_bgemv_f16 = test_mod.get_fn("batched_gemv_f16_f32")?;
        let nh = 4u32;
        let mut od = 16u32;
        let mut id = 64u32;
        let mut ys = 20u32;
        let mut xs = 72u32;
        let mut xoff = 4u32;

        let bw_f32: Vec<f32> = (0..(nh * od * id) as usize)
            .map(|i| ((i * 5 + 1) % 31) as f32 * 0.03 - 0.45)
            .collect();
        let bw_bytes = f32_slice_to_f16_bytes(&bw_f32);
        let bw_ref: Vec<f32> = bw_bytes
            .chunks_exact(2)
            .map(|b| quant_f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let bx: Vec<f32> = (0..(nh * xs) as usize)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.15)
            .collect();
        let gate = [0.5f32, -1.2, 0.0, 2.1];

        let mut by_cpu = vec![0.0f32; (nh * ys) as usize];
        for h in 0..nh as usize {
            let sig = 1.0 / (1.0 + (-gate[h]).exp());
            for r in 0..od as usize {
                let mut acc = 0.0f32;
                for c in 0..id as usize {
                    acc += bw_ref[(h * od as usize + r) * id as usize + c]
                        * bx[h * xs as usize + xoff as usize + c];
                }
                by_cpu[h * ys as usize + r] = acc * sig;
            }
        }

        let d_y = ctx.alloc_f32((nh * ys) as usize)?;
        d_y.zero()?;
        let d_w = ctx.upload_bytes(&bw_bytes)?;
        let d_x = ctx.upload_f32(&bx)?;
        let d_gate = ctx.upload_f32(&gate)?;

        let mut p_y = d_y.ptr;
        let mut p_w = d_w.ptr;
        let mut p_x = d_x.ptr;
        let mut p_g = d_gate.ptr;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut od as *mut u32 as *mut c_void,
            &mut id as *mut u32 as *mut c_void,
            &mut ys as *mut u32 as *mut c_void,
            &mut xs as *mut u32 as *mut c_void,
            &mut xoff as *mut u32 as *mut c_void,
        ];
        unsafe {
            fn_bgemv_f16.launch(
                (od.div_ceil(4), nh, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )?;
        }
        stream.sync()?;
        let by_gpu = d_y.download_f32((nh * ys) as usize)?;
        let err = max_abs_err(&by_cpu, &by_gpu);
        assert!(err < 1e-4, "batched_gemv_f16_f32 err={err}");
        println!("  [PASS] batched_gemv_f16_f32  max_abs_err = {err:.2e}");
    }

    // 16. quantize_q8_1_fwb_f32 + quant_gemv_q4_fwb_mrp_dp4a (rows=64, cols=512)
    {
        let fn_q8_1 = test_mod.get_fn("quantize_q8_1_fwb_f32")?;
        let fn_dp4a = test_mod.get_fn("quant_gemv_q4_fwb_mrp_dp4a")?;
        let mut rows = 64u32;
        let cols = 512u32;
        let mut n_super = cols / 256;

        let w_f32: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| ((i * 7 + 3) % 19) as f32 * 0.02 - 0.18)
            .collect();
        let x_in: Vec<f32> = (0..cols as usize)
            .map(|i| ((i * 13 + 5) % 23) as f32 * 0.04 - 0.44)
            .collect();
        let q4 = quantize_q4_fwb(&w_f32);
        let packed = repack_q4_fwb_mrp(&q4, rows as usize, cols as usize);

        let d_w = ctx.upload_bytes(&packed)?;
        let d_x = ctx.upload_f32(&x_in)?;
        let d_y_ref = ctx.alloc_f32(rows as usize)?;
        kernels.gemv_q4_fwb_mrp(&stream, d_y_ref.ptr, d_w.ptr, d_x.ptr, rows, cols, 0)?;

        let d_qx = ctx.alloc_bytes(n_super as usize * 512)?;
        let mut p_qx = d_qx.ptr;
        let mut p_x = d_x.ptr;
        let mut qx_stride = 0u64;
        let mut x_stride = 0u64;
        let mut q8_params = [
            &mut p_qx as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
        ];
        unsafe {
            fn_q8_1.launch((n_super, 1, 1), (32, 1, 1), 0, stream.stream, &mut q8_params)?;
        }

        let d_y_dp4a = ctx.alloc_f32(rows as usize)?;
        let mut p_y = d_y_dp4a.ptr;
        let mut p_w = d_w.ptr;
        let mut p_qx2 = d_qx.ptr;
        let mut p_res = 0u64;
        let mut dp4a_params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_qx2 as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
        ];
        unsafe {
            fn_dp4a.launch(
                (rows.div_ceil(16), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut dp4a_params,
            )?;
        }
        stream.sync()?;

        let y_ref = d_y_ref.download_f32(rows as usize)?;
        let y_dp4a = d_y_dp4a.download_f32(rows as usize)?;
        let err = max_abs_err(&y_ref, &y_dp4a);
        assert!(err < 0.05, "dp4a vs mrp err={err}");
        println!("  [PASS] quant_gemv_dp4a       max_abs_err = {err:.2e}");
    }

    // 17. quant_gemv_q4_fwb_mrp_dp4a_indexed (rows=64, cols=512, batch_y=2)
    {
        let fn_q8_1 = test_mod.get_fn("quantize_q8_1_fwb_f32")?;
        let fn_dp4a_idx = test_mod.get_fn("quant_gemv_q4_fwb_mrp_dp4a_indexed")?;
        let mut rows = 64u32;
        let cols = 512u32;
        let mut n_super = cols / 256;
        let batch_y = 2u32;
        let n_exp = 3usize;
        let exp_idx_arr = [1u32, 2u32, 0u32];
        let mut k_slot = 1u32; // batch 0 -> expert 2, batch 1 -> expert 0

        let x_all: Vec<f32> = (0..(batch_y * cols) as usize)
            .map(|i| ((i * 13 + 7) % 23) as f32 * 0.04 - 0.44)
            .collect();

        let mut all_w_packed = Vec::new();
        let mut cpu_y = vec![0.0f32; (batch_y * rows) as usize];
        let mut exp_stride = 0u64;
        for e in 0..n_exp {
            let w: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i + e * 37) % 19) as f32 * 0.02 - 0.18)
                .collect();
            let q4 = quantize_q4_fwb(&w);
            let w_deq = dequantize_q4_fwb(&q4, (rows * cols) as usize);
            let packed = repack_q4_fwb_mrp(&q4, rows as usize, cols as usize);
            exp_stride = packed.len() as u64;
            all_w_packed.extend_from_slice(&packed);

            for b in 0..batch_y as usize {
                if exp_idx_arr[k_slot as usize + b] as usize == e {
                    let xb = &x_all[b * cols as usize..(b + 1) * cols as usize];
                    for r in 0..rows as usize {
                        cpu_y[b * rows as usize + r] = w_deq
                            [r * cols as usize..(r + 1) * cols as usize]
                            .iter()
                            .zip(xb)
                            .map(|(&a, &c)| a * c)
                            .sum();
                    }
                }
            }
        }

        let d_w = ctx.upload_bytes(&all_w_packed)?;
        let d_x = ctx.upload_f32(&x_all)?;
        let mut qx_stride = (n_super as u64) * 512;
        let mut x_stride = (cols as u64) * 4;
        let d_qx = ctx.alloc_bytes((batch_y as usize) * (qx_stride as usize))?;

        let mut p_qx = d_qx.ptr;
        let mut p_x = d_x.ptr;
        let mut q8_params = [
            &mut p_qx as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
        ];
        unsafe {
            fn_q8_1.launch(
                (n_super, batch_y, 1),
                (32, 1, 1),
                0,
                stream.stream,
                &mut q8_params,
            )?;
        }

        let eidx_bytes: Vec<u8> = exp_idx_arr.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_eidx = ctx.upload_bytes(&eidx_bytes)?;
        let d_y = ctx.alloc_f32((batch_y * rows) as usize)?;

        let mut p_y = d_y.ptr;
        let mut p_w = d_w.ptr;
        let mut p_qx2 = d_qx.ptr;
        let mut p_eidx = d_eidx.ptr;
        let mut p_res = 0u64;
        let mut y_stride = (rows as u64) * 4;
        let mut dp4a_idx_params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_qx2 as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_eidx as *mut u64 as *mut c_void,
            &mut k_slot as *mut u32 as *mut c_void,
            &mut exp_stride as *mut u64 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
            &mut y_stride as *mut u64 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
        ];
        unsafe {
            fn_dp4a_idx.launch(
                (rows.div_ceil(16), batch_y, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut dp4a_idx_params,
            )?;
        }
        stream.sync()?;

        let gpu_y = d_y.download_f32((batch_y * rows) as usize)?;
        let err = max_abs_err(&cpu_y, &gpu_y);
        assert!(err < 0.05, "dp4a_indexed err={err}");
        println!("  [PASS] quant_gemv_dp4a_idx   max_abs_err = {err:.2e}");
    }

    // 18. moe_down_reduce_dp4a_f32 (rows=64, cols=256, n_slots=3)
    {
        let fn_q8_1 = test_mod.get_fn("quantize_q8_1_fwb_f32")?;
        let fn_moe_down = test_mod.get_fn("moe_down_part_dp4a_f32")?;
        let fn_moe_red = test_mod.get_fn("moe_reduce_add_f32")?;
        let mut rows = 64u32;
        let cols = 256u32;
        let mut n_super = cols / 256;
        let mut n_slots = 3u32;
        let n_exp = 4usize;
        let exp_idx = [2u32, 0u32, 3u32];
        let exp_wts = [0.5f32, 0.3, 0.2];

        let x_init: Vec<f32> = (0..rows as usize)
            .map(|r| ((r % 7) as f32 - 3.0) * 0.1)
            .collect();
        let x_slots: Vec<f32> = (0..(n_slots * cols) as usize)
            .map(|i| ((i * 13 + 7) % 23) as f32 * 0.04 - 0.44)
            .collect();

        let mut all_w_packed = Vec::new();
        let mut w_deqs = Vec::with_capacity(n_exp);
        let mut exp_stride = 0u64;
        for e in 0..n_exp {
            let w: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i + e * 29) % 19) as f32 * 0.02 - 0.18)
                .collect();
            let q4 = quantize_q4_fwb(&w);
            let w_deq = dequantize_q4_fwb(&q4, (rows * cols) as usize);
            let packed = repack_q4_fwb_mrp(&q4, rows as usize, cols as usize);
            exp_stride = packed.len() as u64;
            all_w_packed.extend_from_slice(&packed);
            w_deqs.push(w_deq);
        }

        let mut cpu_x = x_init.clone();
        for k in 0..n_slots as usize {
            let eid = exp_idx[k] as usize;
            let wt = exp_wts[k];
            let xk = &x_slots[k * cols as usize..(k + 1) * cols as usize];
            for r in 0..rows as usize {
                let dot: f32 = w_deqs[eid][r * cols as usize..(r + 1) * cols as usize]
                    .iter()
                    .zip(xk)
                    .map(|(&a, &b)| a * b)
                    .sum();
                cpu_x[r] += wt * dot;
            }
        }

        let d_x_out = ctx.upload_f32(&x_init)?;
        let d_w = ctx.upload_bytes(&all_w_packed)?;
        let d_x_slots = ctx.upload_f32(&x_slots)?;
        let mut qx_stride = (n_super as u64) * 512;
        let mut x_stride = (cols as u64) * 4;
        let d_qx = ctx.alloc_bytes((n_slots as usize) * (qx_stride as usize))?;

        let mut p_qx = d_qx.ptr;
        let mut p_xs = d_x_slots.ptr;
        let mut q8_params = [
            &mut p_qx as *mut u64 as *mut c_void,
            &mut p_xs as *mut u64 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
        ];
        unsafe {
            fn_q8_1.launch(
                (n_super, n_slots, 1),
                (32, 1, 1),
                0,
                stream.stream,
                &mut q8_params,
            )?;
        }

        let eidx_bytes: Vec<u8> = exp_idx.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_eidx = ctx.upload_bytes(&eidx_bytes)?;
        let d_ewts = ctx.upload_f32(&exp_wts)?;

        let d_part = ctx.alloc_f32((n_slots * rows) as usize)?;
        let mut p_wb = d_w.ptr;
        let mut p_qxb = d_qx.ptr;
        let mut p_ei = d_eidx.ptr;
        let mut p_out = d_part.ptr;
        let mut mdr_params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_wb as *mut u64 as *mut c_void,
            &mut p_qxb as *mut u64 as *mut c_void,
            &mut p_ei as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut exp_stride as *mut u64 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
            &mut n_slots as *mut u32 as *mut c_void,
        ];
        unsafe {
            fn_moe_down.launch(
                (rows.div_ceil(8), n_slots, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut mdr_params,
            )?;
        }
        let mut p_rx = d_x_out.ptr;
        let mut p_rt = d_part.ptr;
        let mut p_rw = d_ewts.ptr;
        let mut mred_params = [
            &mut p_rx as *mut u64 as *mut c_void,
            &mut p_rt as *mut u64 as *mut c_void,
            &mut p_rw as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_slots as *mut u32 as *mut c_void,
        ];
        unsafe {
            fn_moe_red.launch(
                (rows.div_ceil(256).max(1), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut mred_params,
            )?;
        }
        stream.sync()?;

        let gpu_x = d_x_out.download_f32(rows as usize)?;
        let err = max_abs_err(&cpu_x, &gpu_x);
        assert!(err < 0.05, "moe_down_part_dp4a err={err}");
        println!("  [PASS] moe_down_part_dp4a max_abs_err = {err:.2e}");
    }

    // 19. argmax_f32 large v4 path (n=8199 non-multiple-of-4, penalty=1.0, nban=0)
    {
        let n = 8199usize;
        let mut logits: Vec<f32> = (0..n).map(|i| ((i % 101) as f32 - 80.0) * 0.1).collect();
        logits[5432] = 12.5;
        let d_in = ctx.upload_f32(&logits)?;
        let d_out = ctx.alloc_bytes(8)?;
        let d_counts = ctx.alloc_bytes(n * 4)?;
        let d_ban = ctx.alloc_bytes(5 * 4)?;
        d_counts.zero()?;
        d_ban.zero()?;
        d_out.zero()?;

        kernels.argmax(&stream, d_out.ptr, d_in.ptr, d_counts.ptr, d_ban.ptr, n as u32, 1.0)?;
        stream.sync()?;
        let w = d_out.download_u32(2)?;
        let got_v4 = !w[0];
        assert_eq!(got_v4, 5432, "argmax v4 body expected 5432, got {got_v4}");

        logits[8197] = 15.0;
        let d_in_tail = ctx.upload_f32(&logits)?;
        d_out.zero()?;
        kernels.argmax(&stream, d_out.ptr, d_in_tail.ptr, d_counts.ptr, d_ban.ptr, n as u32, 1.0)?;
        stream.sync()?;
        let w_tail = d_out.download_u32(2)?;
        let got_tail = !w_tail[0];
        assert_eq!(got_tail, 8197, "argmax v4 tail expected 8197, got {got_tail}");
        println!("  [PASS] argmax_f32 (v4 n=8199) body={got_v4} tail={got_tail}");
    }

    // 20. store_tok_bump_f32 (step_i=3)
    {
        let fn_stb = test_mod.get_fn("store_tok_bump_f32")?;
        let tok_id = 42u32;
        let mut step_i = 3u32;

        let d_ring = ctx.alloc_bytes(8 * 4)?;
        d_ring.zero()?;
        let packed_tok = (0x4000_0000u64 << 32) | ((!tok_id) as u64);
        let d_tok_dev = ctx.upload_bytes(&packed_tok.to_le_bytes())?;
        let iop_init = 10u64 | (11u64 << 32);
        let d_iop = ctx.upload_bytes(&iop_init.to_le_bytes())?;
        let d_counts = ctx.alloc_bytes(64 * 4)?;
        d_counts.zero()?;

        let mut p_ring = d_ring.ptr;
        let mut p_tok = d_tok_dev.ptr;
        let mut p_iop = d_iop.ptr;
        let mut p_cnt = d_counts.ptr;
        let mut params = [
            &mut p_ring as *mut u64 as *mut c_void,
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut p_cnt as *mut u64 as *mut c_void,
            &mut step_i as *mut u32 as *mut c_void,
        ];
        unsafe {
            fn_stb.launch((1, 1, 1), (32, 1, 1), 0, stream.stream, &mut params)?;
        }
        stream.sync()?;

        let ring = d_ring.download_u32(8)?;
        let tok_cleared = d_tok_dev.download_u32(2)?;
        let iop_after = d_iop.download_u32(2)?;
        let counts = d_counts.download_u32(64)?;
        assert_eq!(ring[3], tok_id, "ring[3] expected {tok_id}, got {}", ring[3]);
        assert_eq!(tok_cleared, vec![0, 0], "tok_dev not cleared: {tok_cleared:?}");
        assert_eq!(iop_after, vec![11, 12], "iop expected [11, 12], got {iop_after:?}");
        assert_eq!(counts[tok_id as usize], 1, "counts[{tok_id}] expected 1");
        println!("  [PASS] store_tok_bump_f32    ring[3]={} iop={:?}", ring[3], iop_after);
    }

    // 21. moe_down_reduce_f32 (FP32 inverted loop)
    {
        let fn_mdr_f = test_mod.get_fn("moe_down_reduce_f32")?;
        let rows = 64u32;
        let cols = 256u32;
        let n_exp = 3usize;
        let n_slots = 2u32;
        let n_super = cols / 256;
        let row_groups = (rows as usize).div_ceil(4);
        let exp_stride = row_groups * (n_super as usize) * 576;
        let x_stride_floats = 2 * cols as usize;
        let mut w_all = Vec::with_capacity(n_exp * exp_stride);
        let mut w_f32_all = Vec::with_capacity(n_exp * rows as usize * cols as usize);
        for e in 0..n_exp {
            let wf: Vec<f32> = (0..(rows as usize * cols as usize))
                .map(|i| ((i + e * 31) % 17) as f32 * 0.03 - 0.24)
                .collect();
            let mut packed = vec![0u8; exp_stride];
            for g in 0..row_groups {
                let mut rows4 = [[0f32; 256]; 4];
                for r in 0..4 {
                    let row = g * 4 + r;
                    if row < rows as usize {
                        rows4[r].copy_from_slice(&wf[row * cols as usize..(row + 1) * cols as usize]);
                    }
                }
                let mut q4 = [0u8; 576];
                // Reuse quantize_q4_fwb for exact Q4_FWB packing per row then
                // interleave into the lane-major mrp layout (lane l chunk =
                // rows 0..3 u32s at l*16 + r*4).
                let bufs: Vec<Vec<u8>> =
                    (0..4).map(|r| quantize_q4_fwb(&rows4[r])).collect();
                for l in 0..32 {
                    for r in 0..4 {
                        let dd = l * 16 + r * 4;
                        q4[dd..dd + 4].copy_from_slice(&bufs[r][16 + l * 4..16 + l * 4 + 4]);
                    }
                }
                for r in 0..4 {
                    q4[512 + r * 16..512 + (r + 1) * 16].copy_from_slice(&bufs[r][0..16]);
                }
                packed[g * 576..(g + 1) * 576].copy_from_slice(&q4);
            }
            w_all.extend_from_slice(&packed);
            w_f32_all.extend_from_slice(&wf);
        }
        let x_slots: Vec<f32> = (0..n_slots as usize * x_stride_floats)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let eidx = [2u32, 0u32];
        let ewts = [0.7f32, 0.3f32];
        let x_init: Vec<f32> = (0..rows as usize).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let mut cpu_ref = x_init.clone();
        for (k, &eid) in eidx.iter().enumerate() {
            let wf = &w_f32_all[eid as usize * (rows as usize * cols as usize)..];
            let xs = &x_slots[k * x_stride_floats..];
            for r in 0..rows as usize {
                let mut dot = 0.0f32;
                for c in 0..cols as usize {
                    dot += wf[r * cols as usize + c] * xs[c];
                }
                cpu_ref[r] += ewts[k] * dot;
            }
        }
        let d_x = ctx.upload_f32(&x_init)?;
        let d_w = ctx.upload_bytes(&w_all)?;
        let d_xb = ctx.upload_f32(&x_slots)?;
        let eidx_b: Vec<u8> = eidx.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_eidx = ctx.upload_bytes(&eidx_b)?;
        let d_ewts = ctx.upload_f32(&ewts)?;
        let mut px = d_x.ptr;
        let mut pw = d_w.ptr;
        let mut pxb = d_xb.ptr;
        let mut pei = d_eidx.ptr;
        let mut pew = d_ewts.ptr;
        let mut prows = rows;
        let mut pnsup = n_super;
        let mut pest = exp_stride as u64;
        let mut pxst = (x_stride_floats * 4) as u64;
        let mut pnsl = n_slots;
        let mut params = [
            &mut px as *mut u64 as *mut c_void,
            &mut pw as *mut u64 as *mut c_void,
            &mut pxb as *mut u64 as *mut c_void,
            &mut pei as *mut u64 as *mut c_void,
            &mut pew as *mut u64 as *mut c_void,
            &mut prows as *mut u32 as *mut c_void,
            &mut pnsup as *mut u32 as *mut c_void,
            &mut pest as *mut u64 as *mut c_void,
            &mut pxst as *mut u64 as *mut c_void,
            &mut pnsl as *mut u32 as *mut c_void,
        ];
        unsafe { fn_mdr_f.launch((rows.div_ceil(8), 1, 1), (128, 1, 1), 0, stream.stream, &mut params)?; }
        stream.sync()?;
        let gpu_x = d_x.download_f32(rows as usize)?;
        let ferr = max_abs_err(&cpu_ref, &gpu_x);
        assert!(ferr < 0.05, "moe_down_reduce_f32 err={ferr}");
        println!("  [PASS] moe_down_reduce_f32   max_abs_err = {ferr:.2e}");
    }

    // 22. embed_q4_fwb_f32 (8 rows x 512 cols -> 2 row groups of 4, tok=5 -> g=1, r=1)
    {
        let rows = 8usize;
        let cols = 512usize;
        let n_super = cols / 256;
        let row_groups = rows.div_ceil(4);
        let tok = 5u32;

        let mut q4_rows = Vec::with_capacity(rows);
        for row in 0..rows {
            let wf: Vec<f32> = (0..cols)
                .map(|c| (((row * 37 + c * 13) % 29) as f32 - 14.0) * 0.04)
                .collect();
            q4_rows.push(quantize_q4_fwb(&wf));
        }

        let mut mrp = vec![0u8; row_groups * n_super * 576];
        for g in 0..row_groups {
            for s in 0..n_super {
                let dst = &mut mrp[(g * n_super + s) * 576..(g * n_super + s + 1) * 576];
                for r in 0..4 {
                    let row = g * 4 + r;
                    if row < rows {
                        for l in 0..32 {
                            let dd = l * 16 + r * 4;
                            dst[dd..dd + 4].copy_from_slice(
                                &q4_rows[row][s * 144 + 16 + l * 4..s * 144 + 16 + l * 4 + 4],
                            );
                        }
                        dst[512 + r * 16..512 + (r + 1) * 16]
                            .copy_from_slice(&q4_rows[row][s * 144..s * 144 + 16]);
                    }
                }
            }
        }

        let cpu_ref = dequantize_q4_fwb(&q4_rows[tok as usize], cols);
        let d_w = ctx.upload_bytes(&mrp)?;
        let d_tok = ctx.upload_bytes(&(!tok).to_le_bytes())?;
        let d_out = ctx.alloc_f32(cols)?;
        kernels.embed_q4_fwb(&stream, d_out.ptr, d_w.ptr, d_tok.ptr, cols as u32)?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(cols)?;
        let err = max_abs_err(&cpu_ref, &gpu_out);
        assert!(err < 1e-5, "embed_q4_fwb_f32 err={err}");
        println!("  [PASS] embed_q4_fwb_f32      max_abs_err = {err:.2e}");
    }

    // 23. qk_rope_kv_q8 + gqa_attn_gqa_q8 vs F16 KV cache reference
    {
        let fn_qk8 = test_mod.get_fn("qk_rope_kv_q8")?;
        let fn_gaq8 = test_mod.get_fn("gqa_attn_gqa_q8")?;
        let nq = 8u32;
        let nkv = 2u32;
        let hd = 128u32;
        let max_seq = 32u32;
        let ng = nq / nkv;
        let n_splits = 2u32;
        let theta = 10000.0f32;
        let eps = 1e-5f32;
        let inv_sd = 1.0f32 / (hd as f32).sqrt();

        let qw: Vec<f32> = (0..hd as usize).map(|i| 0.6 + (i % 11) as f32 * 0.08).collect();
        let kw: Vec<f32> = (0..hd as usize).map(|i| 0.5 + (i % 13) as f32 * 0.07).collect();
        let d_qw = ctx.upload_f32(&qw)?;
        let d_kw = ctx.upload_f32(&kw)?;

        let d_q_f16 = ctx.alloc_f32(nq as usize * hd as usize)?;
        let d_k_f16 = ctx.alloc_f32(nkv as usize * hd as usize)?;
        let d_q_q8 = ctx.alloc_f32(nq as usize * hd as usize)?;
        let d_k_q8 = ctx.alloc_f32(nkv as usize * hd as usize)?;
        let d_v = ctx.alloc_f32(nkv as usize * hd as usize)?;

        let f16_kv_bytes = nkv as usize * max_seq as usize * hd as usize * 2;
        let q8_kv_bytes = nkv as usize * max_seq as usize * (hd as usize / 32) * 34;
        let d_kc_f16 = ctx.alloc_bytes(f16_kv_bytes)?;
        let d_vc_f16 = ctx.alloc_bytes(f16_kv_bytes)?;
        let d_kc_q8 = ctx.alloc_bytes(q8_kv_bytes)?;
        let d_vc_q8 = ctx.alloc_bytes(q8_kv_bytes)?;

        for p in 0..4u32 {
            let q_init: Vec<f32> = (0..(nq * hd) as usize)
                .map(|i| (((i + p as usize * 17) % 31) as f32 - 15.0) * 0.07)
                .collect();
            let k_init: Vec<f32> = (0..(nkv * hd) as usize)
                .map(|i| (((i + p as usize * 23) % 29) as f32 - 14.0) * 0.08)
                .collect();
            let v_init: Vec<f32> = (0..(nkv * hd) as usize)
                .map(|i| (((i + p as usize * 19) % 27) as f32 - 13.0) * 0.06)
                .collect();

            d_q_f16.upload_f32_into(&q_init)?;
            d_k_f16.upload_f32_into(&k_init)?;
            d_q_q8.upload_f32_into(&q_init)?;
            d_k_q8.upload_f32_into(&k_init)?;
            d_v.upload_f32_into(&v_init)?;

            let iop_u64 = (p as u64) | (((p + 1) as u64) << 32);
            let d_iop_step = ctx.upload_bytes(&iop_u64.to_le_bytes())?;

            kernels.qk_rope_kv(
                &stream,
                d_q_f16.ptr,
                d_k_f16.ptr,
                d_v.ptr,
                d_qw.ptr,
                d_kw.ptr,
                d_kc_f16.ptr,
                d_vc_f16.ptr,
                d_iop_step.ptr,
                nq,
                nkv,
                hd,
                max_seq,
                theta,
                eps,
            )?;

            let mut pq = d_q_q8.ptr;
            let mut pk = d_k_q8.ptr;
            let mut pv = d_v.ptr;
            let mut pqw = d_qw.ptr;
            let mut pkw = d_kw.ptr;
            let mut pkc = d_kc_q8.ptr;
            let mut pvc = d_vc_q8.ptr;
            let mut piop = d_iop_step.ptr;
            let mut pnq = nq;
            let mut pnkv = nkv;
            let mut phd = hd;
            let mut pms = max_seq;
            let mut ptheta = theta;
            let mut peps = eps;
            let mut params = [
                &mut pq as *mut u64 as *mut c_void,
                &mut pk as *mut u64 as *mut c_void,
                &mut pv as *mut u64 as *mut c_void,
                &mut pqw as *mut u64 as *mut c_void,
                &mut pkw as *mut u64 as *mut c_void,
                &mut pkc as *mut u64 as *mut c_void,
                &mut pvc as *mut u64 as *mut c_void,
                &mut piop as *mut u64 as *mut c_void,
                &mut pnq as *mut u32 as *mut c_void,
                &mut pnkv as *mut u32 as *mut c_void,
                &mut phd as *mut u32 as *mut c_void,
                &mut pms as *mut u32 as *mut c_void,
                &mut ptheta as *mut f32 as *mut c_void,
                &mut peps as *mut f32 as *mut c_void,
            ];
            unsafe {
                fn_qk8.launch((nq + nkv, 1, 1), (hd / 2, 1, 1), 0, stream.stream, &mut params)?;
            }
            stream.sync()?;
        }

        let iop_final = 3u64 | (4u64 << 32);
        let d_iop = ctx.upload_bytes(&iop_final.to_le_bytes())?;
        let part_elems = n_splits as usize * nkv as usize * ng as usize * (hd as usize + 2);
        let d_part_f16 = ctx.alloc_f32(part_elems)?;
        let d_part_q8 = ctx.alloc_f32(part_elems)?;
        let d_out_f16 = ctx.alloc_f32(nq as usize * hd as usize)?;
        let d_out_q8 = ctx.alloc_f32(nq as usize * hd as usize)?;

        kernels.gqa_attn_group(
            &stream,
            d_q_f16.ptr,
            d_kc_f16.ptr,
            d_vc_f16.ptr,
            d_part_f16.ptr,
            nq,
            nkv,
            hd,
            max_seq,
            d_iop.ptr,
            n_splits,
            inv_sd,
        )?;
        kernels.gqa_merge(&stream, d_out_f16.ptr, d_part_f16.ptr, nq, nkv, hd, n_splits)?;

        let mut pq = d_q_q8.ptr;
        let mut pkc = d_kc_q8.ptr;
        let mut pvc = d_vc_q8.ptr;
        let mut ppart = d_part_q8.ptr;
        let mut pnq = nq;
        let mut pnkv = nkv;
        let mut phd = hd;
        let mut pms = max_seq;
        let mut piop = d_iop.ptr;
        let mut pns = n_splits;
        let mut pinv = inv_sd;
        let mut params = [
            &mut pq as *mut u64 as *mut c_void,
            &mut pkc as *mut u64 as *mut c_void,
            &mut pvc as *mut u64 as *mut c_void,
            &mut ppart as *mut u64 as *mut c_void,
            &mut pnq as *mut u32 as *mut c_void,
            &mut pnkv as *mut u32 as *mut c_void,
            &mut phd as *mut u32 as *mut c_void,
            &mut pms as *mut u32 as *mut c_void,
            &mut piop as *mut u64 as *mut c_void,
            &mut pns as *mut u32 as *mut c_void,
            &mut pinv as *mut f32 as *mut c_void,
        ];
        unsafe {
            fn_gaq8.launch((nkv, n_splits, 1), (256, 1, 1), 0, stream.stream, &mut params)?;
        }
        kernels.gqa_merge(&stream, d_out_q8.ptr, d_part_q8.ptr, nq, nkv, hd, n_splits)?;
        stream.sync()?;

        let out_f16 = d_out_f16.download_f32(nq as usize * hd as usize)?;
        let out_q8 = d_out_q8.download_f32(nq as usize * hd as usize)?;
        let err = max_abs_err(&out_f16, &out_q8);
        assert!(err < 1e-2, "qk_rope_kv_q8 + gqa_attn_gqa_q8 err={err}");
        println!("  [PASS] qk_rope_kv_q8+gqa_q8  max_abs_err = {err:.2e}");
    }

    // 24. PinnedDevBuf UVA host-mapped read via rmsnorm
    {
        let n = 256usize;
        let mut pbuf = ctx.alloc_pinned_dev(n * 4)?;
        let x: Vec<f32> = (0..n).map(|i| ((i % 37) as f32 - 18.0) * 0.05).collect();
        {
            let dst = pbuf.as_mut_slice();
            for (i, &v) in x.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let w: Vec<f32> = (0..n).map(|i| 0.5 + (i % 11) as f32 * 0.1).collect();
        let eps = 1e-5f32;
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (n as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        let cpu_out: Vec<f32> = x.iter().zip(w.iter()).map(|(&a, &b)| a * inv_rms * b).collect();

        let d_w = ctx.upload_f32(&w)?;
        let d_out = ctx.alloc_f32(n)?;
        kernels.rmsnorm(&stream, d_out.ptr, pbuf.dev_ptr, d_w.ptr, n as u32, eps)?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(n)?;
        let err = max_abs_err(&cpu_out, &gpu_out);
        assert!(err < 1e-5, "PinnedDevBuf rmsnorm err={err}");
        println!("  [PASS] PinnedDevBuf UVA      max_abs_err = {err:.2e}");
    }

    // 25. vec_add_f32 + vec_copy_f32 + weighted_add_f32 (n=1030: v4 path + scalar tail)
    {
        let n = 1030usize;
        let a: Vec<f32> = (0..n).map(|i| ((i % 41) as f32 - 20.0) * 0.1).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i % 37) as f32 - 18.0) * 0.08).collect();
        let cpu_add: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect();

        let d_a = ctx.upload_f32(&a)?;
        let d_b = ctx.upload_f32(&b)?;
        let d_out = ctx.alloc_f32(n)?;
        kernels.vec_add(&stream, d_out.ptr, d_a.ptr, d_b.ptr, n as u32)?;
        stream.sync()?;
        let gpu_add = d_out.download_f32(n)?;
        let aerr = max_abs_err(&cpu_add, &gpu_add);
        assert!(aerr < 1e-6, "vec_add_f32 err={aerr}");

        // vec_copy_f32: exact copy
        d_out.upload_f32_into(&vec![f32::NAN; n])?;
        kernels.vec_copy(&stream, d_out.ptr, d_a.ptr, n as u32)?;
        stream.sync()?;
        let gpu_copy = d_out.download_f32(n)?;
        let cerr = max_abs_err(&a, &gpu_copy);
        assert!(cerr == 0.0, "vec_copy_f32 err={cerr}");

        // weighted_add_f32: out += w * src  (out pre-filled)
        let src: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.07).collect();
        let init: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
        let wgt = 0.37f32;
        let cpu_w: Vec<f32> = init
            .iter()
            .zip(src.iter())
            .map(|(&o, &s)| wgt.mul_add(s, o))
            .collect();
        d_out.upload_f32_into(&init)?;
        let d_src = ctx.upload_f32(&src)?;
        kernels.weighted_add(&stream, d_out.ptr, d_src.ptr, wgt, n as u32)?;
        stream.sync()?;
        let gpu_w = d_out.download_f32(n)?;
        let werr = max_abs_err(&cpu_w, &gpu_w);
        assert!(werr < 1e-6, "weighted_add_f32 err={werr}");
        println!("  [PASS] vec_add+copy+w_add   add={aerr:.2e} copy={cerr:.2e} w={werr:.2e}");
    }

    // 26. token_count_bump + iop_step_bump + store_tok_at (exact integer kernels)
    {
        let tok = 77u32;
        let packed = (0x4000_0000u64 << 32) | ((!tok) as u64);
        let d_tok = ctx.upload_bytes(&packed.to_le_bytes())?;
        let d_counts = ctx.alloc_bytes(128 * 4)?;
        d_counts.zero()?;
        kernels.token_count_bump(&stream, d_counts.ptr, d_tok.ptr)?;
        kernels.token_count_bump(&stream, d_counts.ptr, d_tok.ptr)?;
        stream.sync()?;
        let counts = d_counts.download_u32(128)?;
        assert_eq!(counts[tok as usize], 2, "token_count_bump counts[{tok}]");
        assert!(counts.iter().enumerate().all(|(i, &c)| i == tok as usize || c == 0),
            "token_count_bump touched wrong slot");

        // iop_step_bump: pos and seq_len both += 1
        let d_iop = ctx.upload_bytes(&(10u64 | (11u64 << 32)).to_le_bytes())?;
        kernels.iop_step_bump(&stream, d_iop.ptr)?;
        kernels.iop_step_bump(&stream, d_iop.ptr)?;
        stream.sync()?;
        let iop = d_iop.download_u32(2)?;
        assert_eq!(iop, vec![12, 13], "iop_step_bump expected [12,13], got {iop:?}");

        // store_tok_at: ring[idx] = !u32(tok_dev); tok_dev holds !tok -> ring gets tok
        let d_ring = ctx.alloc_bytes(8 * 4)?;
        d_ring.zero()?;
        let d_tdev = ctx.upload_bytes(&(!tok).to_le_bytes())?;
        kernels.store_tok_at(&stream, d_ring.ptr, d_tdev.ptr, 5)?;
        stream.sync()?;
        let ring = d_ring.download_u32(8)?;
        assert_eq!(ring[5], tok, "store_tok_at ring[5] expected {tok}, got {}", ring[5]);
        assert!(ring.iter().enumerate().all(|(i, &v)| i == 5 || v == 0),
            "store_tok_at touched wrong slot");
        println!("  [PASS] token_count+iop_bump+store_tok tok={tok} iop={iop:?}");
    }

    // 27. tok_step_epilogue (fused): src->tok_dev, ring[idx]=tok, src=0, iop+=1
    {
        let tok = 123u32;
        let packed = (0x4000_0000u64 << 32) | ((!tok) as u64);
        let d_src = ctx.upload_bytes(&packed.to_le_bytes())?;
        let d_tdev = ctx.alloc_bytes(8)?;
        d_tdev.zero()?;
        let d_ring = ctx.alloc_bytes(8 * 4)?;
        d_ring.zero()?;
        let d_iop = ctx.upload_bytes(&(20u64 | (21u64 << 32)).to_le_bytes())?;

        kernels.tok_step_epilogue(&stream, d_src.ptr, d_tdev.ptr, d_ring.ptr, 2, d_iop.ptr)?;
        stream.sync()?;

        assert_eq!(d_src.download_u32(2)?, vec![0, 0], "epilogue did not reset src");
        assert_eq!(d_tdev.download_u32(2)?, vec![(packed & 0xffff_ffff) as u32, (packed >> 32) as u32],
            "epilogue tok_dev mismatch");
        let ring = d_ring.download_u32(8)?;
        assert_eq!(ring[2], tok, "epilogue ring[2] expected {tok}, got {}", ring[2]);
        assert!(ring.iter().enumerate().all(|(i, &v)| i == 2 || v == 0),
            "epilogue touched wrong ring slot");
        assert_eq!(d_iop.download_u32(2)?, vec![21, 22], "epilogue iop bump");
        println!("  [PASS] tok_step_epilogue     tok={tok} iop=[21,22]");
    }

    // 28. embed_q4_k_f32 + embed_q4_k_iop + iop_step_bump (raw Q4_K, 144B/256 elems)
    {
        let rows = 8usize;
        let cols = 512usize;
        let nb = cols / 256; // 2 superblocks per row

        // Deterministic pseudo-random Q4_K blocks; d/dmin kept small+finite.
        let mut wq4k = vec![0u8; rows * nb * 144];
        let mut st = 0x9E3779B97F4A7C15u64;
        for row in 0..rows {
            for s in 0..nb {
                let blk = &mut wq4k[(row * nb + s) * 144..(row * nb + s + 1) * 144];
                blk[0..2].copy_from_slice(&f32_to_f16(0.02 + row as f32 * 0.001).to_le_bytes());
                blk[2..4].copy_from_slice(&f32_to_f16(0.008).to_le_bytes());
                for b in blk[4..].iter_mut() {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    *b = (st >> 32) as u8;
                }
            }
        }
        let cpu_embed = |tok: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; cols];
            for s in 0..nb {
                dequant::dequant_q4_k_block(
                    &wq4k[(tok * nb + s) * 144..(tok * nb + s + 1) * 144],
                    &mut out[s * 256..(s + 1) * 256],
                );
            }
            out
        };

        let d_w = ctx.upload_bytes(&wq4k)?;

        // embed_q4_k_f32: tok_dev u32 = !tok
        let tok = 5usize;
        let d_tok = ctx.upload_bytes(&(!(tok as u32)).to_le_bytes())?;
        let d_out = ctx.alloc_f32(cols)?;
        kernels.embed_q4_k(&stream, d_out.ptr, d_w.ptr, d_tok.ptr, cols as u32)?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(cols)?;
        let err = max_abs_err(&cpu_embed(tok), &gpu_out);
        assert!(err < 1e-6, "embed_q4_k_f32 err={err}");

        // embed_q4_k_iop: toks[iop.pos - base], inverted u32 ids; iop advances via bump
        let toks = [1u32, 2, 3, 4];
        let toks_inv: Vec<u8> = toks.iter().flat_map(|t| (!t).to_le_bytes()).collect();
        let d_toks = ctx.upload_bytes(&toks_inv)?;
        let base = 5u32;
        let d_iop = ctx.upload_bytes(&(7u64 | (9u64 << 32)).to_le_bytes())?; // pos=7 -> idx=2 -> tok 33
        kernels.embed_q4_k_iop(&stream, d_out.ptr, d_w.ptr, d_toks.ptr, d_iop.ptr, cols as u32, base)?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(cols)?;
        let err1 = max_abs_err(&cpu_embed(3), &gpu_out);
        assert!(err1 < 1e-6, "embed_q4_k_iop pos7 err={err1}");

        // bump iop -> pos=8 -> idx=3 -> tok 44; also verifies iop_step_bump on real iop
        kernels.iop_step_bump(&stream, d_iop.ptr)?;
        kernels.embed_q4_k_iop(&stream, d_out.ptr, d_w.ptr, d_toks.ptr, d_iop.ptr, cols as u32, base)?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(cols)?;
        let err2 = max_abs_err(&cpu_embed(4), &gpu_out);
        assert!(err2 < 1e-6, "embed_q4_k_iop pos8 err={err2}");
        assert_eq!(d_iop.download_u32(2)?, vec![8, 10], "iop after bump");
        println!("  [PASS] embed_q4_k_f32+iop    f32={err:.2e} iop1={err1:.2e} iop2={err2:.2e}");
    }

    // 29. quant_gemv_q4_fwb_mrp_splitk_add (FIREWEB_SPLITK path), split_k = 2 and 4
    {
        for &split_k in &[2u32, 4] {
            let rows = 64u32;
            let cols = 512u32;
            let w_f32: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i * 7 + 3) % 19) as f32 * 0.02 - 0.18)
                .collect();
            let x: Vec<f32> = (0..cols as usize)
                .map(|i| ((i * 13 + 5) % 23) as f32 * 0.04 - 0.44)
                .collect();
            let init: Vec<f32> = (0..rows as usize)
                .map(|r| ((r % 11) as f32 - 5.0) * 0.3)
                .collect();
            let q4 = quantize_q4_fwb(&w_f32);
            let w_deq = dequantize_q4_fwb(&q4, (rows * cols) as usize);
            let packed = repack_q4_fwb_mrp(&q4, rows as usize, cols as usize);
            let mut cpu_y = init.clone();
            for r in 0..rows as usize {
                cpu_y[r] += w_deq[r * cols as usize..(r + 1) * cols as usize]
                    .iter()
                    .zip(&x)
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>();
            }

            let d_w = ctx.upload_bytes(&packed)?;
            let d_x = ctx.upload_f32(&x)?;
            let d_y = ctx.alloc_f32(rows as usize)?;
            d_y.upload_f32_into(&init)?;
            kernels.gemv_q4_fwb_mrp_splitk_add(
                &stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols, split_k,
            )?;
            stream.sync()?;
            let gpu_y = d_y.download_f32(rows as usize)?;
            let err = max_abs_err(&cpu_y, &gpu_y);
            assert!(err < 0.05, "splitk_add sk={split_k} err={err}");
            println!("  [PASS] gemv_splitk_add      split_k={split_k} max_abs_err = {err:.2e}");
        }
    }

    // 30. rmsnorm_rows_f32 (batched, strided) + vec_copy already covered above
    {
        let n = 1030usize; // v4 + tail, smem path (n <= 4096)
        let m = 3usize;
        let xs = 1100usize; // xs*4 % 16 == 0 (v4 alignment)
        let ys = 1052usize; // ys*4 % 16 == 0
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..m * xs)
            .map(|i| ((i % 43) as f32 - 21.0) * 0.04)
            .collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();

        let mut cpu_out = vec![0.0f32; m * ys];
        for r in 0..m {
            let row = &x[r * xs..r * xs + n];
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / (n as f32);
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for i in 0..n {
                cpu_out[r * ys + i] = row[i] * inv_rms * w[i];
            }
        }

        let d_x = ctx.upload_f32(&x)?;
        let d_w = ctx.upload_f32(&w)?;
        let d_out = ctx.alloc_f32(m * ys)?;
        d_out.zero()?;
        kernels.rmsnorm_rows(
            &stream, d_out.ptr, d_x.ptr, d_w.ptr,
            n as u32, eps, m as u32, xs as u32, ys as u32,
        )?;
        stream.sync()?;
        let gpu_out = d_out.download_f32(m * ys)?;
        // compare only the written n elements per row (rest stays 0)
        let mut err = 0.0f32;
        for r in 0..m {
            err = err.max(max_abs_err(&cpu_out[r * ys..r * ys + n], &gpu_out[r * ys..r * ys + n]));
        }
        assert!(err < 1e-4, "rmsnorm_rows_f32 err={err}");
        println!("  [PASS] rmsnorm_rows_f32    m={m} n={n} max_abs_err = {err:.2e}");
    }

    // 31. gemm_q4_fwb_mrp_m{4,8,16} batched prefill GEMM vs CPU dequant reference
    {
        let rows = 64u32;
        let cols = 512u32;
        for &(mk, m) in &[(4u32, 3u32), (8, 5), (16, 9)] {
            let w_f32: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| ((i * 7 + 3 + mk as usize) % 19) as f32 * 0.02 - 0.18)
                .collect();
            // x buffer sized for the full unrolled M (padded tokens are read but not stored)
            let x: Vec<f32> = (0..(mk as usize * cols as usize))
                .map(|i| ((i * 13 + 5) % 23) as f32 * 0.04 - 0.44)
                .collect();
            let q4 = quantize_q4_fwb(&w_f32);
            let w_deq = dequantize_q4_fwb(&q4, (rows * cols) as usize);
            let packed = repack_q4_fwb_mrp(&q4, rows as usize, cols as usize);

            let mut cpu_y = vec![0.0f32; (m as usize) * (rows as usize)];
            for t in 0..m as usize {
                for r in 0..rows as usize {
                    cpu_y[t * rows as usize + r] = w_deq
                        [r * cols as usize..(r + 1) * cols as usize]
                        .iter()
                        .zip(&x[t * cols as usize..(t + 1) * cols as usize])
                        .map(|(&a, &b)| a * b)
                        .sum();
                }
            }

            let d_w = ctx.upload_bytes(&packed)?;
            let d_x = ctx.upload_f32(&x)?;
            let d_y = ctx.alloc_f32((mk as usize) * (rows as usize))?;
            d_y.zero()?;
            kernels.gemm_q4_fwb_mrp_batch(
                &stream, mk, d_y.ptr, d_w.ptr, d_x.ptr,
                rows, cols, 0, m,
                rows as u64, cols as u64, rows as u64,
            )?;
            stream.sync()?;
            let gpu_y = d_y.download_f32((mk as usize) * (rows as usize))?;
            let mut err = 0.0f32;
            for t in 0..m as usize {
                err = err.max(max_abs_err(
                    &cpu_y[t * rows as usize..(t + 1) * rows as usize],
                    &gpu_y[t * rows as usize..(t + 1) * rows as usize],
                ));
            }
            assert!(err < 1e-3, "gemm_m{mk} m={m} err={err}");
            println!("  [PASS] gemm_q4_fwb_mrp_m{mk:<2} m={m:<2} max_abs_err = {err:.2e}");
        }
    }

    // 32. quant_gemv_q4_fwb_mrp_swiglu: fused SwiGLU->wdown must be BIT-EXACT
    //     vs swiglu_f32 + quant_gemv_q4_fwb_mrp (same approx ops, same order).
    {
        let rows = 64u32;
        let cols = 512u32; // n_super = 2
        let w_f32: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| ((i * 7 + 3) % 19) as f32 * 0.02 - 0.18)
            .collect();
        let gate: Vec<f32> = (0..cols as usize)
            .map(|i| ((i * 13 + 5) % 23) as f32 * 0.04 - 2.0)
            .collect();
        let up: Vec<f32> = (0..cols as usize)
            .map(|i| ((i * 17 + 1) % 29) as f32 * 0.03 - 1.5)
            .collect();
        let q4 = quantize_q4_fwb(&w_f32);
        let packed = repack_q4_fwb_mrp(&q4, rows as usize, cols as usize);

        let d_w = ctx.upload_bytes(&packed)?;
        let d_gate = ctx.upload_f32(&gate)?;
        let d_up = ctx.upload_f32(&up)?;
        // reference: materialize swiglu output, then plain mrp GEMV
        let d_swi = ctx.alloc_f32(cols as usize)?;
        kernels.swiglu(&stream, d_swi.ptr, d_gate.ptr, d_up.ptr, cols)?;
        let d_y_ref = ctx.alloc_f32(rows as usize)?;
        kernels.gemv_q4_fwb_mrp(&stream, d_y_ref.ptr, d_w.ptr, d_swi.ptr, rows, cols, 0)?;
        // fused: swiglu inside the GEMV x-path
        let d_y = ctx.alloc_f32(rows as usize)?;
        kernels.gemv_q4_fwb_mrp_swiglu(
            &stream, d_y.ptr, d_w.ptr, d_gate.ptr, d_up.ptr, rows, cols, 0,
        )?;
        stream.sync()?;
        let y_ref = d_y_ref.download_f32(rows as usize)?;
        let y_fused = d_y.download_f32(rows as usize)?;
        let err = max_abs_err(&y_ref, &y_fused);
        assert!(err == 0.0, "swiglu-mrp vs swiglu+mrp not bit-exact: err={err}");
        println!("  [PASS] gemv_mrp_swiglu      max_abs_err = {err:.2e} (bit-exact)");
    }

    // 33. quant_gemv_q4_fwb_mrp_dp4a_batch (batched prefill dp4a) vs per-token
    //     quantize_q8_1 + dp4a GEMV — must be BIT-EXACT per token.
    {
        let rows = 64u32;
        let cols = 512u32;
        let m = 2u32;
        let qx_bpt = ((cols / 256) * 512) as u64;
        let w_f32: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| ((i * 7 + 3) % 19) as f32 * 0.02 - 0.18)
            .collect();
        let x: Vec<f32> = (0..(m as usize * cols as usize))
            .map(|i| ((i * 13 + 5) % 23) as f32 * 0.04 - 0.44)
            .collect();
        let q4 = quantize_q4_fwb(&w_f32);
        let packed = repack_q4_fwb_mrp(&q4, rows as usize, cols as usize);

        let d_w = ctx.upload_bytes(&packed)?;
        let d_x = ctx.upload_f32(&x)?;
        // batched: one quantize + one dp4a_batch GEMM for m tokens
        let d_qx_b = ctx.alloc_bytes(m as usize * qx_bpt as usize)?;
        kernels.quantize_q8_1(
            &stream, d_qx_b.ptr, d_x.ptr, cols, m, qx_bpt, (cols * 4) as u64,
        )?;
        let d_y_b = ctx.alloc_f32(m as usize * rows as usize)?;
        kernels.gemv_q4_fwb_mrp_dp4a_batch(
            &stream, d_y_b.ptr, d_w.ptr, d_qx_b.ptr, rows, cols, 0, m,
            (rows * 4) as u64, qx_bpt, 0,
        )?;
        // reference: per-token quantize + dp4a
        let d_qx1 = ctx.alloc_bytes(qx_bpt as usize)?;
        let mut y_ref = vec![0.0f32; m as usize * rows as usize];
        for t in 0..m as usize {
            let xt = d_x.ptr + (t * cols as usize * 4) as u64;
            kernels.quantize_q8_1(&stream, d_qx1.ptr, xt, cols, 1, 0, 0)?;
            let yt = ctx.alloc_f32(rows as usize)?;
            kernels.gemv_q4_fwb_mrp_dp4a(
                &stream, yt.ptr, d_w.ptr, d_qx1.ptr, rows, cols, 0,
            )?;
            let row = yt.download_f32(rows as usize)?;
            y_ref[t * rows as usize..(t + 1) * rows as usize].copy_from_slice(&row);
        }
        stream.sync()?;
        let y_b = d_y_b.download_f32(m as usize * rows as usize)?;
        let err = max_abs_err(&y_ref, &y_b);
        assert!(err == 0.0, "dp4a_batch vs per-token dp4a not bit-exact: err={err}");
        println!("  [PASS] gemv_dp4a_batch     m={m} max_abs_err = {err:.2e} (bit-exact)");
    }

    Ok(())
}

fn bench_microkernels(ctx: &CudaContext, kernels: &Kernels<'_>) -> Result<(), String> {
    let stream = ctx.create_stream()?;
    let ev0 = ctx.create_event()?;
    let ev1 = ctx.create_event()?;
    let iters = 200;

    // Q4_0 GEMV (4096 x 4096) — typical 7B/8B projection
    {
        let rows = 4096u32;
        let cols = 4096u32;
        let bytes_w = (rows as usize) * (cols as usize / 32) * Q4_0_BYTES;
        let d_w = ctx.alloc_bytes(bytes_w)?;
        let d_x = ctx.alloc_f32(cols as usize)?;
        let d_y = ctx.alloc_f32(rows as usize)?;

        for _ in 0..20 {
            kernels.gemv_q4_0(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols)?;
        }
        stream.record(&ev0)?;
        for _ in 0..iters {
            kernels.gemv_q4_0(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols)?;
        }
        stream.record(&ev1)?;
        ev1.sync()?;
        let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? / (iters as f32);
        let total_bytes = (bytes_w + cols as usize * 4 + rows as usize * 4) as f64;
        let bw_gb_s = total_bytes / (ms as f64 * 1e-3) / 1e9;
        let flops = (2.0 * rows as f64 * cols as f64) / (ms as f64 * 1e-3) / 1e9;
        println!(
            "  Q4_0 GEMV (4096x4096):   {ms:.4} ms  | {bw_gb_s:6.2} GB/s ({:.1}% peak) | {flops:6.2} GFLOP/s",
            100.0 * bw_gb_s / ctx.info.theoretical_bandwidth_gb_s()
        );
    }

    // Q4_FWB Coalesced GEMV (4096 x 4096) — FireWeb .fwb superblock
    {
        let rows = 4096u32;
        let cols = 4096u32;
        let bytes_w = (rows as usize) * (cols as usize / 256) * Q4_FWB_BYTES;
        let d_w = ctx.alloc_bytes(bytes_w)?;
        let d_x = ctx.alloc_f32(cols as usize)?;
        let d_y = ctx.alloc_f32(rows as usize)?;

        for _ in 0..20 {
            kernels.gemv_q4_fwb(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols)?;
        }
        stream.record(&ev0)?;
        for _ in 0..iters {
            kernels.gemv_q4_fwb(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols)?;
        }
        stream.record(&ev1)?;
        ev1.sync()?;
        let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? / (iters as f32);
        let total_bytes = (bytes_w + cols as usize * 4 + rows as usize * 4) as f64;
        let bw_gb_s = total_bytes / (ms as f64 * 1e-3) / 1e9;
        let flops = (2.0 * rows as f64 * cols as f64) / (ms as f64 * 1e-3) / 1e9;
        println!(
            "  Q4_FWB GEMV (4096x4096):  {ms:.4} ms  | {bw_gb_s:6.2} GB/s ({:.1}% peak) | {flops:6.2} GFLOP/s",
            100.0 * bw_gb_s / ctx.info.theoretical_bandwidth_gb_s()
        );

        for _ in 0..20 {
            kernels.gemv_q4_fwb_mr(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols)?;
        }
        stream.record(&ev0)?;
        for _ in 0..iters {
            kernels.gemv_q4_fwb_mr(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols)?;
        }
        stream.record(&ev1)?;
        ev1.sync()?;
        let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? / (iters as f32);
        let bw_gb_s = total_bytes / (ms as f64 * 1e-3) / 1e9;
        let flops = (2.0 * rows as f64 * cols as f64) / (ms as f64 * 1e-3) / 1e9;
        println!(
            "  Q4_FWB GEMV v2 (4096x4096): {ms:.4} ms  | {bw_gb_s:6.2} GB/s ({:.1}% peak) | {flops:6.2} GFLOP/s",
            100.0 * bw_gb_s / ctx.info.theoretical_bandwidth_gb_s()
        );

        for _ in 0..20 {
            kernels.gemv_q4_fwb_mrp(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols, 0)?;
        }
        stream.record(&ev0)?;
        for _ in 0..iters {
            kernels.gemv_q4_fwb_mrp(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols, 0)?;
        }
        stream.record(&ev1)?;
        ev1.sync()?;
        let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? / (iters as f32);
        let bw_gb_s = total_bytes / (ms as f64 * 1e-3) / 1e9;
        println!(
            "  Q4_FWB GEMV mrp (4096x4096): {ms:.4} ms  | {bw_gb_s:6.2} GB/s ({:.1}% peak)",
            100.0 * bw_gb_s / ctx.info.theoretical_bandwidth_gb_s()
        );
    }

    // Q8_0 GEMV (4096 x 4096)
    {
        let rows = 4096u32;
        let cols = 4096u32;
        let bytes_w = (rows as usize) * (cols as usize / 32) * Q8_0_BYTES;
        let d_w = ctx.alloc_bytes(bytes_w)?;
        let d_x = ctx.alloc_f32(cols as usize)?;
        let d_y = ctx.alloc_f32(rows as usize)?;

        for _ in 0..20 {
            kernels.gemv_q8_0(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols)?;
        }
        stream.record(&ev0)?;
        for _ in 0..iters {
            kernels.gemv_q8_0(&stream, d_y.ptr, d_w.ptr, d_x.ptr, rows, cols)?;
        }
        stream.record(&ev1)?;
        ev1.sync()?;
        let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? / (iters as f32);
        let total_bytes = (bytes_w + cols as usize * 4 + rows as usize * 4) as f64;
        let bw_gb_s = total_bytes / (ms as f64 * 1e-3) / 1e9;
        println!(
            "  Q8_0 GEMV (4096x4096):   {ms:.4} ms  | {bw_gb_s:6.2} GB/s ({:.1}% peak)",
            100.0 * bw_gb_s / ctx.info.theoretical_bandwidth_gb_s()
        );
    }

    // GQA Attention (32 Q heads, 8 KV heads, head_dim=128, seq_len=1024)
    {
        let nq = 32u32;
        let nkv = 8u32;
        let hd = 128u32;
        let max_seq = 2048u32;
        let seq_len = 1024u32;
        let d_q = ctx.alloc_f32((nq * hd) as usize)?;
        let d_out = ctx.alloc_f32((nq * hd) as usize)?;
        let d_kc = ctx.alloc_bytes((nkv * max_seq * hd) as usize * 2)?;
        let d_vc = ctx.alloc_bytes((nkv * max_seq * hd) as usize * 2)?;
        // gqa_attention_f16 reads seq_len from iop ([pos|seq_len<<32]).
        let iop_bytes = (0u64 | ((seq_len as u64) << 32)).to_le_bytes();
        let d_iop = ctx.upload_bytes(&iop_bytes)?;

        for _ in 0..20 {
            kernels.gqa_attention(&stream, d_out.ptr, d_q.ptr, d_kc.ptr, d_vc.ptr, nq, nkv, hd, max_seq, d_iop.ptr, 1.0 / 128.0f32.sqrt())?;
        }
        stream.record(&ev0)?;
        for _ in 0..iters {
            kernels.gqa_attention(&stream, d_out.ptr, d_q.ptr, d_kc.ptr, d_vc.ptr, nq, nkv, hd, max_seq, d_iop.ptr, 1.0 / 128.0f32.sqrt())?;
        }
        stream.record(&ev1)?;
        ev1.sync()?;
        let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? / (iters as f32);
        let kv_bytes = 2.0 * (nkv as f64) * (seq_len as f64) * (hd as f64) * 2.0;
        let bw_gb_s = kv_bytes / (ms as f64 * 1e-3) / 1e9;
        println!("  GQA Attn (seq=1024, 32Q/8KV): {ms:.4} ms | {bw_gb_s:6.2} GB/s");
    }

    // Pinned Host -> GPU Async PCIe DMA (simulating cold MoE expert / layer streaming)
    {
        let xfer_bytes = 64 * 1024 * 1024; // 64 MiB chunk
        let mut h_pinned = ctx.alloc_pinned(xfer_bytes)?;
        h_pinned.as_mut_slice().fill(0x55);
        let d_dst = ctx.alloc_bytes(xfer_bytes)?;

        for _ in 0..3 {
            d_dst.upload_async(&h_pinned, xfer_bytes, &stream)?;
        }
        stream.record(&ev0)?;
        for _ in 0..20 {
            d_dst.upload_async(&h_pinned, xfer_bytes, &stream)?;
        }
        stream.record(&ev1)?;
        ev1.sync()?;
        let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? / 20.0;
        let bw_gb_s = (xfer_bytes as f64) / (ms as f64 * 1e-3) / 1e9;
        println!("  Pinned H2D PCIe DMA (64 MiB): {ms:.4} ms | {bw_gb_s:6.2} GB/s");
    }

    Ok(())
}

fn bench_transformer(
    ctx: &CudaContext,
    kernels: &Kernels<'_>,
    cfg: TransformerConfig,
    tokens: usize,
) -> Result<(), String> {
    let engine = TransformerEngine::allocate_synthetic(ctx, cfg)?;
    let stream = ctx.create_stream()?;
    let ev0 = ctx.create_event()?;
    let ev1 = ctx.create_event()?;

    // Warmup
    for _ in 0..5 {
        engine.forward_token(kernels, &stream, 64, 65)?;
    }
    stream.sync()?;

    // 1. Direct stream dispatch
    stream.record(&ev0)?;
    for t in 0..tokens {
        let pos = (64 + t) as u32;
        engine.forward_token(kernels, &stream, pos, pos + 1)?;
    }
    stream.record(&ev1)?;
    ev1.sync()?;
    let direct_ms = CudaEvent::elapsed_ms(&ev0, &ev1)?;
    let direct_tok_s = (tokens as f64) / (direct_ms as f64 * 1e-3);

    // 2. CUDA Graph replay (eliminates per-kernel CPU launch overhead)
    let graph = engine.capture_graph(kernels, &stream, 128, 129)?;
    for _ in 0..5 {
        graph.launch(&stream)?;
    }
    stream.sync()?;

    let t0 = Instant::now();
    stream.record(&ev0)?;
    for _ in 0..tokens {
        graph.launch(&stream)?;
    }
    stream.record(&ev1)?;
    ev1.sync()?;
    let graph_ms = CudaEvent::elapsed_ms(&ev0, &ev1)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let graph_tok_s = (tokens as f64) / (graph_ms as f64 * 1e-3);

    println!(
        "  {:<28} | Direct: {:6.2} tok/s ({:.2} ms/tok) | CUDA Graph: {:6.2} tok/s ({:.2} ms/tok, wall {:.2} ms)",
        cfg.name,
        direct_tok_s,
        direct_ms / tokens as f32,
        graph_tok_s,
        graph_ms / tokens as f32,
        wall_ms / tokens as f64,
    );
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: kern-rust-cuda run <model.fwb> [--tokens N] [--ids 1,2,3] [--seq N] [--threads N] [--rep-penalty F] [--no-repeat-ngram N]".into());
    }
    let model_path = std::path::PathBuf::from(&args[0]);
    let mut tokens = 32usize;
    let mut ids: Vec<u32> = vec![151643, 77091, 198, 6023, 151645]; // <|im_start|>user\n hello world<|im_end|>
    let mut max_seq = 4096u32;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut rep_penalty = 1.0f32;
    let mut no_repeat_ngram = 0u32;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tokens" => {
                tokens = args.get(i + 1).and_then(|s| s.parse().ok()).ok_or("--tokens needs N")?;
                i += 2;
            }
            "--ids" => {
                ids = args
                    .get(i + 1)
                    .ok_or("--ids needs comma list")?
                    .split(',')
                    .map(|s| s.trim().parse::<u32>().map_err(|e| format!("bad id: {e}")))
                    .collect::<Result<_, _>>()?;
                i += 2;
            }
            "--seq" | "--ctx" => {
                max_seq = args.get(i + 1).and_then(|s| s.parse().ok()).ok_or("--seq/--ctx needs N")?;
                i += 2;
            }
            "--threads" => {
                threads = args.get(i + 1).and_then(|s| s.parse().ok()).ok_or("--threads needs N")?;
                i += 2;
            }
            "--rep-penalty" => {
                rep_penalty = args.get(i + 1).and_then(|s| s.parse().ok()).ok_or("--rep-penalty needs F")?;
                i += 2;
            }
            "--no-repeat-ngram" => {
                no_repeat_ngram = args.get(i + 1).and_then(|s| s.parse().ok()).ok_or("--no-repeat-ngram needs N")?;
                i += 2;
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }

    let ctx = CudaContext::new(0)?;
    println!(
        "GPU: {} | VRAM: {:.2} GiB",
        ctx.info.name,
        ctx.info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let t_jit = Instant::now();
    let module = ctx.load_ptx(&ptx::all_ptx())?;
    let kernels = Kernels::from_module(&module)?;
    println!("PTX JIT: {:.2} ms", t_jit.elapsed().as_secs_f64() * 1000.0);

    let runner = run::load_model(&ctx, &model_path, max_seq, threads)?;
    runner.warmup_graphs(&kernels)?;
    let prof = std::env::var_os("FIREWEB_PROFILE").is_some();
    if prof {
        if let Ok((free, total)) = ctx.mem_info() {
            println!("PROFILE vram_after_load: {:.1} MiB used / {:.1} MiB total (embd_dev={}, embd_host={})",
                (total - free) as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0),
                runner.embd_dev.as_ref().map_or(0, |b| b.bytes / (1024 * 1024)),
                runner.embd_host_dev.as_ref().map_or(0, |b| b.len / (1024 * 1024)));
        }
    }

    println!("Prompt ids: {:?}", ids);
    let t0 = Instant::now();
    let out = run::generate(&ctx, &kernels, &runner, &ids, tokens, rep_penalty, no_repeat_ngram)?;
    let dt = t0.elapsed().as_secs_f64();
    if prof {
        if let Ok((free, total)) = ctx.mem_info() {
            println!("PROFILE vram_after_gen: {:.1} MiB used / {:.1} MiB total",
                (total - free) as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0));
        }
    }
    println!("Generated {} tokens in {:.2}s -> {:.2} tok/s", out.len(), dt, out.len() as f64 / dt);
    println!("ids: {:?}", out);
    Ok(())
}

/// Persistent serve mode: load model + JIT once, then answer REQ lines on
/// stdin so multi-turn clients skip the ~1-3s process+model-load cost per turn.
///
/// Protocol (stdout is protocol-clean; all diagnostics go to stderr):
///   -> READY                                  (once, after init)
///   -> REQ <max_new> <rep_penalty> <ngram> <id,id,...>
///   <- OK <n> <id> <id> ...                   (n generated ids, space-separated)
///   <- ERR <msg>
///   -> PING  -> PONG ;  -> QUIT -> clean exit ; EOF on stdin -> exit.
///
/// Per-request state is reset inside run::generate (rep-penalty counts, KDA
/// conv/SSM state, KV position via iop, ngram bans), so each REQ is an
/// independent prompt->decode call.
fn cmd_serve(args: &[String]) -> Result<(), String> {
    use std::io::{BufRead, BufReader, Write};

    if args.is_empty() {
        return Err("usage: kern-rust-cuda serve <model.fwb> [--seq N] [--threads N]".into());
    }
    let model_path = std::path::PathBuf::from(&args[0]);
    let mut max_seq = 4096u32;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seq" | "--ctx" => {
                max_seq = args.get(i + 1).and_then(|s| s.parse().ok()).ok_or("--seq/--ctx needs N")?;
                i += 2;
            }
            "--threads" => {
                threads = args.get(i + 1).and_then(|s| s.parse().ok()).ok_or("--threads needs N")?;
                i += 2;
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }

    let ctx = CudaContext::new(0)?;
    eprintln!(
        "GPU: {} | VRAM: {:.2} GiB",
        ctx.info.name,
        ctx.info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    let t_jit = Instant::now();
    let module = ctx.load_ptx(&ptx::all_ptx())?;
    let kernels = Kernels::from_module(&module)?;
    eprintln!("PTX JIT: {:.2} ms", t_jit.elapsed().as_secs_f64() * 1000.0);

    let runner = run::load_model(&ctx, &model_path, max_seq, threads)?;
    runner.warmup_graphs(&kernels)?;

    let stdin = std::io::stdin();
    let mut reader = BufReader::with_capacity(1 << 20, stdin.lock());
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    // NOTE: run::load_model prints load diagnostics to stdout; clients must
    // scan for the READY line rather than assuming the first line is protocol.
    writeln!(out, "READY").map_err(|e| format!("write READY: {e}"))?;
    out.flush().map_err(|e| format!("flush READY: {e}"))?;

    // Prefix-KV reuse: KV caches persist across requests on this Runner, so a
    // new prompt sharing a prefix with the previous prompt+generation can skip
    // re-prefilling it. Only safe for non-hybrid models (KDA conv/SSM state is
    // reset per call and cannot be reconstructed by skipping prefill).
    let kv_reuse_ok = runner.engine.hybrid.is_none();
    let mut kv_valid: Vec<u32> = Vec::new(); // token ids occupying KV positions 0..kv_valid.len()
    let mut kv_valid_len = 0usize;

    const MAX_LINE: usize = 64 * 1024 * 1024; // ~9M token ids; far beyond any real prompt
    let mut buf: Vec<u8> = Vec::with_capacity(1 << 16);
    loop {
        buf.clear();
        let n = reader
            .read_until(b'\n', &mut buf)
            .map_err(|e| format!("stdin read: {e}"))?;
        if n == 0 {
            return Ok(()); // EOF
        }
        let line = String::from_utf8_lossy(&buf);
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            continue;
        }
        if line.len() > MAX_LINE {
            writeln!(out, "ERR line too long").ok();
            out.flush().ok();
            continue;
        }
        let mut parts = line.splitn(5, ' ');
        let cmd = parts.next().unwrap_or("");
        let stream_toks = match cmd {
            "QUIT" | "EXIT" => return Ok(()),
            "PING" => {
                writeln!(out, "PONG").ok();
                out.flush().ok();
                continue;
            }
            "REQ" => false,
            "SREQ" => true,
            other => {
                writeln!(out, "ERR unknown command '{other}'").ok();
                out.flush().ok();
                continue;
            }
        };
        // REQ <max_new> <rep_penalty> <ngram> <comma-ids>
        let max_new_s = parts.next().unwrap_or("");
        let rep_s = parts.next().unwrap_or("");
        let ngram_s = parts.next().unwrap_or("");
        let ids_s = parts.next().unwrap_or("");
        let parsed = (|| -> Result<(usize, f32, u32, Vec<u32>), String> {
            let max_new: usize = max_new_s
                .parse()
                .map_err(|_| format!("bad max_new '{max_new_s}'"))?;
            let rep_penalty: f32 = rep_s
                .parse()
                .map_err(|_| format!("bad rep_penalty '{rep_s}'"))?;
            let ngram: u32 = ngram_s
                .parse()
                .map_err(|_| format!("bad ngram '{ngram_s}'"))?;
            let mut ids = Vec::new();
            if !ids_s.is_empty() {
                for tok in ids_s.split(',') {
                    let t = tok.trim();
                    if t.is_empty() {
                        continue;
                    }
                    ids.push(
                        t.parse::<u32>()
                            .map_err(|e| format!("bad token id '{t}': {e}"))?,
                    );
                }
            }
            if ids.is_empty() {
                return Err("empty prompt ids".into());
            }
            Ok((max_new, rep_penalty, ngram, ids))
        })();
        match parsed {
            Err(e) => {
                writeln!(out, "ERR {e}").ok();
                out.flush().ok();
                continue;
            }
            Ok((max_new, rep_penalty, ngram, ids)) => {
                let skip = if kv_reuse_ok {
                    ids.iter()
                        .zip(kv_valid.iter())
                        .take_while(|(a, b)| a == b)
                        .count()
                        .min(kv_valid_len)
                } else {
                    0
                };
                let gen_res = if stream_toks {
                    let mut stream_err = false;
                    let r = run::generate_prefixed_stream(
                        &ctx,
                        &kernels,
                        &runner,
                        &ids,
                        skip,
                        max_new,
                        rep_penalty,
                        ngram,
                        |tid| {
                            if !stream_err {
                                if writeln!(out, "TOK {tid}").and_then(|_| out.flush()).is_err() {
                                    stream_err = true;
                                }
                            }
                        },
                    );
                    if stream_err {
                        eprintln!("serve: client stream write failed");
                        return Ok(());
                    }
                    r
                } else {
                    run::generate_prefixed(&ctx, &kernels, &runner, &ids, skip, max_new, rep_penalty, ngram)
                };
                match gen_res {
                    Ok((r#gen, kv_len, decode_s)) => {
                        // KV now holds `ids` fully plus the leading generated
                        // tokens that were embedded before the loop ended.
                        kv_valid.clear();
                        kv_valid.extend_from_slice(&ids);
                        let embedded = (kv_len as usize).saturating_sub(ids.len());
                        kv_valid.extend(r#gen.iter().take(embedded));
                        kv_valid_len = kv_valid.len();
                        let tps = if decode_s > 0.0 {
                            r#gen.len() as f64 / decode_s
                        } else {
                            0.0
                        };
                        let mut line_out = String::with_capacity(r#gen.len() * 8 + 24);
                        line_out.push_str("OK ");
                        line_out.push_str(&r#gen.len().to_string());
                        line_out.push(' ');
                        line_out.push_str(&format!("{tps:.2}"));
                        for t in &r#gen {
                            line_out.push(' ');
                            line_out.push_str(&t.to_string());
                        }
                        line_out.push('\n');
                        if let Err(e) = out.write_all(line_out.as_bytes()).and_then(|_| out.flush()) {
                            eprintln!("serve: client write failed: {e}");
                            return Ok(());
                        }
                    }
                    Err(e) => {
                        let msg = e.replace('\n', " ");
                        writeln!(out, "ERR {msg}").ok();
                        out.flush().ok();
                    }
                }
            }
        }
    }
}

// TEMPORARY DEBUG REPRO: sweep seq_len x n_splits for gqa_attn_gqa_q8 vs f16 path.
// Usage: kern-rust-cuda repro-gqaq8 [seq_csv] [splits_csv] [hd]
fn repro_gqa_q8(args: &[String]) -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    let module = ctx.load_ptx(&ptx::all_ptx())?;
    let kernels = Kernels::from_module(&module)?;
    let stream = ctx.create_stream()?;

    let seqs: Vec<u32> = args
        .first()
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![64, 128, 256, 300, 512, 1024]);
    let splits_list: Vec<u32> = args
        .get(1)
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 4, 8]);
    let hd = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(128u32);

    let nq = 8u32;
    let nkv = 2u32;
    let theta = 10000.0f32;
    let eps = 1e-5f32;
    let ng = nq / nkv;
    let inv_sd = 1.0f32 / (hd as f32).sqrt();

    let qw: Vec<f32> = (0..hd as usize).map(|i| 0.6 + (i % 11) as f32 * 0.08).collect();
    let kw: Vec<f32> = (0..hd as usize).map(|i| 0.5 + (i % 13) as f32 * 0.07).collect();
    let d_qw = ctx.upload_f32(&qw)?;
    let d_kw = ctx.upload_f32(&kw)?;

    let d_q_f16 = ctx.alloc_f32((nq * hd) as usize)?;
    let d_k_f16 = ctx.alloc_f32((nkv * hd) as usize)?;
    let d_q_q8 = ctx.alloc_f32((nq * hd) as usize)?;
    let d_k_q8 = ctx.alloc_f32((nkv * hd) as usize)?;
    let d_v = ctx.alloc_f32((nkv * hd) as usize)?;

    for &seq in &seqs {
        let max_seq = seq;
        let f16_kv = (nkv * max_seq * hd * 2) as usize;
        let q8_kv = (nkv * max_seq * (hd / 32) * 34) as usize;
        let d_kc_f16 = ctx.alloc_bytes(f16_kv)?;
        let d_vc_f16 = ctx.alloc_bytes(f16_kv)?;
        let d_kc_q8 = ctx.alloc_bytes(q8_kv)?;
        let d_vc_q8 = ctx.alloc_bytes(q8_kv)?;

        for pos in 0..seq {
            let q_init: Vec<f32> = (0..(nq * hd) as usize)
                .map(|i| (((i * 7 + pos as usize * 13) % 31) as f32 - 15.0) * 0.07)
                .collect();
            let k_init: Vec<f32> = (0..(nkv * hd) as usize)
                .map(|i| (((i * 5 + pos as usize * 11) % 29) as f32 - 14.0) * 0.08)
                .collect();
            let v_init: Vec<f32> = (0..(nkv * hd) as usize)
                .map(|i| (((i * 3 + pos as usize * 17) % 27) as f32 - 13.0) * 0.06)
                .collect();
            d_q_f16.upload_f32_into(&q_init)?;
            d_k_f16.upload_f32_into(&k_init)?;
            d_q_q8.upload_f32_into(&q_init)?;
            d_k_q8.upload_f32_into(&k_init)?;
            d_v.upload_f32_into(&v_init)?;
            let iop = (pos as u64) | (((pos + 1) as u64) << 32);
            let d_iop = ctx.upload_bytes(&iop.to_le_bytes())?;
            kernels.qk_rope_kv(
                &stream, d_q_f16.ptr, d_k_f16.ptr, d_v.ptr, d_qw.ptr, d_kw.ptr,
                d_kc_f16.ptr, d_vc_f16.ptr, d_iop.ptr, nq, nkv, hd, max_seq, theta, eps,
            )?;
            kernels.qk_rope_kv_q8(
                &stream, d_q_q8.ptr, d_k_q8.ptr, d_v.ptr, d_qw.ptr, d_kw.ptr,
                d_kc_q8.ptr, d_vc_q8.ptr, d_iop.ptr, nq, nkv, hd, max_seq, theta, eps,
            )?;
            stream.sync()?;
        }

        let iop_final = ((seq - 1) as u64) | ((seq as u64) << 32);
        let d_iop = ctx.upload_bytes(&iop_final.to_le_bytes())?;

        for &splits in &splits_list {
            let part_elems = splits as usize * nkv as usize * ng as usize * (hd as usize + 2);
            let d_part_f16 = ctx.alloc_f32(part_elems)?;
            let d_part_q8 = ctx.alloc_f32(part_elems)?;
            let d_out_f16 = ctx.alloc_f32((nq * hd) as usize)?;
            let d_out_q8 = ctx.alloc_f32((nq * hd) as usize)?;

            kernels.gqa_attn_group(
                &stream, d_q_f16.ptr, d_kc_f16.ptr, d_vc_f16.ptr, d_part_f16.ptr,
                nq, nkv, hd, max_seq, d_iop.ptr, splits, inv_sd,
            )?;
            kernels.gqa_merge(&stream, d_out_f16.ptr, d_part_f16.ptr, nq, nkv, hd, splits)?;
            kernels.gqa_attn_gqa_q8(
                &stream, d_q_q8.ptr, d_kc_q8.ptr, d_vc_q8.ptr, d_part_q8.ptr,
                nq, nkv, hd, max_seq, d_iop.ptr, splits, inv_sd,
            )?;
            kernels.gqa_merge(&stream, d_out_q8.ptr, d_part_q8.ptr, nq, nkv, hd, splits)?;
            stream.sync()?;

            let of = d_out_f16.download_f32((nq * hd) as usize)?;
            let oq = d_out_q8.download_f32((nq * hd) as usize)?;
            let pf = d_part_f16.download_f32(part_elems)?;
            let pq = d_part_q8.download_f32(part_elems)?;

            let mut worst = 0.0f32;
            let mut worst_idx = 0usize;
            for (i, (&a, &b)) in of.iter().zip(oq.iter()).enumerate() {
                let e = (a - b).abs();
                if e > worst {
                    worst = e;
                    worst_idx = i;
                }
            }
            let perr = max_abs_err(&pf, &pq);
            let h = worst_idx / hd as usize;
            let d = worst_idx % hd as usize;
            println!(
                "seq={seq:5} splits={splits} hd={hd}: out_err={worst:.4e} @head{h}.d{d} (f16={:.4} q8={:.4}) part_err={perr:.4e}",
                of[worst_idx], oq[worst_idx]
            );
        }
    }
    Ok(())
}

fn profile_qwen() -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    let module = ctx.load_ptx(&ptx::all_ptx())?;
    let kernels = Kernels::from_module(&module)?;
    let stream = ctx.create_stream()?;
    let ev0 = ctx.create_event()?;
    let ev1 = ctx.create_event()?;

    let h = 2560u32;
    let q_dim = 4096u32;
    let kv_dim = 1024u32;
    let qkv_rows = q_dim + 2 * kv_dim; // 6144
    let inter = 9728u32;
    let vocab = 151936u32;

    // Allocate distinct buffers larger than L2 (2MB)
    let w_qkv = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(qkv_rows, h))?;
    let w_o = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(h, q_dim))?;
    let w_gu = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(2 * inter, h))?;
    let w_down = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(h, inter))?;
    let w_lm = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(vocab, h))?;

    let d_x = ctx.alloc_f32(h as usize)?;
    let d_xb = ctx.alloc_f32(h as usize)?;
    let d_wn = ctx.alloc_f32(h as usize)?;
    let d_qkv = ctx.alloc_f32(qkv_rows as usize)?;
    let d_attn = ctx.alloc_f32(q_dim as usize)?;
    let d_gu = ctx.alloc_f32((2 * inter) as usize)?;
    let d_swi = ctx.alloc_f32(inter as usize)?;
    let d_logits = ctx.alloc_f32(vocab as usize)?;
    w_qkv.zero()?; w_o.zero()?; w_gu.zero()?; w_down.zero()?; w_lm.zero()?;
    d_x.zero()?; d_xb.zero()?; d_wn.zero()?; d_qkv.zero()?; d_attn.zero()?; d_gu.zero()?; d_swi.zero()?; d_logits.zero()?;

    let measure_graph = |label: &str, bytes_moved: usize, mult: f64, f: &dyn Fn() -> Result<(), String>| -> Result<f64, String> {
        let iters = 50;
        stream.begin_capture()?;
        for _ in 0..iters {
            f()?;
        }
        let g = stream.end_capture()?;
        for _ in 0..4 { g.launch(&stream)?; }
        stream.sync()?;
        let mut best_ms = f64::INFINITY;
        for _ in 0..6 {
            stream.record(&ev0)?;
            g.launch(&stream)?;
            stream.record(&ev1)?;
            ev1.sync()?;
            let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? as f64 / iters as f64;
            if ms < best_ms { best_ms = ms; }
        }
        let gbps = (bytes_moved as f64) / (best_ms * 1e-3) / 1e9;
        println!("  {:<32} {:7.4} ms  | {:6.2} GB/s | x{:.0} = {:7.3} ms/tok", label, best_ms, gbps, mult, best_ms * mult);
        Ok(best_ms * mult)
    };

    let f_mrp = module.get_fn("quant_gemv_q4_fwb_mrp")?;
    let f_mrp_d1 = module.get_fn("quant_gemv_q4_fwb_mrp_d1")?;
    let f_gqa1 = module.get_fn("gqa_attn_gqa_f16")?;
    let f_gqa2 = module.get_fn("gqa_attn_gqa_merged_f16")?;
    println!("Kernel resources (sm_86):");
    println!("  quant_gemv_q4_fwb_mrp     : {} regs, {} B smem, max_threads={}", f_mrp.num_regs()?, f_mrp.shared_bytes()?, f_mrp.max_threads_per_block()?);
    println!("  quant_gemv_q4_fwb_mrp_d1  : {} regs, {} B smem, max_threads={}", f_mrp_d1.num_regs()?, f_mrp_d1.shared_bytes()?, f_mrp_d1.max_threads_per_block()?);
    println!("  gqa_attn_gqa_f16          : {} regs, {} B smem, max_threads={}", f_gqa1.num_regs()?, f_gqa1.shared_bytes()?, f_gqa1.max_threads_per_block()?);
    println!("  gqa_attn_gqa_merged_f16   : {} regs, {} B smem, max_threads={}", f_gqa2.num_regs()?, f_gqa2.shared_bytes()?, f_gqa2.max_threads_per_block()?);

    let launch_gemv = |f: &cuda::CudaFunction<'_>, blk: u32, y: u64, w: u64, x: u64, mut rows: u32, cols: u32, res: u64| -> Result<(), String> {
        let mut n_super = cols / 256;
        let mut py = y;
        let mut pw = w;
        let mut px = x;
        let mut pres = res;
        let warps = blk / 32;
        let rows_per_blk = warps * 4;
        let mut params = [
            &mut py as *mut u64 as *mut std::ffi::c_void,
            &mut pw as *mut u64 as *mut std::ffi::c_void,
            &mut px as *mut u64 as *mut std::ffi::c_void,
            &mut rows as *mut u32 as *mut std::ffi::c_void,
            &mut n_super as *mut u32 as *mut std::ffi::c_void,
            &mut pres as *mut u64 as *mut std::ffi::c_void,
        ];
        unsafe { f.launch((rows.div_ceil(rows_per_blk), 1, 1), (blk, 1, 1), 0, stream.stream, &mut params) }
    };

    println!("=== Qwen3-4B Kernel Breakdown (CUDA-Graph averaged, all >2MB L2) ===");

    // 1. RMSNorm + wqkv
    let bytes_qkv = TransformerConfig::q4_matrix_bytes(qkv_rows, h);
    let t_rn = measure_graph("rmsnorm(2560)", h as usize * 8, 73.0, &|| {
        kernels.rmsnorm(&stream, d_xb.ptr, d_x.ptr, d_wn.ptr, h, 1e-6)
    })?;
    let t_qkv_plain = measure_graph("mrp wqkv(6144x2560)", bytes_qkv, 36.0, &|| {
        kernels.gemv_q4_fwb_mrp(&stream, d_qkv.ptr, w_qkv.ptr, d_xb.ptr, qkv_rows, h, 0)
    })?;
    let t_qkv_fused = measure_graph("rmsnorm+mrp wqkv(6144x2560)", bytes_qkv, 36.0, &|| {
        kernels.gemv_q4_fwb_mrp_rmsnorm(&stream, d_qkv.ptr, w_qkv.ptr, d_x.ptr, d_wn.ptr, qkv_rows, h, 0, 1e-6)
    })?;

    // 2. wo
    let bytes_o = TransformerConfig::q4_matrix_bytes(h, q_dim);
    let t_o = measure_graph("mrp wo(2560x4096)", bytes_o, 36.0, &|| {
        kernels.gemv_q4_fwb_mrp(&stream, d_x.ptr, w_o.ptr, d_attn.ptr, h, q_dim, d_x.ptr)
    })?;

    // 3. wgu
    let bytes_gu = TransformerConfig::q4_matrix_bytes(2 * inter, h);
    let t_gu_plain = measure_graph("mrp wgu(19456x2560)", bytes_gu, 36.0, &|| {
        kernels.gemv_q4_fwb_mrp(&stream, d_gu.ptr, w_gu.ptr, d_xb.ptr, 2 * inter, h, 0)
    })?;
    let t_gu_fused = measure_graph("rmsnorm+mrp wgu(19456x2560)", bytes_gu, 36.0, &|| {
        kernels.gemv_q4_fwb_mrp_rmsnorm(&stream, d_gu.ptr, w_gu.ptr, d_x.ptr, d_wn.ptr, 2 * inter, h, 0, 1e-6)
    })?;

    // 4. swiglu + wdown
    let bytes_down = TransformerConfig::q4_matrix_bytes(h, inter);
    let t_swi = measure_graph("swiglu(9728)", inter as usize * 12, 36.0, &|| {
        kernels.swiglu(&stream, d_swi.ptr, d_gu.ptr, d_gu.ptr + inter as u64 * 4, inter)
    })?;
    let t_down_plain = measure_graph("mrp wdown(2560x9728)", bytes_down, 36.0, &|| {
        kernels.gemv_q4_fwb_mrp(&stream, d_x.ptr, w_down.ptr, d_swi.ptr, h, inter, d_x.ptr)
    })?;
    let t_down_fused = measure_graph("swiglu+mrp wdown(2560x9728)", bytes_down, 36.0, &|| {
        kernels.gemv_q4_fwb_mrp_swiglu(&stream, d_x.ptr, w_down.ptr, d_gu.ptr, d_gu.ptr + inter as u64 * 4, h, inter, d_x.ptr)
    })?;

    // 5. lm_head + argmax
    let bytes_lm = TransformerConfig::q4_matrix_bytes(vocab, h);
    let t_lm = measure_graph("mrp lm_head(151936x2560)", bytes_lm, 1.0, &|| {
        kernels.gemv_q4_fwb_mrp(&stream, d_logits.ptr, w_lm.ptr, d_xb.ptr, vocab, h, 0)
    })?;

    let d_counts = ctx.alloc_bytes(vocab as usize * 4)?;
    let d_ban = ctx.alloc_bytes(20)?;
    d_ban.zero()?;
    let d_tok = ctx.alloc_bytes(8)?;
    let t_am = measure_graph("argmax(151936)", vocab as usize * 4, 1.0, &|| {
        d_tok.zero_async(&stream)?;
        kernels.argmax(&stream, d_tok.ptr, d_logits.ptr, d_counts.ptr, d_ban.ptr, vocab, 1.0)
    })?;

    // 6. qk_rope_kv_f16 + gqa_attn_gqa_f16 + gqa_merge_f32 at various seq_len and splits
    let max_seq = 4096u32;
    let d_kc = ctx.alloc_bytes(8 * max_seq as usize * 128 * 2)?;
    let d_vc = ctx.alloc_bytes(8 * max_seq as usize * 128 * 2)?;
    let d_qw = ctx.alloc_f32(128)?;
    let d_kw = ctx.alloc_f32(128)?;
    let d_part = ctx.alloc_f32(16 * 32 * 130)?;
    let d_iop = ctx.upload_bytes(&(1024u64 | (1024u64 << 32)).to_le_bytes())?;

    let t_rope = measure_graph("qk_rope_kv_f16", 40 * 128 * 4, 36.0, &|| {
        kernels.qk_rope_kv(&stream, d_qkv.ptr, d_qkv.ptr + 4096 * 4, d_qkv.ptr + 5120 * 4, d_qw.ptr, d_kw.ptr, d_kc.ptr, d_vc.ptr, d_iop.ptr, 32, 8, 128, max_seq, 1e6, 1e-6)
    })?;

    for &seq in &[128u32, 512, 1024, 2048] {
        let iop_b = ((seq - 1) as u64 | ((seq as u64) << 32)).to_le_bytes();
        let d_iop_s = ctx.upload_bytes(&iop_b)?;
        for &sp in &[4u32, 8, 16] {
            let kv_bytes = 2 * 8 * seq as usize * 128 * 2;
            let lbl = format!("gqa_f16 seq={seq} sp={sp}");
            let _ = measure_graph(&lbl, kv_bytes, 36.0, &|| {
                kernels.gqa_attn_group(&stream, d_qkv.ptr, d_kc.ptr, d_vc.ptr, d_part.ptr, 32, 8, 128, max_seq, d_iop_s.ptr, sp, 1.0 / 128.0f32.sqrt())?;
                kernels.gqa_merge(&stream, d_attn.ptr, d_part.ptr, 32, 8, 128, sp)
            })?;
            let lbl_a = format!("  only_attn seq={seq} sp={sp}");
            let _ = measure_graph(&lbl_a, kv_bytes, 36.0, &|| {
                kernels.gqa_attn_group(&stream, d_qkv.ptr, d_kc.ptr, d_vc.ptr, d_part.ptr, 32, 8, 128, max_seq, d_iop_s.ptr, sp, 1.0 / 128.0f32.sqrt())
            })?;
            let lbl_m = format!("  only_merge seq={seq} sp={sp}");
            let _ = measure_graph(&lbl_m, 32 * sp as usize * 130 * 4, 36.0, &|| {
                kernels.gqa_merge(&stream, d_attn.ptr, d_part.ptr, 32, 8, 128, sp)
            })?;
        }
    }

    let sum_fused = t_qkv_fused + t_o + t_gu_fused + t_down_fused + t_lm + (t_rn / 73.0) + t_am + t_rope;
    let sum_unfused = t_rn + t_qkv_plain + t_o + t_gu_plain + t_swi + t_down_plain + t_lm + t_am + t_rope;
    println!("  Total (excl. attn): fused_rmsnorm+swiglu = {:.3} ms/tok | unfused = {:.3} ms/tok", sum_fused, sum_unfused);

    println!("\n=== Candidate GEMV Variants (min of 6x50) ===");
    for &(name, f, blk) in &[
        ("mrp_orig b=128", f_mrp, 128u32),
        ("mrp_d1   b=128", f_mrp_d1, 128),
        ("mrp_d1   b=64 ", f_mrp_d1, 64),
        ("mrp_d1   b=256", f_mrp_d1, 256),
    ] {
        let a = measure_graph(&format!("{name} wqkv"), bytes_qkv, 36.0, &|| launch_gemv(&f, blk, d_qkv.ptr, w_qkv.ptr, d_xb.ptr, qkv_rows, h, 0))?;
        let b = measure_graph(&format!("{name} wo  "), bytes_o, 36.0, &|| launch_gemv(&f, blk, d_x.ptr, w_o.ptr, d_attn.ptr, h, q_dim, d_x.ptr))?;
        let c = measure_graph(&format!("{name} wgu "), bytes_gu, 36.0, &|| launch_gemv(&f, blk, d_gu.ptr, w_gu.ptr, d_xb.ptr, 2 * inter, h, 0))?;
        let d = measure_graph(&format!("{name} down"), bytes_down, 36.0, &|| launch_gemv(&f, blk, d_x.ptr, w_down.ptr, d_swi.ptr, h, inter, d_x.ptr))?;
        let e = measure_graph(&format!("{name} lm  "), bytes_lm, 1.0, &|| launch_gemv(&f, blk, d_logits.ptr, w_lm.ptr, d_xb.ptr, vocab, h, 0))?;
        println!("  ==> {name} weights+res total = {:.3} ms/tok", a + b + c + d + e);
    }

    // Verify & benchmark gqa_attn_gqa_merged_f16
    let d_cnt = ctx.alloc_bytes(8 * 4)?;
    d_cnt.zero()?;
    let launch_gqa_merged = |out: u64, d_iop_ptr: u64, mut sp: u32| -> Result<(), String> {
        let mut pout = out;
        let mut pq = d_qkv.ptr;
        let mut pkc = d_kc.ptr;
        let mut pvc = d_vc.ptr;
        let mut ppart = d_part.ptr;
        let mut pcnt = d_cnt.ptr;
        let mut nq = 32u32;
        let mut nkv = 8u32;
        let mut hd = 128u32;
        let mut ms = max_seq;
        let mut piop = d_iop_ptr;
        let mut inv = 1.0 / 128.0f32.sqrt();
        let mut params = [
            &mut pout as *mut u64 as *mut std::ffi::c_void,
            &mut pq as *mut u64 as *mut std::ffi::c_void,
            &mut pkc as *mut u64 as *mut std::ffi::c_void,
            &mut pvc as *mut u64 as *mut std::ffi::c_void,
            &mut ppart as *mut u64 as *mut std::ffi::c_void,
            &mut pcnt as *mut u64 as *mut std::ffi::c_void,
            &mut nq as *mut u32 as *mut std::ffi::c_void,
            &mut nkv as *mut u32 as *mut std::ffi::c_void,
            &mut hd as *mut u32 as *mut std::ffi::c_void,
            &mut ms as *mut u32 as *mut std::ffi::c_void,
            &mut piop as *mut u64 as *mut std::ffi::c_void,
            &mut sp as *mut u32 as *mut std::ffi::c_void,
            &mut inv as *mut f32 as *mut std::ffi::c_void,
        ];
        unsafe { f_gqa2.launch((nkv, sp, 1), (256, 1, 1), 0, stream.stream, &mut params) }
    };

    // Numerical parity check for mrp_d1 and gqa_attn_gqa_merged_f16
    {
        let mut h_w = vec![0u8; bytes_o];
        for (i, b) in h_w.iter_mut().enumerate() { *b = ((i * 131 + 17) & 0xff) as u8; }
        let h_x: Vec<f32> = (0..q_dim as usize).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let h_res: Vec<f32> = (0..h as usize).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let tw = ctx.upload_bytes(&h_w)?;
        let tx = ctx.upload_f32(&h_x)?;
        let tr = ctx.upload_f32(&h_res)?;
        let ty0 = ctx.alloc_f32(h as usize)?;
        let ty2 = ctx.alloc_f32(h as usize)?;
        launch_gemv(&f_mrp, 128, ty0.ptr, tw.ptr, tx.ptr, h, q_dim, tr.ptr)?;
        launch_gemv(&f_mrp_d1, 64, ty2.ptr, tw.ptr, tx.ptr, h, q_dim, tr.ptr)?;
        stream.sync()?;
        let r0 = ty0.download_f32(h as usize)?;
        let r2 = ty2.download_f32(h as usize)?;
        let e2 = r0.iter().zip(&r2).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        println!("Parity check GEMV: d1 max_diff={:.2e}", e2);

        let q_test: Vec<f32> = (0..q_dim as usize).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
        let k_test: Vec<u16> = (0..8 * 1024 * 128).map(|i| if (i % 7) < 3 { 0x3800 } else { 0xB800 }).collect();
        let v_test: Vec<u16> = (0..8 * 1024 * 128).map(|i| if (i % 5) < 2 { 0x3C00 } else { 0xBC00 }).collect();
        let k_bytes: Vec<u8> = k_test.iter().flat_map(|x| x.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_test.iter().flat_map(|x| x.to_le_bytes()).collect();
        let dqt = ctx.upload_f32(&q_test)?;
        let dkt = ctx.upload_bytes(&k_bytes)?;
        let dvt = ctx.upload_bytes(&v_bytes)?;
        let h_iop_1024 = (1023u64 | (1024u64 << 32)).to_le_bytes();
        let diop_t = ctx.upload_bytes(&h_iop_1024)?;
        let ao0 = ctx.alloc_f32(q_dim as usize)?;
        let ao1 = ctx.alloc_f32(q_dim as usize)?;
        for &sp in &[1u32, 4, 8, 16] {
            kernels.gqa_attn_group(&stream, dqt.ptr, dkt.ptr, dvt.ptr, d_part.ptr, 32, 8, 128, 1024, diop_t.ptr, sp, 1.0 / 128.0f32.sqrt())?;
            kernels.gqa_merge(&stream, ao0.ptr, d_part.ptr, 32, 8, 128, sp)?;
            let mut pout = ao1.ptr;
            let mut pq = dqt.ptr;
            let mut pkc = dkt.ptr;
            let mut pvc = dvt.ptr;
            let mut ppart = d_part.ptr;
            let mut pcnt = d_cnt.ptr;
            let mut nq = 32u32; let mut nkv = 8u32; let mut hd = 128u32; let mut ms = 1024u32;
            let mut piop = diop_t.ptr; let mut s_sp = sp; let mut inv = 1.0 / 128.0f32.sqrt();
            let mut params = [
                &mut pout as *mut u64 as *mut std::ffi::c_void,
                &mut pq as *mut u64 as *mut std::ffi::c_void,
                &mut pkc as *mut u64 as *mut std::ffi::c_void,
                &mut pvc as *mut u64 as *mut std::ffi::c_void,
                &mut ppart as *mut u64 as *mut std::ffi::c_void,
                &mut pcnt as *mut u64 as *mut std::ffi::c_void,
                &mut nq as *mut u32 as *mut std::ffi::c_void,
                &mut nkv as *mut u32 as *mut std::ffi::c_void,
                &mut hd as *mut u32 as *mut std::ffi::c_void,
                &mut ms as *mut u32 as *mut std::ffi::c_void,
                &mut piop as *mut u64 as *mut std::ffi::c_void,
                &mut s_sp as *mut u32 as *mut std::ffi::c_void,
                &mut inv as *mut f32 as *mut std::ffi::c_void,
            ];
            unsafe { f_gqa2.launch((nkv, sp, 1), (256, 1, 1), 0, stream.stream, &mut params)?; }
            stream.sync()?;
            let a0 = ao0.download_f32(q_dim as usize)?;
            let a1 = ao1.download_f32(q_dim as usize)?;
            let ea = a0.iter().zip(&a1).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
            println!("Parity check GQA merged (sp={sp}): max_diff={ea:.2e}");
        }
    }

    println!("\n=== Candidate GQA Merged Speed (min of 6x50) ===");
    for &seq in &[128u32, 512, 1024, 2048] {
        let iop_b = ((seq - 1) as u64 | ((seq as u64) << 32)).to_le_bytes();
        let d_iop_s = ctx.upload_bytes(&iop_b)?;
        for &sp in &[1u32, 4, 8, 16] {
            let kv_bytes = 2 * 8 * seq as usize * 128 * 2;
            let _ = measure_graph(&format!("gqa_merged seq={seq} sp={sp}"), kv_bytes, 36.0, &|| {
                launch_gqa_merged(d_attn.ptr, d_iop_s.ptr, sp)
            })?;
        }
    }

    println!("\n=== Candidate Persistent SMEM + RMSNorm GEMV (grid=80, block=256) ===");
    let f_persist = module.get_fn("rmsnorm_gemv_q4_fwb_mrp_d1_persist")?;
    println!("  rmsnorm_gemv_d1_persist   : {} regs, max_threads={}", f_persist.num_regs()?, f_persist.max_threads_per_block()?);
    let launch_persist = |grid: u32, blk: u32, y: u64, w: u64, x: u64, wn: u64, mut rows: u32, cols: u32, res: u64| -> Result<(), String> {
        let mut n_super = cols / 256;
        let mut py = y; let mut pw = w; let mut px = x; let mut pwn = wn; let mut pres = res;
        let mut eps = 1e-6f32;
        let mut params = [
            &mut py as *mut u64 as *mut std::ffi::c_void,
            &mut pw as *mut u64 as *mut std::ffi::c_void,
            &mut px as *mut u64 as *mut std::ffi::c_void,
            &mut pwn as *mut u64 as *mut std::ffi::c_void,
            &mut rows as *mut u32 as *mut std::ffi::c_void,
            &mut n_super as *mut u32 as *mut std::ffi::c_void,
            &mut pres as *mut u64 as *mut std::ffi::c_void,
            &mut eps as *mut f32 as *mut std::ffi::c_void,
        ];
        unsafe { f_persist.launch((grid, 1, 1), (blk, 1, 1), 0, stream.stream, &mut params) }
    };
    {
        let ty_ref = ctx.alloc_f32(qkv_rows as usize)?;
        let ty_per = ctx.alloc_f32(qkv_rows as usize)?;
        kernels.rmsnorm(&stream, d_xb.ptr, d_x.ptr, d_wn.ptr, h, 1e-6)?;
        launch_gemv(&f_mrp, 128, ty_ref.ptr, w_qkv.ptr, d_xb.ptr, qkv_rows, h, 0)?;
        launch_persist(80, 256, ty_per.ptr, w_qkv.ptr, d_x.ptr, d_wn.ptr, qkv_rows, h, 0)?;
        stream.sync()?;
        let r0 = ty_ref.download_f32(qkv_rows as usize)?;
        let r1 = ty_per.download_f32(qkv_rows as usize)?;
        let diff = r0.iter().zip(&r1).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        println!("  Parity check rmsnorm+persist: max_diff={diff:.2e}");
    }
    let _ = measure_graph("persist rn+wqkv (80x256)", bytes_qkv, 36.0, &|| launch_persist(80, 256, d_qkv.ptr, w_qkv.ptr, d_x.ptr, d_wn.ptr, qkv_rows, h, 0))?;
    let _ = measure_graph("persist rn+wgu  (80x256)", bytes_gu, 36.0, &|| launch_persist(80, 256, d_gu.ptr, w_gu.ptr, d_x.ptr, d_wn.ptr, 2 * inter, h, 0))?;
    let _ = measure_graph("persist rn+lm   (80x256)", bytes_lm, 1.0, &|| launch_persist(80, 256, d_logits.ptr, w_lm.ptr, d_x.ptr, d_wn.ptr, vocab, h, 0))?;
    let _ = measure_graph("persist lm_only (80x256)", bytes_lm, 1.0, &|| launch_persist(80, 256, d_logits.ptr, w_lm.ptr, d_xb.ptr, 0, vocab, h, 0))?;
    let _ = measure_graph("persist rn+wgu  (160x128)", bytes_gu, 36.0, &|| launch_persist(160, 128, d_gu.ptr, w_gu.ptr, d_x.ptr, d_wn.ptr, 2 * inter, h, 0))?;
    let _ = measure_graph("persist rn+lm   (160x128)", bytes_lm, 1.0, &|| launch_persist(160, 128, d_logits.ptr, w_lm.ptr, d_x.ptr, d_wn.ptr, vocab, h, 0))?;

    println!("\n=== Candidate 8w GQA Merged (carveout=100) + GEMV b=32 (min of 6x50) ===");
    f_gqa2.set_preferred_smem_carveout(100);
    for &seq in &[128u32, 512, 1024, 2048] {
        let iop_b = ((seq - 1) as u64 | ((seq as u64) << 32)).to_le_bytes();
        let d_iop_s = ctx.upload_bytes(&iop_b)?;
        for &sp in &[4u32, 5, 6, 8, 10, 12] {
            let kv_bytes = 2 * 8 * seq as usize * 128 * 2;
            let _ = measure_graph(&format!("gqa_8w_c100 seq={seq} sp={sp}"), kv_bytes, 36.0, &|| {
                launch_gqa_merged(d_attn.ptr, d_iop_s.ptr, sp)
            })?;
        }
    }
    let _ = measure_graph("mrp_d1 b=32 wqkv", bytes_qkv, 36.0, &|| launch_gemv(&f_mrp_d1, 32, d_qkv.ptr, w_qkv.ptr, d_xb.ptr, qkv_rows, h, 0))?;
    let _ = measure_graph("mrp_d1 b=32 wo", bytes_o, 36.0, &|| launch_gemv(&f_mrp_d1, 32, d_x.ptr, w_o.ptr, d_attn.ptr, h, q_dim, d_x.ptr))?;
    let _ = measure_graph("mrp_d1 b=32 wgu", bytes_gu, 36.0, &|| launch_gemv(&f_mrp_d1, 32, d_gu.ptr, w_gu.ptr, d_xb.ptr, 2 * inter, h, 0))?;
    let _ = measure_graph("mrp_d1 b=32 down", bytes_down, 36.0, &|| launch_gemv(&f_mrp_d1, 32, d_x.ptr, w_down.ptr, d_swi.ptr, h, inter, d_x.ptr))?;
    let _ = measure_graph("mrp_d1 b=32 lm", bytes_lm, 1.0, &|| launch_gemv(&f_mrp_d1, 32, d_logits.ptr, w_lm.ptr, d_xb.ptr, vocab, h, 0))?;

    // Full 36-layer chained 1-token graph test (seq=1024, realistic inter-kernel barriers!)
    println!("\n=== Full 36-Layer Chained Token Graph (seq=1024, min of 6x20) ===");
    let iop_1024 = ctx.upload_bytes(&(1023u64 | (1024u64 << 32)).to_le_bytes())?;
    let measure_chain = |label: &str, f: &dyn Fn() -> Result<(), String>| -> Result<(), String> {
        let iters = 20;
        stream.begin_capture()?;
        for _ in 0..iters { f()?; }
        let g = stream.end_capture()?;
        for _ in 0..3 { g.launch(&stream)?; }
        stream.sync()?;
        let mut best_ms = f64::INFINITY;
        for _ in 0..6 {
            stream.record(&ev0)?;
            g.launch(&stream)?;
            stream.record(&ev1)?;
            ev1.sync()?;
            let ms = CudaEvent::elapsed_ms(&ev0, &ev1)? as f64 / iters as f64;
            if ms < best_ms { best_ms = ms; }
        }
        println!("  {:<32} {:7.3} ms/tok -> {:6.2} tok/s", label, best_ms, 1000.0 / best_ms);
        Ok(())
    };
    measure_chain("chain BASE (orig b=128 sp=4+m)", &|| {
        for _ in 0..36 {
            launch_gemv(&f_mrp, 128, d_qkv.ptr, w_qkv.ptr, d_xb.ptr, qkv_rows, h, 0)?;
            kernels.qk_rope_kv(&stream, d_qkv.ptr, d_qkv.ptr + 4096 * 4, d_qkv.ptr + 5120 * 4, d_qw.ptr, d_kw.ptr, d_kc.ptr, d_vc.ptr, iop_1024.ptr, 32, 8, 128, max_seq, 1e6, 1e-6)?;
            kernels.gqa_attn_group(&stream, d_qkv.ptr, d_kc.ptr, d_vc.ptr, d_part.ptr, 32, 8, 128, max_seq, iop_1024.ptr, 4, 1.0 / 128.0f32.sqrt())?;
            kernels.gqa_merge(&stream, d_attn.ptr, d_part.ptr, 32, 8, 128, 4)?;
            launch_gemv(&f_mrp, 128, d_x.ptr, w_o.ptr, d_attn.ptr, h, q_dim, d_x.ptr)?;
            kernels.rmsnorm(&stream, d_xb.ptr, d_x.ptr, d_wn.ptr, h, 1e-6)?;
            launch_gemv(&f_mrp, 128, d_gu.ptr, w_gu.ptr, d_xb.ptr, 2 * inter, h, 0)?;
            kernels.swiglu(&stream, d_swi.ptr, d_gu.ptr, d_gu.ptr + inter as u64 * 4, inter)?;
            launch_gemv(&f_mrp, 128, d_x.ptr, w_down.ptr, d_swi.ptr, h, inter, d_x.ptr)?;
            kernels.rmsnorm(&stream, d_xb.ptr, d_x.ptr, d_wn.ptr, h, 1e-6)?;
        }
        kernels.rmsnorm(&stream, d_xb.ptr, d_x.ptr, d_wn.ptr, h, 1e-6)?;
        launch_gemv(&f_mrp, 128, d_logits.ptr, w_lm.ptr, d_xb.ptr, vocab, h, 0)?;
        kernels.argmax(&stream, d_tok.ptr, d_logits.ptr, d_counts.ptr, d_ban.ptr, vocab, 1.0)
    })?;
    measure_chain("chain d1 b=64 + merged(sp=8)", &|| {
        for _ in 0..36 {
            kernels.rmsnorm(&stream, d_xb.ptr, d_x.ptr, d_wn.ptr, h, 1e-6)?;
            launch_gemv(&f_mrp_d1, 64, d_qkv.ptr, w_qkv.ptr, d_xb.ptr, qkv_rows, h, 0)?;
            kernels.qk_rope_kv(&stream, d_qkv.ptr, d_qkv.ptr + 4096 * 4, d_qkv.ptr + 5120 * 4, d_qw.ptr, d_kw.ptr, d_kc.ptr, d_vc.ptr, iop_1024.ptr, 32, 8, 128, max_seq, 1e6, 1e-6)?;
            launch_gqa_merged(d_attn.ptr, iop_1024.ptr, 8)?;
            launch_gemv(&f_mrp_d1, 64, d_x.ptr, w_o.ptr, d_attn.ptr, h, q_dim, d_x.ptr)?;
            kernels.rmsnorm(&stream, d_xb.ptr, d_x.ptr, d_wn.ptr, h, 1e-6)?;
            launch_gemv(&f_mrp_d1, 64, d_gu.ptr, w_gu.ptr, d_xb.ptr, 2 * inter, h, 0)?;
            kernels.swiglu(&stream, d_swi.ptr, d_gu.ptr, d_gu.ptr + inter as u64 * 4, inter)?;
            launch_gemv(&f_mrp_d1, 64, d_x.ptr, w_down.ptr, d_swi.ptr, h, inter, d_x.ptr)?;
        }
        kernels.rmsnorm(&stream, d_xb.ptr, d_x.ptr, d_wn.ptr, h, 1e-6)?;
        launch_gemv(&f_mrp_d1, 64, d_logits.ptr, w_lm.ptr, d_xb.ptr, vocab, h, 0)?;
        kernels.argmax(&stream, d_tok.ptr, d_logits.ptr, d_counts.ptr, d_ban.ptr, vocab, 1.0)
    })?;
    measure_chain("chain persist(80x256)+d1(64)+m8", &|| {
        for _ in 0..36 {
            launch_persist(80, 256, d_qkv.ptr, w_qkv.ptr, d_x.ptr, d_wn.ptr, qkv_rows, h, 0)?;
            kernels.qk_rope_kv(&stream, d_qkv.ptr, d_qkv.ptr + 4096 * 4, d_qkv.ptr + 5120 * 4, d_qw.ptr, d_kw.ptr, d_kc.ptr, d_vc.ptr, iop_1024.ptr, 32, 8, 128, max_seq, 1e6, 1e-6)?;
            launch_gqa_merged(d_attn.ptr, iop_1024.ptr, 8)?;
            launch_gemv(&f_mrp_d1, 64, d_x.ptr, w_o.ptr, d_attn.ptr, h, q_dim, d_x.ptr)?;
            launch_persist(80, 256, d_gu.ptr, w_gu.ptr, d_x.ptr, d_wn.ptr, 2 * inter, h, 0)?;
            kernels.swiglu(&stream, d_swi.ptr, d_gu.ptr, d_gu.ptr + inter as u64 * 4, inter)?;
            launch_gemv(&f_mrp_d1, 64, d_x.ptr, w_down.ptr, d_swi.ptr, h, inter, d_x.ptr)?;
        }
        launch_persist(80, 256, d_logits.ptr, w_lm.ptr, d_x.ptr, d_wn.ptr, vocab, h, 0)?;
        kernels.argmax(&stream, d_tok.ptr, d_logits.ptr, d_counts.ptr, d_ban.ptr, vocab, 1.0)
    })?;
    Ok(())
}

fn main() -> Result<(), String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(|s| s.as_str()) == Some("run") {
        return cmd_run(&argv[1..]);
    }
    if argv.first().map(|s| s.as_str()) == Some("serve") {
        return cmd_serve(&argv[1..]);
    }
    if argv.first().map(|s| s.as_str()) == Some("repro-gqaq8") {
        return repro_gqa_q8(&argv[1..]);
    }
    if argv.first().map(|s| s.as_str()) == Some("profile-qwen") {
        return profile_qwen();
    }
    let ctx = CudaContext::new(0)?;
    println!("=== FireWeb Track 3: kern-rust-cuda (Pure Rust + nvcuda.dll + sm_86 PTX) ===");
    println!(
        "GPU: {} | VRAM: {:.2} GiB | SMs: {} | CC: {}.{} | Peak Mem BW: {:.1} GB/s",
        ctx.info.name,
        ctx.info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ctx.info.sm_count,
        ctx.info.cc_major,
        ctx.info.cc_minor,
        ctx.info.theoretical_bandwidth_gb_s(),
    );

    let t_jit = Instant::now();
    let module = ctx.load_ptx(&ptx::all_ptx())?;
    let kernels = Kernels::from_module(&module)?;
    println!(
        "PTX JIT compiled 10 kernels to sm_86 SASS in {:.2} ms\n",
        t_jit.elapsed().as_secs_f64() * 1000.0
    );

    println!("[1/3] Verifying GPU Kernel Numerical Correctness vs CPU Reference...");
    verify_kernels(&ctx, &kernels)?;

    println!("\n[2/3] Microbenchmarking Compute & PCIe DMA Kernels...");
    bench_microkernels(&ctx, &kernels)?;

    println!("\n[3/3] Benchmarking End-to-End Q4_0 Transformer Decode (VRAM-resident)...");
    // 1. Dense ~7B/8B-scale (32 layers, 4096 hidden -> ~3.8 GB Q4_0 fits in 8GB VRAM;
    //    we benchmark 32 layers at 2048/4096 to stay safely within free VRAM on WDDM desktop!)
    let configs = [
        TransformerConfig {
            name: "Dense-1.5B-Q4_FWB (24L, H=2048)",
            n_layers: 24,
            hidden_dim: 2048,
            intermediate_dim: 5632,
            n_q_heads: 16,
            n_kv_heads: 4,
            head_dim: 128,
            max_seq: 512,
            n_experts: 0,
            top_k: 0,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            ..Default::default()
        },
        TransformerConfig {
            name: "Dense-3B-Q4_FWB (28L, H=3072)",
            n_layers: 28,
            hidden_dim: 3072,
            intermediate_dim: 8192,
            n_q_heads: 24,
            n_kv_heads: 8,
            head_dim: 128,
            max_seq: 512,
            n_experts: 0,
            top_k: 0,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            ..Default::default()
        },
        TransformerConfig {
            name: "Qwen3-4B-Q4_FWB (36L, H=2560)",
            n_layers: 36,
            hidden_dim: 2560,
            intermediate_dim: 9728,
            n_q_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            max_seq: 512,
            n_experts: 0,
            top_k: 0,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            ..Default::default()
        },
        TransformerConfig {
            name: "MoE-8x-Q4_FWB (12L, H=2048, Top2)",
            n_layers: 12,
            hidden_dim: 2048,
            intermediate_dim: 2816,
            n_q_heads: 16,
            n_kv_heads: 4,
            head_dim: 128,
            max_seq: 512,
            n_experts: 8,
            top_k: 2,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            ..Default::default()
        },
    ];

    for cfg in configs {
        bench_transformer(&ctx, &kernels, cfg, 50)?;
    }

    Ok(())
}
