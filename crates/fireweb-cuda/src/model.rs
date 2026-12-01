//! Transformer & MoE forward-pass engine on GPU via `nvcuda.dll` + PTX kernels.

use std::os::raw::c_void;

use crate::cuda::{CudaContext, CudaFunction, CudaGraphExec, CudaModule, CudaStream, DeviceBuf, PinnedBuf};
use crate::quant::{Q4_0_BLOCK_SIZE, Q4_FWB_BLOCK_SIZE, Q4_FWB_BYTES};

pub struct Kernels<'a> {
    pub rmsnorm_f32: CudaFunction<'a>,
    pub rope_f32: CudaFunction<'a>,
    pub swiglu_f32: CudaFunction<'a>,
    pub vec_add_f32: CudaFunction<'a>,
    pub quant_gemv_q4_0: CudaFunction<'a>,
    pub quant_gemv_q4_fwb: CudaFunction<'a>,
    pub quant_gemv_q4_fwb_mr: CudaFunction<'a>,
    #[allow(dead_code)]
    pub quant_gemv_q4_fwb_mrp: CudaFunction<'a>,
    pub quant_gemv_q4_fwb_mrp_d1: CudaFunction<'a>,
    pub rmsnorm_gemv_q4_fwb_mrp_d1_persist: CudaFunction<'a>,
    pub quant_gemv_q4_fwb_mrp_swiglu: CudaFunction<'a>,
    pub rmsnorm_gemv_q4_fwb_mrp: CudaFunction<'a>,
    pub quant_gemv_q4_fwb_mrp_indexed: CudaFunction<'a>,
    pub quant_gemv_q8_0: CudaFunction<'a>,
    pub kv_cache_write_f16: CudaFunction<'a>,
    pub gqa_attention_f16: CudaFunction<'a>,
    pub moe_topk_softmax_f32: CudaFunction<'a>,
    pub moe_topk_bailing_f32: CudaFunction<'a>,
    pub weighted_add_f32: CudaFunction<'a>,
    pub qk_rmsnorm_f32: CudaFunction<'a>,
    pub gqa_attn_gqa_f16: CudaFunction<'a>,
    pub gqa_attn_gqa_merged_f16: CudaFunction<'a>,
    pub qk_rope_kv_batch_f16: CudaFunction<'a>,
    pub gqa_merge_f32: CudaFunction<'a>,
    pub argmax_f32: CudaFunction<'a>,
    pub token_count_bump: CudaFunction<'a>,
    pub qk_rope_kv_f16: CudaFunction<'a>,
    #[allow(dead_code)]
    pub embed_q4_fwb_f32: CudaFunction<'a>,
    pub gemv_f32_f32: CudaFunction<'a>,
    pub weighted_add_indexed_f32: CudaFunction<'a>,
    #[allow(dead_code)]
    pub quant_gemv_q4_fwb_mrp_splitk_add: CudaFunction<'a>,
    pub embed_q4_k_f32: CudaFunction<'a>,
    pub embed_q4_k_iop: CudaFunction<'a>,
    #[allow(dead_code)]
    pub iop_step_bump: CudaFunction<'a>,
    #[allow(dead_code)]
    pub store_tok_at: CudaFunction<'a>,
    #[allow(dead_code)]
    pub tok_step_epilogue: CudaFunction<'a>,
    #[allow(dead_code)]
    pub conv1d_silu_f32: CudaFunction<'a>,
    #[allow(dead_code)]
    pub kda_step_f32: CudaFunction<'a>,
    pub rmsnorm_gated_f32: CudaFunction<'a>,
    pub rope_interleave_f32: CudaFunction<'a>,
    pub batched_gemv_f32: CudaFunction<'a>,
    pub mla_kv_write_f16: CudaFunction<'a>,
    pub mla_attn_f16: CudaFunction<'a>,
    pub mla_attn_f16_sp: CudaFunction<'a>,
    pub mla_attn_f16_spw: CudaFunction<'a>,
    pub mla_attn_merge_f32: CudaFunction<'a>,
    pub mla_rope_f32: CudaFunction<'a>,
    #[allow(dead_code)]
    pub scale_heads_sigmoid_f32: CudaFunction<'a>,
    pub copy_heads_slice_f32: CudaFunction<'a>,
    pub swiglu_moe_f32: CudaFunction<'a>,
    pub moe_reduce_add_f32: CudaFunction<'a>,
    pub kda_step_sharded_f32: CudaFunction<'a>,
    pub conv1d_silu_qkv_f32: CudaFunction<'a>,
    pub gemv_f16_f32: CudaFunction<'a>,
    pub rmsnorm_gemv_f16_f32: CudaFunction<'a>,
    pub batched_gemv_f16_f32: CudaFunction<'a>,
    pub quantize_q8_1_fwb_f32: CudaFunction<'a>,
    pub quantize_q8_1_swiglu_fwb_f32: CudaFunction<'a>,
    pub quant_gemv_q4_fwb_mrp_dp4a: CudaFunction<'a>,
    pub quant_gemv_q4_fwb_mrp_dp4a_batch: CudaFunction<'a>,
    pub quant_gemv_q4_fwb_mrp_dp4a_indexed: CudaFunction<'a>,
    pub moe_down_reduce_dp4a_f32: CudaFunction<'a>,
    pub moe_down_part_dp4a_f32: CudaFunction<'a>,
    pub moe_down_reduce_f32: CudaFunction<'a>,
    pub moe_down_reduce_swiglu_f32: CudaFunction<'a>,
    #[allow(dead_code)]
    pub store_tok_bump_f32: CudaFunction<'a>,
    pub qk_rope_kv_q8: CudaFunction<'a>,
    pub gqa_attn_gqa_q8: CudaFunction<'a>,
    // Batched-prefill kernels (see ptx::extra_ptx)
    pub rmsnorm_rows_f32: CudaFunction<'a>,
    pub vec_copy_f32: CudaFunction<'a>,
    pub swiglu_batch_f32: CudaFunction<'a>,
    pub gemm_q4_fwb_mrp_m4: CudaFunction<'a>,
    pub gemm_q4_fwb_mrp_m8: CudaFunction<'a>,
    pub gemm_q4_fwb_mrp_m16: CudaFunction<'a>,
    pub iop_fill_seq: CudaFunction<'a>,
    /// SM count of the device the module was loaded on (for persistent-grid
    /// launches that must cover every SM, e.g. rmsnorm_gemv_..._persist).
    pub sm_count: u32,
}

impl<'a> Kernels<'a> {
    pub fn from_module(ctx: &CudaContext, module: &CudaModule<'a>) -> Result<Self, String> {
        Ok(Self {
            sm_count: ctx.info.sm_count.max(1) as u32,
            rmsnorm_f32: module.get_fn("rmsnorm_f32")?,
            rope_f32: module.get_fn("rope_f32")?,
            swiglu_f32: module.get_fn("swiglu_f32")?,
            vec_add_f32: module.get_fn("vec_add_f32")?,
            quant_gemv_q4_0: module.get_fn("quant_gemv_q4_0")?,
            quant_gemv_q4_fwb: module.get_fn("quant_gemv_q4_fwb")?,
            quant_gemv_q4_fwb_mr: module.get_fn("quant_gemv_q4_fwb_mr")?,
            quant_gemv_q4_fwb_mrp: module.get_fn("quant_gemv_q4_fwb_mrp")?,
            quant_gemv_q4_fwb_mrp_d1: module.get_fn("quant_gemv_q4_fwb_mrp_d1")?,
            rmsnorm_gemv_q4_fwb_mrp_d1_persist: module.get_fn("rmsnorm_gemv_q4_fwb_mrp_d1_persist")?,
            quant_gemv_q4_fwb_mrp_swiglu: module.get_fn("quant_gemv_q4_fwb_mrp_swiglu")?,
            rmsnorm_gemv_q4_fwb_mrp: module.get_fn("rmsnorm_gemv_q4_fwb_mrp")?,
            quant_gemv_q4_fwb_mrp_indexed: module.get_fn("quant_gemv_q4_fwb_mrp_indexed")?,
            quant_gemv_q8_0: module.get_fn("quant_gemv_q8_0")?,
            kv_cache_write_f16: module.get_fn("kv_cache_write_f16")?,
            gqa_attention_f16: module.get_fn("gqa_attention_f16")?,
            moe_topk_softmax_f32: module.get_fn("moe_topk_softmax_f32")?,
            moe_topk_bailing_f32: module.get_fn("moe_topk_bailing_f32")?,
            weighted_add_f32: module.get_fn("weighted_add_f32")?,
            qk_rmsnorm_f32: module.get_fn("qk_rmsnorm_f32")?,
            gqa_attn_gqa_f16: module.get_fn("gqa_attn_gqa_f16")?,
            gqa_attn_gqa_merged_f16: {
                let f = module.get_fn("gqa_attn_gqa_merged_f16")?;
                f.set_preferred_smem_carveout(100);
                f
            },
            qk_rope_kv_batch_f16: module.get_fn("qk_rope_kv_batch_f16")?,
            gqa_merge_f32: module.get_fn("gqa_merge_f32")?,
            argmax_f32: module.get_fn("argmax_f32")?,
            token_count_bump: module.get_fn("token_count_bump")?,
            qk_rope_kv_f16: module.get_fn("qk_rope_kv_f16")?,
            embed_q4_fwb_f32: module.get_fn("embed_q4_fwb_f32")?,
            gemv_f32_f32: module.get_fn("gemv_f32_f32")?,
            weighted_add_indexed_f32: module.get_fn("weighted_add_indexed_f32")?,
            quant_gemv_q4_fwb_mrp_splitk_add: module.get_fn("quant_gemv_q4_fwb_mrp_splitk_add")?,
            embed_q4_k_f32: module.get_fn("embed_q4_k_f32")?,
            embed_q4_k_iop: module.get_fn("embed_q4_k_iop")?,
            iop_step_bump: module.get_fn("iop_step_bump")?,
            store_tok_at: module.get_fn("store_tok_at")?,
            tok_step_epilogue: module.get_fn("tok_step_epilogue")?,
            conv1d_silu_f32: module.get_fn("conv1d_silu_f32")?,
            kda_step_f32: module.get_fn("kda_step_f32")?,
            rmsnorm_gated_f32: module.get_fn("rmsnorm_gated_f32")?,
            rope_interleave_f32: module.get_fn("rope_interleave_f32")?,
            batched_gemv_f32: module.get_fn("batched_gemv_f32")?,
            mla_kv_write_f16: module.get_fn("mla_kv_write_f16")?,
            mla_attn_f16: module.get_fn("mla_attn_f16")?,
            mla_attn_f16_sp: module.get_fn("mla_attn_f16_sp")?,
            mla_attn_f16_spw: module.get_fn("mla_attn_f16_spw")?,
            mla_attn_merge_f32: module.get_fn("mla_attn_merge_f32")?,
            mla_rope_f32: module.get_fn("mla_rope_f32")?,
            scale_heads_sigmoid_f32: module.get_fn("scale_heads_sigmoid_f32")?,
            copy_heads_slice_f32: module.get_fn("copy_heads_slice_f32")?,
            swiglu_moe_f32: module.get_fn("swiglu_moe_f32")?,
            moe_reduce_add_f32: module.get_fn("moe_reduce_add_f32")?,
            kda_step_sharded_f32: module.get_fn("kda_step_sharded_f32")?,
            conv1d_silu_qkv_f32: module.get_fn("conv1d_silu_qkv_f32")?,
            gemv_f16_f32: module.get_fn("gemv_f16_f32")?,
            rmsnorm_gemv_f16_f32: module.get_fn("rmsnorm_gemv_f16_f32")?,
            batched_gemv_f16_f32: module.get_fn("batched_gemv_f16_f32")?,
            quantize_q8_1_fwb_f32: module.get_fn("quantize_q8_1_fwb_f32")?,
            quantize_q8_1_swiglu_fwb_f32: module.get_fn("quantize_q8_1_swiglu_fwb_f32")?,
            quant_gemv_q4_fwb_mrp_dp4a: module.get_fn("quant_gemv_q4_fwb_mrp_dp4a")?,
            quant_gemv_q4_fwb_mrp_dp4a_batch: module.get_fn("quant_gemv_q4_fwb_mrp_dp4a_batch")?,
            quant_gemv_q4_fwb_mrp_dp4a_indexed: module.get_fn("quant_gemv_q4_fwb_mrp_dp4a_indexed")?,
            moe_down_reduce_dp4a_f32: module.get_fn("moe_down_reduce_dp4a_f32")?,
            moe_down_part_dp4a_f32: module.get_fn("moe_down_part_dp4a_f32")?,
            moe_down_reduce_f32: module.get_fn("moe_down_reduce_f32")?,
            moe_down_reduce_swiglu_f32: module.get_fn("moe_down_reduce_swiglu_f32")?,
            store_tok_bump_f32: module.get_fn("store_tok_bump_f32")?,
            qk_rope_kv_q8: module.get_fn("qk_rope_kv_q8")?,
            gqa_attn_gqa_q8: module.get_fn("gqa_attn_gqa_q8")?,
            rmsnorm_rows_f32: module.get_fn("rmsnorm_rows_f32")?,
            vec_copy_f32: module.get_fn("vec_copy_f32")?,
            swiglu_batch_f32: module.get_fn("swiglu_batch_f32")?,
            gemm_q4_fwb_mrp_m4: module.get_fn("gemm_q4_fwb_mrp_m4")?,
            gemm_q4_fwb_mrp_m8: module.get_fn("gemm_q4_fwb_mrp_m8")?,
            gemm_q4_fwb_mrp_m16: module.get_fn("gemm_q4_fwb_mrp_m16")?,
            iop_fill_seq: module.get_fn("iop_fill_seq")?,
        })
    }

    pub fn rmsnorm(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        x: u64,
        w: u64,
        mut n: u32,
        mut eps: f32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_x = x;
        let mut p_w = w;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream.stream, &mut params)
        }
    }

    pub fn rope(
        &self,
        stream: &CudaStream<'_>,
        q: u64,
        k: u64,
        mut nq: u32,
        mut nk: u32,
        mut head_dim: u32,
        iop: u64,
        mut theta: f32,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_k = k;
        let mut p_iop = iop;
        let mut params = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut nq as *mut u32 as *mut c_void,
            &mut nk as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.rope_f32.launch(
                (nq + nk, 1, 1),
                (head_dim / 2, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn swiglu(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        gate: u64,
        up: u64,
        mut n: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_gate = gate;
        let mut p_up = up;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_gate as *mut u64 as *mut c_void,
            &mut p_up as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.swiglu_f32.launch(
                ((n / 4).div_ceil(256).max(1), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn vec_add(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        a: u64,
        b: u64,
        mut n: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_a = a;
        let mut p_b = b;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.vec_add_f32.launch(
                ((n / 4).div_ceil(256).max(1), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn gemv_q4_0(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        mut rows: u32,
        cols: u32,
    ) -> Result<(), String> {
        let mut n_blocks = cols / Q4_0_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_blocks as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_0.launch(
                (rows.div_ceil(4), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn gemv_q4_fwb(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        mut rows: u32,
        cols: u32,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_fwb.launch(
                (rows.div_ceil(4), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Multi-row variant: 4 rows per warp, shared x loads.
    pub fn gemv_q4_fwb_mr(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        mut rows: u32,
        cols: u32,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_fwb_mr.launch(
                (rows.div_ceil(16), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Warp-packed variant of gemv_q4_fwb_mr for repacked weights
    /// (per-4-row groups, 576B contiguous per superblock step).
    pub fn gemv_q4_fwb_mrp(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        mut rows: u32,
        cols: u32,
        res: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut p_res = res;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
        ];
        unsafe {
            // Depth-2 prefetch + 2 warps/block (64 threads,
            // 8 rows/block): hits 100% SM occupancy headroom and halves wave-tail
            // imbalance on 20-SM GPUs vs 16-row blocks.
            self.quant_gemv_q4_fwb_mrp_d1.launch(
                (rows.div_ceil(8), 1, 1),
                (64, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Persistent SMEM-cached (optional RMSNorm) + Q4_FWB depth-1 GEMV.
    /// Grid: (sm_count * 4, 1, 1), Block: (256, 1, 1) -> 4 blocks/SM.
    /// Requires cols <= 2560, cols % 256 == 0.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_fwb_mrp_d1_persist(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        wn: u64,
        mut rows: u32,
        cols: u32,
        res: u64,
        mut eps: f32,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut p_wn = wn;
        let mut p_res = res;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_wn as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_gemv_q4_fwb_mrp_d1_persist.launch(
                (self.sm_count * 4, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// SwiGLU-fused variant of `gemv_q4_fwb_mrp`: computes
    /// y = W . (silu(gate) * up) with the activation math done in-kernel.
    /// Bit-identical to `swiglu(out, gate, up, cols)` +
    /// `gemv_q4_fwb_mrp(y, w, out, rows, cols, res)`. Requires cols % 256 == 0.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_fwb_mrp_swiglu(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        gate: u64,
        up: u64,
        mut rows: u32,
        cols: u32,
        res: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_g = gate;
        let mut p_u = up;
        let mut p_res = res;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_u as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_fwb_mrp_swiglu.launch(
                (rows.div_ceil(16), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused RMSNorm + warp-packed GEMV: y = W . (rmsnorm(x) * wn).
    /// Bit-identical to `rmsnorm(out, x, wn)` followed by
    /// `gemv_q4_fwb_mrp(y, w, out, rows, cols, res)` — the kernel replicates
    /// rmsnorm_f32's exact 256-thread reduction order and keeps the normalized
    /// x in smem. Requires `cols % 256 == 0` and `cols <= 4096`.
    pub fn gemv_q4_fwb_mrp_rmsnorm(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        wn: u64,
        rows: u32,
        cols: u32,
        res: u64,
        eps: f32,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut p_rows = rows;
        let mut p_res = res;
        let mut p_wn = wn;
        let mut p_eps = eps;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
            &mut p_wn as *mut u64 as *mut c_void,
            &mut p_eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_gemv_q4_fwb_mrp.launch(
                (rows.div_ceil(32), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Batched prefill GEMM: computes y[m][row] = W[row,:] . x[m,:] for
    /// m < p_m tokens (padded tokens are computed but not stored).
    /// `mk` selects the unrolled kernel variant (must be >= m and in {4,8,16}).
    /// All strides are in ELEMENTS. Bit-identical to `gemv_q4_fwb_mrp` per token.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q4_fwb_mrp_batch(
        &self,
        stream: &CudaStream<'_>,
        mk: u32,
        y: u64,
        w: u64,
        x: u64,
        mut rows: u32,
        cols: u32,
        res: u64,
        m: u32,
        y_stride: u64,
        x_stride: u64,
        res_stride: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut p_res = res;
        let mut p_m = m;
        let mut p_ys = y_stride;
        let mut p_xs = x_stride;
        let mut p_rs = res_stride;
        let f = match mk {
            4 => self.gemm_q4_fwb_mrp_m4,
            8 => self.gemm_q4_fwb_mrp_m8,
            16 => self.gemm_q4_fwb_mrp_m16,
            _ => return Err(format!("gemm batch variant {mk} unsupported")),
        };
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_m as *mut u32 as *mut c_void,
            &mut p_ys as *mut u64 as *mut c_void,
            &mut p_xs as *mut u64 as *mut c_void,
            &mut p_rs as *mut u64 as *mut c_void,
        ];
        unsafe {
            f.launch(
                (rows.div_ceil(16), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fill `iop_arr[t] = (pos0+t) | ((pos0+t+1)<<32)` for t < m on-device.
    /// Stream-ordered (no pinned staging), so it is race-free when the host
    /// races ahead enqueueing subsequent chunks. m <= 32.
    pub fn iop_fill_seq(
        &self,
        stream: &CudaStream<'_>,
        iop: u64,
        pos0: u32,
        m: u32,
    ) -> Result<(), String> {
        let mut p_iop = iop;
        let mut p_pos0 = pos0;
        let mut p_m = m;
        let mut params = [
            &mut p_iop as *mut u64 as *mut c_void,
            &mut p_pos0 as *mut u32 as *mut c_void,
            &mut p_m as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.iop_fill_seq.launch(
                (1, 1, 1),
                (32, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Batched RMSNorm over `m` rows: out[r] = rmsnorm(x[r]) with element
    /// strides x_stride/y_stride. Bit-identical to `rmsnorm` per row.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_rows(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        x: u64,
        w: u64,
        mut n: u32,
        mut eps: f32,
        m: u32,
        x_stride: u32,
        y_stride: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_x = x;
        let mut p_w = w;
        let mut p_xs = x_stride;
        let mut p_ys = y_stride;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut p_xs as *mut u32 as *mut c_void,
            &mut p_ys as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_rows_f32.launch(
                (m.max(1), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn vec_copy(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        x: u64,
        mut n: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_x = x;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.vec_copy_f32.launch(
                (n.div_ceil(256).max(1), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(dead_code)]
    pub fn gemv_q4_fwb_mrp_splitk_add(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        mut rows: u32,
        cols: u32,
        mut split_k: u32,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut split_k as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_fwb_mrp_splitk_add.launch(
                (rows.div_ceil(16), 1, split_k),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_fwb_mrp_indexed(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w_base: u64,
        x: u64,
        mut rows: u32,
        cols: u32,
        exp_idx: u64,
        mut k_slot: u32,
        mut exp_stride: u64,
        res: u64,
        batch_y: u32,
        mut y_stride: u64,
        mut x_stride: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w_base;
        let mut p_x = x;
        let mut p_eidx = exp_idx;
        let mut p_res = res;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_eidx as *mut u64 as *mut c_void,
            &mut k_slot as *mut u32 as *mut c_void,
            &mut exp_stride as *mut u64 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
            &mut y_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_fwb_mrp_indexed.launch(
                (rows.div_ceil(16), batch_y.max(1), 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn swiglu_moe(
        &self,
        stream: &CudaStream<'_>,
        buf: u64,
        mut m_inter: u32,
        top_k: u32,
    ) -> Result<(), String> {
        let mut p_buf = buf;
        let mut params = [
            &mut p_buf as *mut u64 as *mut c_void,
            &mut m_inter as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.swiglu_moe_f32.launch(
                (m_inter.div_ceil(256).max(1), top_k.max(1), 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn moe_reduce_add(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        tmp: u64,
        wts: u64,
        mut h: u32,
        mut top_k: u32,
    ) -> Result<(), String> {
        let mut p_x = x;
        let mut p_t = tmp;
        let mut p_w = wts;
        let mut params = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_t as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut h as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.moe_reduce_add_f32.launch(
                (h.div_ceil(256).max(1), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn gemv_f32(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        mut rows: u32,
        mut cols: u32,
    ) -> Result<(), String> {
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.gemv_f32_f32
                .launch((rows, 1, 1), (128, 1, 1), 0, stream.stream, &mut params)
        }
    }

    #[allow(dead_code)]
    pub fn weighted_add_indexed(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        a: u64,
        exp_w: u64,
        mut k_idx: u32,
        mut n: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_a = a;
        let mut p_ew = exp_w;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_ew as *mut u64 as *mut c_void,
            &mut k_idx as *mut u32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.weighted_add_indexed_f32.launch(
                (n.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn embed_q4_k(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        w_q4k: u64,
        tok_dev: u64,
        mut cols: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_w = w_q4k;
        let mut p_tdev = tok_dev;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_tdev as *mut u64 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.embed_q4_k_f32.launch(
                (cols / 256, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Indirect-token embedding for CUDA-graph prefill: token id is read from
    /// `toks_dev[iop.pos - base]` (inverted u32), so one captured graph replays
    /// across the whole prompt as `iop_step_bump` advances the position.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_q4_k_iop(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        w_q4k: u64,
        toks_dev: u64,
        iop: u64,
        mut cols: u32,
        mut base: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_w = w_q4k;
        let mut p_toks = toks_dev;
        let mut p_iop = iop;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_toks as *mut u64 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut base as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.embed_q4_k_iop.launch(
                (cols / 256, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(dead_code)]
    pub fn iop_step_bump(&self, stream: &CudaStream<'_>, iop: u64) -> Result<(), String> {
        let mut p_iop = iop;
        let mut params = [&mut p_iop as *mut u64 as *mut c_void];
        unsafe {
            self.iop_step_bump.launch((1, 1, 1), (1, 1, 1), 0, stream.stream, &mut params)
        }
    }

    #[allow(dead_code)]
    pub fn store_tok_at(
        &self,
        stream: &CudaStream<'_>,
        ring: u64,
        tok_dev: u64,
        mut idx: u32,
    ) -> Result<(), String> {
        let mut p_ring = ring;
        let mut p_tdev = tok_dev;
        let mut params = [
            &mut p_ring as *mut u64 as *mut c_void,
            &mut p_tdev as *mut u64 as *mut c_void,
            &mut idx as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.store_tok_at.launch((1, 1, 1), (1, 1, 1), 0, stream.stream, &mut params)
        }
    }

    /// Fused decode epilogue: tok_dev <- *src, ring[idx] <- !low32(*src),
    /// *src <- 0, iop[0..1] += 1, and (when `counts` != 0) counts[tok] += 1.
    /// Replaces memset + store_tok_at + iop_step_bump + token_count_bump
    /// with a single kernel inside the unrolled decode graph.
    #[allow(clippy::too_many_arguments)]
    pub fn tok_step_epilogue(
        &self,
        stream: &CudaStream<'_>,
        src: u64,
        tok_dev: u64,
        ring: u64,
        mut idx: u32,
        iop: u64,
        counts: u64,
    ) -> Result<(), String> {
        let mut p_src = src;
        let mut p_tdev = tok_dev;
        let mut p_ring = ring;
        let mut p_iop = iop;
        let mut p_counts = counts;
        let mut params = [
            &mut p_src as *mut u64 as *mut c_void,
            &mut p_tdev as *mut u64 as *mut c_void,
            &mut p_ring as *mut u64 as *mut c_void,
            &mut idx as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut p_counts as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.tok_step_epilogue.launch(
                (1, 1, 1),
                (32, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn gemv_q8_0(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        mut rows: u32,
        cols: u32,
    ) -> Result<(), String> {
        let mut n_blocks = cols / 32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_blocks as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q8_0.launch(
                (rows.div_ceil(4), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn kv_cache_write(
        &self,
        stream: &CudaStream<'_>,
        kc: u64,
        vc: u64,
        k: u64,
        v: u64,
        n_kv_heads: u32,
        mut max_seq: u32,
        mut head_dim: u32,
        iop: u64,
    ) -> Result<(), String> {
        let mut p_kc = kc;
        let mut p_vc = vc;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_iop = iop;
        let mut params = [
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.kv_cache_write_f16.launch(
                (n_kv_heads, 1, 1),
                (head_dim, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn gqa_attention(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        q: u64,
        kc: u64,
        vc: u64,
        mut n_q_heads: u32,
        mut n_kv_heads: u32,
        mut head_dim: u32,
        mut max_seq: u32,
        iop: u64,
        mut inv_sqrt_d: f32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_vc = vc;
        let mut p_iop = iop;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut n_q_heads as *mut u32 as *mut c_void,
            &mut n_kv_heads as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut inv_sqrt_d as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.gqa_attention_f16.launch(
                (n_q_heads, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Grouped GQA attention: one block per (kv_head, seq_split); all query
    /// heads sharing a KV head reuse one staged K/V tile. Writes partials.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_group(
        &self,
        stream: &CudaStream<'_>,
        q: u64,
        kc: u64,
        vc: u64,
        part: u64,
        mut n_q_heads: u32,
        mut n_kv_heads: u32,
        mut head_dim: u32,
        mut max_seq: u32,
        iop: u64,
        mut n_splits: u32,
        mut inv_sqrt_d: f32,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_vc = vc;
        let mut p_part = part;
        let mut p_iop = iop;
        let mut params = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_part as *mut u64 as *mut c_void,
            &mut n_q_heads as *mut u32 as *mut c_void,
            &mut n_kv_heads as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut n_splits as *mut u32 as *mut c_void,
            &mut inv_sqrt_d as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.gqa_attn_gqa_f16.launch(
                (n_kv_heads, n_splits, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused grouped GQA attention + atomic last-split parallel merge into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_merged(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        q: u64,
        kc: u64,
        vc: u64,
        part: u64,
        cnt: u64,
        mut n_q_heads: u32,
        mut n_kv_heads: u32,
        mut head_dim: u32,
        mut max_seq: u32,
        iop: u64,
        mut n_splits: u32,
        mut inv_sqrt_d: f32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_vc = vc;
        let mut p_part = part;
        let mut p_cnt = cnt;
        let mut p_iop = iop;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_part as *mut u64 as *mut c_void,
            &mut p_cnt as *mut u64 as *mut c_void,
            &mut n_q_heads as *mut u32 as *mut c_void,
            &mut n_kv_heads as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut n_splits as *mut u32 as *mut c_void,
            &mut inv_sqrt_d as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.gqa_attn_gqa_merged_f16.launch(
                (n_kv_heads, n_splits, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn swiglu_batch(
        &self,
        stream: &CudaStream<'_>,
        gu: u64,
        mut inter: u32,
        m: u32,
        mut stride_elems: u32,
    ) -> Result<(), String> {
        let mut p_gu = gu;
        let mut params = [
            &mut p_gu as *mut u64 as *mut c_void,
            &mut inter as *mut u32 as *mut c_void,
            &mut stride_elems as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.swiglu_batch_f32.launch(
                (inter.div_ceil(1024).max(1), m.max(1), 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Grouped GQA attention with Q8_0 KV cache: one block per (kv_head, seq_split);
    /// all query heads sharing a KV head reuse one staged K/V tile. Writes partials.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_gqa_q8(
        &self,
        stream: &CudaStream<'_>,
        q: u64,
        kc: u64,
        vc: u64,
        part: u64,
        mut n_q_heads: u32,
        mut n_kv_heads: u32,
        mut head_dim: u32,
        mut max_seq: u32,
        iop: u64,
        mut n_splits: u32,
        mut inv_sqrt_d: f32,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_vc = vc;
        let mut p_part = part;
        let mut p_iop = iop;
        let mut params = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_part as *mut u64 as *mut c_void,
            &mut n_q_heads as *mut u32 as *mut c_void,
            &mut n_kv_heads as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut n_splits as *mut u32 as *mut c_void,
            &mut inv_sqrt_d as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.gqa_attn_gqa_q8.launch(
                (n_kv_heads, n_splits, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Merge per-split attention partials into the final attention output.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_merge(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        part: u64,
        mut n_q_heads: u32,
        mut n_kv_heads: u32,
        mut head_dim: u32,
        mut n_splits: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_part = part;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_part as *mut u64 as *mut c_void,
            &mut n_q_heads as *mut u32 as *mut c_void,
            &mut n_kv_heads as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut n_splits as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.gqa_merge_f32.launch(
                (n_q_heads, 1, 1),
                (head_dim.clamp(64, 256), 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// GPU argmax over n f32 logits -> packed u64 at `out`, with repetition
    /// penalty (counts buffer) and up to 4 banned token ids.
    /// Packed layout: (ordered_float_bits << 32) | (0xFFFFFFFF - argmax_idx).
    #[allow(clippy::too_many_arguments)]
    pub fn argmax(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        input: u64,
        counts: u64,
        ban: u64,
        mut n: u32,
        mut penalty: f32,
    ) -> Result<(), String> {
        let blocks = n.div_ceil(2048).max(1);
        let mut p_out = out;
        let mut p_in = input;
        let mut p_counts = counts;
        let mut p_ban = ban;
        let mut params = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_counts as *mut u64 as *mut c_void,
            &mut p_ban as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut penalty as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.argmax_f32.launch(
                (blocks, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Increment counts[token] for the token written by argmax (p_tok = packed u64).
    pub fn token_count_bump(
        &self,
        stream: &CudaStream<'_>,
        counts: u64,
        tok_dev: u64,
    ) -> Result<(), String> {
        let mut p_counts = counts;
        let mut p_tok = tok_dev;
        let mut params = [
            &mut p_counts as *mut u64 as *mut c_void,
            &mut p_tok as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.token_count_bump.launch(
                (1, 1, 1),
                (32, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn moe_topk_softmax(
        &self,
        stream: &CudaStream<'_>,
        indices: u64,
        weights: u64,
        logits: u64,
        mut n_experts: u32,
        mut top_k: u32,
    ) -> Result<(), String> {
        let mut p_ind = indices;
        let mut p_w = weights;
        let mut p_log = logits;
        let mut params = [
            &mut p_ind as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_log as *mut u64 as *mut c_void,
            &mut n_experts as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.moe_topk_softmax_f32
                .launch((1, 1, 1), (32, 1, 1), 0, stream.stream, &mut params)
        }
    }

    pub fn qk_rmsnorm(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w: u64,
        mut n_heads: u32,
        mut head_dim: u32,
        mut eps: f32,
    ) -> Result<(), String> {
        let mut p_x = x;
        let mut p_w = w;
        let mut params = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut n_heads as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.qk_rmsnorm_f32.launch(
                (n_heads, 1, 1),
                (head_dim, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused per-head QK RMSNorm + RoPE + KV-cache f16 write.
    /// One block per head; K-head blocks also store K (roped) and V to cache.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rope_kv(
        &self,
        stream: &CudaStream<'_>,
        q: u64,
        k: u64,
        v: u64,
        qw: u64,
        kw: u64,
        kc: u64,
        vc: u64,
        iop: u64,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq: u32,
        theta: f32,
        eps: f32,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_qw = qw;
        let mut p_kw = kw;
        let mut p_kc = kc;
        let mut p_vc = vc;
        let mut p_iop = iop;
        let mut p_nq = n_q_heads;
        let mut p_nkv = n_kv_heads;
        let mut p_hd = head_dim;
        let mut p_ms = max_seq;
        let mut p_theta = theta;
        let mut p_eps = eps;
        let mut params = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_qw as *mut u64 as *mut c_void,
            &mut p_kw as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut p_nq as *mut u32 as *mut c_void,
            &mut p_nkv as *mut u32 as *mut c_void,
            &mut p_hd as *mut u32 as *mut c_void,
            &mut p_ms as *mut u32 as *mut c_void,
            &mut p_theta as *mut f32 as *mut c_void,
            &mut p_eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.qk_rope_kv_f16.launch(
                (n_q_heads + n_kv_heads, 1, 1),
                (head_dim / 2, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused batched per-head QK RMSNorm + RoPE + FP16 KV-cache write for m rows in qkv.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rope_kv_batch(
        &self,
        stream: &CudaStream<'_>,
        qkv: u64,
        qw: u64,
        kw: u64,
        kc: u64,
        vc: u64,
        iop_arr: u64,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq: u32,
        theta: f32,
        eps: f32,
        m: u32,
    ) -> Result<(), String> {
        let mut p_qkv = qkv;
        let mut p_qw = qw;
        let mut p_kw = kw;
        let mut p_kc = kc;
        let mut p_vc = vc;
        let mut p_iop = iop_arr;
        let mut p_nq = n_q_heads;
        let mut p_nkv = n_kv_heads;
        let mut p_hd = head_dim;
        let mut p_ms = max_seq;
        let mut p_theta = theta;
        let mut p_eps = eps;
        let mut params = [
            &mut p_qkv as *mut u64 as *mut c_void,
            &mut p_qw as *mut u64 as *mut c_void,
            &mut p_kw as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut p_nq as *mut u32 as *mut c_void,
            &mut p_nkv as *mut u32 as *mut c_void,
            &mut p_hd as *mut u32 as *mut c_void,
            &mut p_ms as *mut u32 as *mut c_void,
            &mut p_theta as *mut f32 as *mut c_void,
            &mut p_eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.qk_rope_kv_batch_f16.launch(
                (n_q_heads + n_kv_heads, m, 1),
                (head_dim / 2, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused per-head QK RMSNorm + RoPE + KV-cache Q8_0 write.
    /// One block per head; K-head blocks also quantize and store K (roped) and V to cache.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rope_kv_q8(
        &self,
        stream: &CudaStream<'_>,
        q: u64,
        k: u64,
        v: u64,
        qw: u64,
        kw: u64,
        kc: u64,
        vc: u64,
        iop: u64,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq: u32,
        theta: f32,
        eps: f32,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_qw = qw;
        let mut p_kw = kw;
        let mut p_kc = kc;
        let mut p_vc = vc;
        let mut p_iop = iop;
        let mut p_nq = n_q_heads;
        let mut p_nkv = n_kv_heads;
        let mut p_hd = head_dim;
        let mut p_ms = max_seq;
        let mut p_theta = theta;
        let mut p_eps = eps;
        let mut params = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_qw as *mut u64 as *mut c_void,
            &mut p_kw as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut p_nq as *mut u32 as *mut c_void,
            &mut p_nkv as *mut u32 as *mut c_void,
            &mut p_hd as *mut u32 as *mut c_void,
            &mut p_ms as *mut u32 as *mut c_void,
            &mut p_theta as *mut f32 as *mut c_void,
            &mut p_eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.qk_rope_kv_q8.launch(
                (n_q_heads + n_kv_heads, 1, 1),
                (head_dim / 2, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_bailing(
        &self,
        stream: &CudaStream<'_>,
        indices: u64,
        weights: u64,
        logits: u64,
        bias: u64,
        mut n_experts: u32,
        mut top_k: u32,
        mut n_group: u32,
        mut topk_group: u32,
        mut scale: f32,
    ) -> Result<(), String> {
        let mut p_ind = indices;
        let mut p_w = weights;
        let mut p_log = logits;
        let mut p_bias = bias;
        let mut params = [
            &mut p_ind as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_log as *mut u64 as *mut c_void,
            &mut p_bias as *mut u64 as *mut c_void,
            &mut n_experts as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
            &mut n_group as *mut u32 as *mut c_void,
            &mut topk_group as *mut u32 as *mut c_void,
            &mut scale as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.moe_topk_bailing_f32
                .launch((1, 1, 1), (128, 1, 1), 0, stream.stream, &mut params)
        }
    }

    #[allow(dead_code)]
    pub fn conv1d_silu(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        x: u64,
        state: u64,
        w: u64,
        mut dim: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_x = x;
        let mut p_st = state;
        let mut p_w = w;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_st as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut dim as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.conv1d_silu_f32.launch(
                (dim.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub fn kda_step(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        n_heads: u32,
        mut inv_sqrt_hd: f32,
        mut lower_bound: f32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_g = g;
        let mut p_b = beta;
        let mut p_a = a_log;
        let mut p_dt = dt_bias;
        let mut p_st = state;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_dt as *mut u64 as *mut c_void,
            &mut p_st as *mut u64 as *mut c_void,
            &mut inv_sqrt_hd as *mut f32 as *mut c_void,
            &mut lower_bound as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.kda_step_f32
                .launch((n_heads, 1, 1), (128, 1, 1), 0, stream.stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gated(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        x: u64,
        g: u64,
        w: u64,
        n_heads: u32,
        mut hd: u32,
        mut eps: f32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_x = x;
        let mut p_g = g;
        let mut p_w = w;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_gated_f32
                .launch((n_heads, 1, 1), (hd, 1, 1), 0, stream.stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_interleave(
        &self,
        stream: &CudaStream<'_>,
        vec: u64,
        n_heads: u32,
        mut head_stride: u32,
        mut offset: u32,
        mut rot_dim: u32,
        iop: u64,
        mut theta: f32,
    ) -> Result<(), String> {
        let mut p_vec = vec;
        let mut p_iop = iop;
        let mut params = [
            &mut p_vec as *mut u64 as *mut c_void,
            &mut head_stride as *mut u32 as *mut c_void,
            &mut offset as *mut u32 as *mut c_void,
            &mut rot_dim as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.rope_interleave_f32.launch(
                (n_heads, 1, 1),
                (rot_dim / 2, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batched_gemv_f32(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        x: u64,
        n_heads: u32,
        mut out_dim: u32,
        mut in_dim: u32,
        mut y_stride: u32,
        mut x_stride: u32,
        mut x_off: u32,
    ) -> Result<(), String> {
        let mut p_y = y;
        let mut p_w = w;
        let mut p_x = x;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut out_dim as *mut u32 as *mut c_void,
            &mut in_dim as *mut u32 as *mut c_void,
            &mut y_stride as *mut u32 as *mut c_void,
            &mut x_stride as *mut u32 as *mut c_void,
            &mut x_off as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.batched_gemv_f32.launch(
                (out_dim.div_ceil(4), n_heads, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn mla_kv_write(
        &self,
        stream: &CudaStream<'_>,
        kc: u64,
        kv: u64,
        mut dim: u32,
        iop: u64,
        mut max_seq: u32,
    ) -> Result<(), String> {
        let mut p_kc = kc;
        let mut p_kv = kv;
        let mut p_iop = iop;
        let mut params = [
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_kv as *mut u64 as *mut c_void,
            &mut dim as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.mla_kv_write_f16.launch(
                (dim.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_attn(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        q: u64,
        kc: u64,
        n_heads: u32,
        mut k_dim: u32,
        mut v_dim: u32,
        iop: u64,
        mut inv_sqrt_d: f32,
        mut max_seq: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_iop = iop;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut k_dim as *mut u32 as *mut c_void,
            &mut v_dim as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut inv_sqrt_d as *mut f32 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.mla_attn_f16.launch(
                (n_heads, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Split-seq MLA attention: one block per (head, seq_split) writes an
    /// unnormalized (m, l, acc[0..v_dim]) partial to `part`.
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attn_split(
        &self,
        stream: &CudaStream<'_>,
        q: u64,
        kc: u64,
        part: u64,
        n_heads: u32,
        mut k_dim: u32,
        mut v_dim: u32,
        iop: u64,
        mut inv_sqrt_d: f32,
        mut n_splits: u32,
        mut max_seq: u32,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_part = part;
        let mut p_iop = iop;
        let mut params = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut k_dim as *mut u32 as *mut c_void,
            &mut v_dim as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut inv_sqrt_d as *mut f32 as *mut c_void,
            &mut p_part as *mut u64 as *mut c_void,
            &mut n_splits as *mut u32 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.mla_attn_f16_sp.launch(
                (n_heads, n_splits, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Warp-private variant of mla_attn_split: same grid/params, uses the
    /// barrier-free per-warp-accumulator kernel (fast path dims only).
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attn_split_warp(
        &self,
        stream: &CudaStream<'_>,
        q: u64,
        kc: u64,
        part: u64,
        n_heads: u32,
        mut k_dim: u32,
        mut v_dim: u32,
        iop: u64,
        mut inv_sqrt_d: f32,
        mut n_splits: u32,
        mut max_seq: u32,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_kc = kc;
        let mut p_part = part;
        let mut p_iop = iop;
        let mut params = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut k_dim as *mut u32 as *mut c_void,
            &mut v_dim as *mut u32 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut inv_sqrt_d as *mut f32 as *mut c_void,
            &mut p_part as *mut u64 as *mut c_void,
            &mut n_splits as *mut u32 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.mla_attn_f16_spw.launch(
                (n_heads, n_splits, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused MLA RoPE + KV write: ropes q-head rope dims straight into the
    /// absorbed-query buffer's rope slots, ropes the kv-latent rope dims in
    /// place, then copies kva[0..kdim] -> kc[pos*kdim] as f16.
    /// Replaces rope_interleave(qb) + rope_interleave(kva) + copy_heads_slice
    /// + mla_kv_write.
    #[allow(clippy::too_many_arguments)]
    pub fn mla_rope(
        &self,
        stream: &CudaStream<'_>,
        qb: u64,
        qabs: u64,
        kva: u64,
        kc: u64,
        iop: u64,
        mut theta: f32,
        mut n_heads: u32,
        mut rot_dim: u32,
        mut hs_q: u32,
        mut off_q: u32,
        mut hs_d: u32,
        mut off_d: u32,
        mut hs_k: u32,
        mut off_k: u32,
        mut kdim: u32,
        mut max_seq: u32,
    ) -> Result<(), String> {
        let mut p_qb = qb;
        let mut p_qabs = qabs;
        let mut p_kva = kva;
        let mut p_kc = kc;
        let mut p_iop = iop;
        let mut params = [
            &mut p_qb as *mut u64 as *mut c_void,
            &mut p_qabs as *mut u64 as *mut c_void,
            &mut p_kva as *mut u64 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
            &mut n_heads as *mut u32 as *mut c_void,
            &mut rot_dim as *mut u32 as *mut c_void,
            &mut hs_q as *mut u32 as *mut c_void,
            &mut off_q as *mut u32 as *mut c_void,
            &mut hs_d as *mut u32 as *mut c_void,
            &mut off_d as *mut u32 as *mut c_void,
            &mut hs_k as *mut u32 as *mut c_void,
            &mut off_k as *mut u32 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut kdim as *mut u32 as *mut c_void,
            &mut max_seq as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.mla_rope_f32.launch(
                (1, 1, 1),
                (1024, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Merge MLA split partials into the final attention output.
    pub fn mla_attn_merge(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        part: u64,
        n_heads: u32,
        mut v_dim: u32,
        mut n_splits: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_part = part;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_part as *mut u64 as *mut c_void,
            &mut v_dim as *mut u32 as *mut c_void,
            &mut n_splits as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.mla_attn_merge_f32.launch(
                (n_heads, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(dead_code)]
    pub fn scale_heads_sigmoid(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        gate: u64,
        n_heads: u32,
        mut hd: u32,
    ) -> Result<(), String> {
        let mut p_x = x;
        let mut p_g = gate;
        let mut params = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.scale_heads_sigmoid_f32
                .launch((n_heads, 1, 1), (hd, 1, 1), 0, stream.stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_heads_slice(
        &self,
        stream: &CudaStream<'_>,
        dst: u64,
        src: u64,
        n_heads: u32,
        mut dst_stride: u32,
        mut dst_off: u32,
        mut src_stride: u32,
        mut src_off: u32,
        mut len: u32,
    ) -> Result<(), String> {
        let mut p_dst = dst;
        let mut p_src = src;
        let mut params = [
            &mut p_dst as *mut u64 as *mut c_void,
            &mut p_src as *mut u64 as *mut c_void,
            &mut dst_stride as *mut u32 as *mut c_void,
            &mut dst_off as *mut u32 as *mut c_void,
            &mut src_stride as *mut u32 as *mut c_void,
            &mut src_off as *mut u32 as *mut c_void,
            &mut len as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.copy_heads_slice_f32
                .launch((n_heads, 1, 1), (len, 1, 1), 0, stream.stream, &mut params)
        }
    }

    #[allow(dead_code)]
    pub fn embed_q4_fwb(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        w_packed: u64,
        tok_dev: u64,
        mut cols: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_w = w_packed;
        let mut p_tdev = tok_dev;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_tdev as *mut u64 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.embed_q4_fwb_f32.launch(
                (cols / 256, 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn weighted_add(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        src: u64,
        mut weight: f32,
        mut n: u32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_src = src;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_src as *mut u64 as *mut c_void,
            &mut weight as *mut f32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.weighted_add_f32.launch(
                ((n / 4).div_ceil(256).max(1), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kda_step_sharded(
        &self,
        stream: &CudaStream<'_>,
        out: u64,
        state: u64,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        alog: u64,
        dt_bias: u64,
        mut n_heads: u32,
        mut head_dim: u32,
        mut lower_bound: f32,
    ) -> Result<(), String> {
        let mut p_out = out;
        let mut p_state = state;
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_g = g;
        let mut p_beta = beta;
        let mut p_alog = alog;
        let mut p_dt_bias = dt_bias;
        let mut params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_state as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_beta as *mut u64 as *mut c_void,
            &mut p_alog as *mut u64 as *mut c_void,
            &mut p_dt_bias as *mut u64 as *mut c_void,
            &mut n_heads as *mut u32 as *mut c_void,
            &mut head_dim as *mut u32 as *mut c_void,
            &mut lower_bound as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.kda_step_sharded_f32.launch(
                (n_heads, 8, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_qkv(
        &self,
        stream: &CudaStream<'_>,
        cq: u64,
        ck: u64,
        cv: u64,
        q: u64,
        k: u64,
        v: u64,
        stq: u64,
        stk: u64,
        stv: u64,
        wq: u64,
        wk: u64,
        wv: u64,
        mut dim: u32,
    ) -> Result<(), String> {
        let mut p_cq = cq;
        let mut p_ck = ck;
        let mut p_cv = cv;
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_stq = stq;
        let mut p_stk = stk;
        let mut p_stv = stv;
        let mut p_wq = wq;
        let mut p_wk = wk;
        let mut p_wv = wv;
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
            self.conv1d_silu_qkv_f32.launch(
                (dim.div_ceil(256).max(1), 3, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    pub fn gemv_f16(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w_f16: u64,
        x: u64,
        mut rows: u32,
        mut cols: u32,
    ) -> Result<(), String> {
        let mut p_y = y;
        let mut p_w = w_f16;
        let mut p_x = x;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.gemv_f16_f32.launch(
                (rows.div_ceil(4).max(1), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused rmsnorm -> MoE router GEMV (f16 weights). Bit-identical to
    /// `rmsnorm` followed by `gemv_f16`: the normed vector is also written
    /// to `out_x` for downstream consumers (top-k experts, shared expert,
    /// indexed w_gu_exps GEMV, DP4A quantizer). Requires cols % 256 == 0 and
    /// cols <= 4096.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gemv_f16(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w_f16: u64,
        x_in: u64,
        out_x: u64,
        wn: u64,
        mut rows: u32,
        mut cols: u32,
        mut eps: f32,
    ) -> Result<(), String> {
        let mut p_y = y;
        let mut p_w = w_f16;
        let mut p_x = x_in;
        let mut p_out = out_x;
        let mut p_wn = wn;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_wn as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_gemv_f16_f32.launch(
                (rows.div_ceil(4).max(1), 1, 1),
                (256, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batched_gemv_f16(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w_f16: u64,
        x: u64,
        gate_opt: u64,
        mut out_dim: u32,
        mut in_dim: u32,
        n_heads: u32,
        mut y_stride: u32,
        mut x_stride: u32,
        mut x_off: u32,
    ) -> Result<(), String> {
        let mut p_y = y;
        let mut p_w = w_f16;
        let mut p_x = x;
        let mut p_gate = gate_opt;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_gate as *mut u64 as *mut c_void,
            &mut out_dim as *mut u32 as *mut c_void,
            &mut in_dim as *mut u32 as *mut c_void,
            &mut y_stride as *mut u32 as *mut c_void,
            &mut x_stride as *mut u32 as *mut c_void,
            &mut x_off as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.batched_gemv_f16_f32.launch(
                (out_dim.div_ceil(4).max(1), n_heads.max(1), 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantize_q8_1(
        &self,
        stream: &CudaStream<'_>,
        qx: u64,
        x: u64,
        cols: u32,
        batch_y: u32,
        mut qx_stride: u64,
        mut x_stride: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / 256;
        let mut p_qx = qx;
        let mut p_x = x;
        let mut params = [
            &mut p_qx as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.quantize_q8_1_fwb_f32.launch(
                (n_super.max(1), batch_y.max(1), 1),
                (32, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused SwiGLU + Q8_1 quantize for batched MoE GU buffers.
    /// x layout per slot: [gate: cols f32][up: cols f32]; result =
    /// quantize(silu(gate) * up). `up_off` = cols*4 (byte offset to up half).
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_q8_1_swiglu(
        &self,
        stream: &CudaStream<'_>,
        qx: u64,
        x: u64,
        cols: u32,
        batch_y: u32,
        mut qx_stride: u64,
        mut x_stride: u64,
        mut up_off: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / 256;
        let mut p_qx = qx;
        let mut p_x = x;
        let mut params = [
            &mut p_qx as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
            &mut up_off as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.quantize_q8_1_swiglu_fwb_f32.launch(
                (n_super.max(1), batch_y.max(1), 1),
                (32, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_fwb_mrp_dp4a(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        qx: u64,
        mut rows: u32,
        cols: u32,
        res: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / 256;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_qx = qx;
        let mut p_res = res;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_qx as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_fwb_mrp_dp4a.launch(
                (rows.div_ceil(16).max(1), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Batched (prefill) DP4A GEMM: per-token math identical to
    /// `gemv_q4_fwb_mrp_dp4a`. Strides are in BYTES; `res_stride` must be 0
    /// when `res == 0` (the kernel adds res_stride*ctaid.y unconditionally).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_fwb_mrp_dp4a_batch(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w: u64,
        qx: u64,
        mut rows: u32,
        cols: u32,
        res: u64,
        m: u32,
        mut y_stride: u64,
        mut x_stride: u64,
        mut res_stride: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_y = y;
        let mut p_w = w;
        let mut p_qx = qx;
        let mut p_res = res;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_qx as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
            &mut y_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
            &mut res_stride as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_fwb_mrp_dp4a_batch.launch(
                (rows.div_ceil(16).max(1), m.max(1), 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q4_fwb_mrp_dp4a_indexed(
        &self,
        stream: &CudaStream<'_>,
        y: u64,
        w_base: u64,
        qx: u64,
        mut rows: u32,
        cols: u32,
        exp_idx: u64,
        mut k_slot: u32,
        mut exp_stride: u64,
        res: u64,
        batch_y: u32,
        mut y_stride: u64,
        mut x_stride: u64,
    ) -> Result<(), String> {
        let mut n_super = cols / 256;
        let mut p_y = y;
        let mut p_w = w_base;
        let mut p_qx = qx;
        let mut p_eidx = exp_idx;
        let mut p_res = res;
        let mut params = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_qx as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut p_eidx as *mut u64 as *mut c_void,
            &mut k_slot as *mut u32 as *mut c_void,
            &mut exp_stride as *mut u64 as *mut c_void,
            &mut p_res as *mut u64 as *mut c_void,
            &mut y_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
        ];
        unsafe {
            self.quant_gemv_q4_fwb_mrp_dp4a_indexed.launch(
                (rows.div_ceil(16).max(1), batch_y.max(1), 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_reduce(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_base: u64,
        x_base: u64,
        exp_idx: u64,
        exp_wts: u64,
        mut rows: u32,
        cols: u32,
        mut exp_stride: u64,
        mut x_stride: u64,
        mut n_slots: u32,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_x = x;
        let mut p_w = w_base;
        let mut p_xb = x_base;
        let mut p_eidx = exp_idx;
        let mut p_ewts = exp_wts;
        let mut params = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_xb as *mut u64 as *mut c_void,
            &mut p_eidx as *mut u64 as *mut c_void,
            &mut p_ewts as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut exp_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
            &mut n_slots as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.moe_down_reduce_f32.launch(
                (rows.div_ceil(8).max(1), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    /// Fused variant of [`Self::moe_down_reduce`]: computes silu(gate)*up
    /// inline in the x-load path. `x_base` must point at the per-slot
    /// [gate | up] buffer (slot stride = 2*cols*4). Bit-identical to
    /// `swiglu_moe` + `moe_down_reduce`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_reduce_swiglu(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_base: u64,
        x_base: u64,
        exp_idx: u64,
        exp_wts: u64,
        mut rows: u32,
        cols: u32,
        mut exp_stride: u64,
        mut x_stride: u64,
        mut n_slots: u32,
    ) -> Result<(), String> {
        let mut n_super = cols / Q4_FWB_BLOCK_SIZE as u32;
        let mut p_x = x;
        let mut p_w = w_base;
        let mut p_xb = x_base;
        let mut p_eidx = exp_idx;
        let mut p_ewts = exp_wts;
        let mut params = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_xb as *mut u64 as *mut c_void,
            &mut p_eidx as *mut u64 as *mut c_void,
            &mut p_ewts as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut exp_stride as *mut u64 as *mut c_void,
            &mut x_stride as *mut u64 as *mut c_void,
            &mut n_slots as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.moe_down_reduce_swiglu_f32.launch(
                (rows.div_ceil(8).max(1), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_reduce_dp4a(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_base: u64,
        qx_base: u64,
        part: u64,
        exp_idx: u64,
        exp_wts: u64,
        mut rows: u32,
        cols: u32,
        mut exp_stride: u64,
        mut qx_stride: u64,
        mut n_slots: u32,
    ) -> Result<(), String> {
        let mut n_super = cols / 256;
        // Phase 1: slot-split partial dots -> part[k*rows + row]
        let mut p_out = part;
        let mut p_w = w_base;
        let mut p_qx = qx_base;
        let mut p_eidx = exp_idx;
        let mut mdr_params = [
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_qx as *mut u64 as *mut c_void,
            &mut p_eidx as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut exp_stride as *mut u64 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
            &mut n_slots as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.moe_down_part_dp4a_f32.launch(
                (rows.div_ceil(8).max(1), n_slots.max(1), 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut mdr_params,
            )?;
        }
        // Phase 2: deterministic weighted reduce x += sum_k w_k * part[k]
        self.moe_reduce_add(stream, x, part, exp_wts, rows, n_slots)
    }

    /// Legacy fused variant (single launch, serial over slots) — kept for
    /// A/B benchmarking via FIREWEB_MOE_FUSED.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_reduce_dp4a_fused(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_base: u64,
        qx_base: u64,
        exp_idx: u64,
        exp_wts: u64,
        mut rows: u32,
        cols: u32,
        mut exp_stride: u64,
        mut qx_stride: u64,
        mut n_slots: u32,
    ) -> Result<(), String> {
        let mut n_super = cols / 256;
        let mut p_x = x;
        let mut p_w = w_base;
        let mut p_qx = qx_base;
        let mut p_eidx = exp_idx;
        let mut p_ewts = exp_wts;
        let mut params = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_qx as *mut u64 as *mut c_void,
            &mut p_eidx as *mut u64 as *mut c_void,
            &mut p_ewts as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_super as *mut u32 as *mut c_void,
            &mut exp_stride as *mut u64 as *mut c_void,
            &mut qx_stride as *mut u64 as *mut c_void,
            &mut n_slots as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.moe_down_reduce_dp4a_f32.launch(
                (rows.div_ceil(8).max(1), 1, 1),
                (128, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }

    #[allow(dead_code)]
    pub fn store_tok_bump(
        &self,
        stream: &CudaStream<'_>,
        ring: u64,
        tok_dev: u64,
        iop: u64,
        counts_opt: u64,
        mut step_i: u32,
    ) -> Result<(), String> {
        let mut p_ring = ring;
        let mut p_tdev = tok_dev;
        let mut p_iop = iop;
        let mut p_counts = counts_opt;
        let mut params = [
            &mut p_ring as *mut u64 as *mut c_void,
            &mut p_tdev as *mut u64 as *mut c_void,
            &mut p_iop as *mut u64 as *mut c_void,
            &mut p_counts as *mut u64 as *mut c_void,
            &mut step_i as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.store_tok_bump_f32.launch(
                (1, 1, 1),
                (1, 1, 1),
                0,
                stream.stream,
                &mut params,
            )
        }
    }
}

#[derive(Clone, Copy)]
pub struct TransformerConfig {
    pub name: &'static str,
    pub n_layers: usize,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub max_seq: u32,
    pub n_experts: u32, // 0 = dense, >0 = MoE
    pub top_k: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    // Extended hybrid MoE / KDA / MLA fields (0/false when unused)
    pub moe_inter: u32,
    pub n_exp_groups: u32,
    pub topk_group: u32,
    pub routed_scale: f32,
    pub bailing_gate: bool,
    pub kda_lower_bound: f32,
    pub mla_q_lora: u32,
    pub mla_kv_lora: u32,
    pub mla_qk_nope: u32,
    pub mla_rope_dim: u32,
    pub mla_v_dim: u32,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            name: "",
            n_layers: 0,
            hidden_dim: 0,
            intermediate_dim: 0,
            n_q_heads: 0,
            n_kv_heads: 0,
            head_dim: 128,
            max_seq: 512,
            n_experts: 0,
            top_k: 0,
            rope_theta: 10000.0,
            rms_eps: 1e-6,
            moe_inter: 0,
            n_exp_groups: 0,
            topk_group: 0,
            routed_scale: 1.0,
            bailing_gate: false,
            kda_lower_bound: -5.0,
            mla_q_lora: 0,
            mla_kv_lora: 0,
            mla_qk_nope: 0,
            mla_rope_dim: 0,
            mla_v_dim: 0,
        }
    }
}

pub struct KdaLayerGpu<'a> {
    pub w_qkvfg: DeviceBuf<'a>,
    pub w_beta: DeviceBuf<'a>,
    pub conv_w_q: DeviceBuf<'a>,
    pub conv_w_k: DeviceBuf<'a>,
    pub conv_w_v: DeviceBuf<'a>,
    pub conv_st_q: DeviceBuf<'a>,
    pub conv_st_k: DeviceBuf<'a>,
    pub conv_st_v: DeviceBuf<'a>,
    pub ssm_a: DeviceBuf<'a>,
    pub ssm_dt_bias: DeviceBuf<'a>,
    pub ssm_norm: DeviceBuf<'a>,
    pub ssm_state: DeviceBuf<'a>,
    pub beta_fused: bool,
}

pub struct MlaLayerGpu<'a> {
    pub w_qa: DeviceBuf<'a>,
    pub q_a_norm: DeviceBuf<'a>,
    pub w_qb: DeviceBuf<'a>,
    pub w_kv_a: DeviceBuf<'a>,
    pub kv_a_norm: DeviceBuf<'a>,
    pub w_kb: DeviceBuf<'a>,
    pub w_vb: DeviceBuf<'a>,
    pub w_gate: Option<DeviceBuf<'a>>,
    pub kb_is_f16: bool,
    pub vb_is_f16: bool,
    /// w_qa|w_kv_a|w_gate packed into one blob (row order qa,kva,gate) and
    /// hs.mla_qa/kva/gate are contiguous slices of one buffer -> the three
    /// input GEMVs can run as a single launch.
    pub qka_packed: bool,
}

pub struct MoeLayerGpu<'a> {
    pub w_router: DeviceBuf<'a>,
    pub exp_bias: Option<DeviceBuf<'a>>,
    pub w_gu_exps: DeviceBuf<'a>,
    pub w_down_exps: DeviceBuf<'a>,
    pub exp_gu_stride: usize,
    pub exp_down_stride: usize,
    pub shexp_gu: Option<DeviceBuf<'a>>,
    pub shexp_down: Option<DeviceBuf<'a>>,
    pub shexp_inter: u32,
    pub router_is_f16: bool,
    pub shexp_batched: bool,
}

pub struct HybridScratch<'a> {
    // KDA buffers (dim = n_q_heads * head_dim)
    pub kda_qkvfg: DeviceBuf<'a>,
    pub kda_cq: DeviceBuf<'a>,
    pub kda_ck: DeviceBuf<'a>,
    pub kda_cv: DeviceBuf<'a>,
    pub kda_beta: DeviceBuf<'a>,
    // MLA buffers
    pub mla_qa: DeviceBuf<'a>,
    pub mla_qb: DeviceBuf<'a>,
    pub mla_kva: DeviceBuf<'a>,
    pub mla_q_abs: DeviceBuf<'a>,
    pub mla_c: DeviceBuf<'a>,
    pub mla_gate: DeviceBuf<'a>,
    /// Split-seq MLA attention partials: n_heads * ATTENTION_SPLITS_MAX * (kv_lora + 2) f32.
    pub mla_attn_part: DeviceBuf<'a>,
}

impl TransformerConfig {
    pub fn q4_matrix_bytes(rows: u32, cols: u32) -> usize {
        (rows as usize) * (cols as usize / Q4_FWB_BLOCK_SIZE) * Q4_FWB_BYTES
    }
}

pub struct TransformerLayerGpu<'a> {
    pub attn_norm_w: DeviceBuf<'a>,
    pub ffn_norm_w: DeviceBuf<'a>,
    pub wq: DeviceBuf<'a>,
    pub wk: DeviceBuf<'a>,
    pub wv: DeviceBuf<'a>,
    pub wo: DeviceBuf<'a>,
    pub k_cache: DeviceBuf<'a>,
    pub v_cache: DeviceBuf<'a>,
    // Dense FFN or MoE experts (Q4_0)
    pub w_gate: Vec<DeviceBuf<'a>>,
    pub w_up: Vec<DeviceBuf<'a>>,
    pub w_down: Vec<DeviceBuf<'a>>,
    pub w_router: Option<DeviceBuf<'a>>,
    // Optional per-head Q/K RMSNorm weights (Qwen3 attn_q_norm / attn_k_norm)
    pub q_norm_w: Option<DeviceBuf<'a>>,
    pub k_norm_w: Option<DeviceBuf<'a>>,
    /// Fused QKV weight (rows = q_dim + 2*kv_dim, same cols as wq/wk/wv).
    /// When present, wq/wk/wv are unused dummies and one GEMV produces q|k|v.
    pub wqkv: Option<DeviceBuf<'a>>,
    /// Fused gate+up weight (rows = 2*inter). When present, w_gate[0]/w_up[0]
    /// are unused dummies and one GEMV produces gate|up.
    pub wgu: Option<DeviceBuf<'a>>,
    /// Optional KDA (Kimi Delta Attention) layer state & weights.
    pub kda: Option<KdaLayerGpu<'a>>,
    /// Optional MLA (Multi-Head Latent Attention) layer weights.
    pub mla: Option<MlaLayerGpu<'a>>,
    /// Optional CUDA-Graph-native indexed MoE layer weights.
    pub moe: Option<MoeLayerGpu<'a>>,
}

pub struct TransformerEngine<'a> {
    pub cfg: TransformerConfig,
    pub layers: Vec<TransformerLayerGpu<'a>>,
    pub x: DeviceBuf<'a>,
    pub xb: DeviceBuf<'a>,
    pub q: DeviceBuf<'a>,
    pub k: DeviceBuf<'a>,
    pub v: DeviceBuf<'a>,
    pub attn_out: DeviceBuf<'a>,
    pub gate: DeviceBuf<'a>,
    pub up: DeviceBuf<'a>,
    pub ffn_out: DeviceBuf<'a>,
    pub expert_tmp: DeviceBuf<'a>,
    pub router_logits: DeviceBuf<'a>,
    pub expert_indices: DeviceBuf<'a>,
    pub expert_weights: DeviceBuf<'a>,
    /// Scratch for grouped-GQA attention partials (shared across layers).
    pub attn_part: DeviceBuf<'a>,
    /// Device u64: [pos: u32 | seq_len: u32 << 32] read by pos-dependent kernels.
    pub iop: DeviceBuf<'a>,
    /// Pinned staging for iop; a graph memcpy node re-reads it every replay.
    pub iop_pinned: PinnedBuf<'a>,
    /// Owners of the fused q|k|v and gate|up activation buffers (q/k/v/gate/up
    /// are non-owning views into these when fusion is active).
    /// Held only for ownership — the Drop impl frees the allocations.
    #[allow(dead_code)]
    pub qkv_buf: Option<DeviceBuf<'a>>,
    #[allow(dead_code)]
    pub gu_buf: Option<DeviceBuf<'a>>,
    /// True when all Q4_FWB weights are in warp-packed layout (mrp kernel).
    pub gemv_packed: bool,
    /// Optional scratch buffers for KDA / MLA hybrid layers.
    pub hybrid: Option<HybridScratch<'a>>,
    /// Quantized Q8_1 activation scratch for single-vector dp4a GEMVs.
    pub qx_xb: DeviceBuf<'a>,
    /// Quantized Q8_1 activation scratch for MoE down-projection dp4a GEMVs.
    pub qx_moe: DeviceBuf<'a>,
    /// True when dp4a Q4_FWB GEMV path is enabled.
    pub use_dp4a: bool,
    /// True when standard GQA KV caches use Q8_0 quantization instead of F16.
    pub kv_is_q8: bool,
}

/// Sequence splits per KV head for the grouped attention kernel.
/// Max seq-splits the scratch buffer is sized for; runtime picks <= this.
pub const ATTENTION_SPLITS_MAX: u32 = 16;

/// Seq-split count for the grouped attention kernel at a given context length.
/// NOTE: inside CUDA graph capture this is frozen at capture-time seq_len;
/// 8 splits wins at long context and costs little at short context.
pub fn attention_splits(max_seq: u32) -> u32 {
    if let Ok(v) = std::env::var("FIREWEB_ATTN_SPLITS") {
        if let Ok(n) = v.parse::<u32>() {
            return n.clamp(1, ATTENTION_SPLITS_MAX);
        }
    }
    if max_seq <= 640 {
        4
    } else if max_seq <= 2560 {
        5
    } else {
        ATTENTION_SPLITS_MAX
    }
}

/// Max seq-splits for the MLA split attention path (merge kernel supports <=32).
pub const MLA_ATTN_SPLITS_MAX: u32 = 16;

/// Seq-split count for the MLA split attention kernel. Defaults to the shared
/// attention_splits() policy; FIREWEB_MLA_SPLITS overrides (1..=16).
pub fn mla_attn_splits(max_seq: u32) -> u32 {
    if let Ok(v) = std::env::var("FIREWEB_MLA_SPLITS") {
        if let Ok(n) = v.parse::<u32>() {
            return n.clamp(1, MLA_ATTN_SPLITS_MAX);
        }
    }
    attention_splits(max_seq).min(MLA_ATTN_SPLITS_MAX)
}

/// Whether the grouped attention kernel supports this config:
/// nq % nkv == 0, 1 <= nq/nkv <= 4, head_dim in {64, 128}.
pub fn attn_group_eligible(cfg: &TransformerConfig) -> bool {
    if std::env::var("FIREWEB_NO_GROUP_ATTN").is_ok() {
        return false;
    }
    cfg.n_q_heads % cfg.n_kv_heads.max(1) == 0
        && cfg.n_kv_heads > 0
        && {
            let ng = cfg.n_q_heads / cfg.n_kv_heads;
            (1..=4).contains(&ng)
        }
        && cfg.head_dim % 64 == 0
        && (64..=128).contains(&cfg.head_dim)
}

/// Element count of the attention partials scratch buffer (plus trailing
/// per-kv-head atomic completion counters for `gqa_attn_gqa_merged_f16`).
pub fn attn_part_elems(cfg: &TransformerConfig) -> usize {
    let ng = if attn_group_eligible(cfg) {
        (cfg.n_q_heads / cfg.n_kv_heads) as usize
    } else {
        1
    };
    ATTENTION_SPLITS_MAX as usize
        * cfg.n_kv_heads as usize
        * ng
        * (cfg.head_dim as usize + 2)
        + cfg.n_kv_heads.max(1) as usize
}

/// Byte offset from `attn_part.ptr` to the `n_kv_heads` atomic arrival counters.
pub fn attn_cnt_offset_bytes(cfg: &TransformerConfig) -> u64 {
    let ng = if attn_group_eligible(cfg) {
        (cfg.n_q_heads / cfg.n_kv_heads) as usize
    } else {
        1
    };
    (ATTENTION_SPLITS_MAX as usize
        * cfg.n_kv_heads as usize
        * ng
        * (cfg.head_dim as usize + 2)
        * 4) as u64
}

impl<'a> TransformerEngine<'a> {
    pub fn allocate_synthetic(ctx: &'a CudaContext, cfg: TransformerConfig) -> Result<Self, String> {
        let h = cfg.hidden_dim;
        let inter = cfg.intermediate_dim;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let n_ffn = if cfg.n_experts > 0 {
            cfg.n_experts as usize
        } else {
            1
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let attn_norm_w = ctx.upload_f32(&vec![1.0f32; h as usize])?;
            let ffn_norm_w = ctx.upload_f32(&vec![1.0f32; h as usize])?;

            let wq = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(q_dim, h))?;
            let wk = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(kv_dim, h))?;
            let wv = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(kv_dim, h))?;
            let wo = ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(h, q_dim))?;

            let kv_elems = (cfg.n_kv_heads * cfg.max_seq * cfg.head_dim) as usize;
            // fp16 KV cache: 2 bytes per element
            let k_cache = ctx.alloc_bytes(kv_elems * 2)?;
            let v_cache = ctx.alloc_bytes(kv_elems * 2)?;
            k_cache.zero()?;
            v_cache.zero()?;

            let mut w_gate = Vec::with_capacity(n_ffn);
            let mut w_up = Vec::with_capacity(n_ffn);
            let mut w_down = Vec::with_capacity(n_ffn);
            for _ in 0..n_ffn {
                w_gate.push(ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(inter, h))?);
                w_up.push(ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(inter, h))?);
                w_down.push(ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(h, inter))?);
            }

            let w_router = if cfg.n_experts > 0 {
                Some(ctx.alloc_bytes(TransformerConfig::q4_matrix_bytes(cfg.n_experts, h))?)
            } else {
                None
            };

            layers.push(TransformerLayerGpu {
                attn_norm_w,
                ffn_norm_w,
                wq,
                wk,
                wv,
                wo,
                k_cache,
                v_cache,
                w_gate,
                w_up,
                w_down,
                w_router,
                q_norm_w: None,
                k_norm_w: None,
                wqkv: None,
                wgu: None,
                kda: None,
                mla: None,
                moe: None,
            });
        }

        let x = ctx.upload_f32(&vec![0.1f32; h as usize])?;
        let xb = ctx.alloc_f32(h as usize)?;
        let q = ctx.alloc_f32(q_dim as usize)?;
        let k = ctx.alloc_f32(kv_dim as usize)?;
        let v = ctx.alloc_f32(kv_dim as usize)?;
        let attn_out = ctx.alloc_f32(q_dim as usize)?;
        let m_inter_cfg = if cfg.moe_inter > 0 { cfg.moe_inter } else { inter };
        let max_slots = (cfg.top_k.max(1) as usize) + 1;
        let gate_elems = (inter as usize).max(max_slots * 2 * (m_inter_cfg as usize));
        let gate = ctx.alloc_f32(gate_elems)?;
        let up = ctx.alloc_f32(inter as usize)?;
        let ffn_out = ctx.alloc_f32(h as usize)?;
        let expert_tmp = ctx.alloc_f32(max_slots * (h as usize))?;
        let router_logits = ctx.alloc_f32(cfg.n_experts.max(1) as usize)?;
        let expert_indices = ctx.alloc_f32(cfg.top_k.max(1) as usize)?;
        let expert_weights = ctx.alloc_f32(cfg.top_k.max(1) as usize)?;
        let attn_part = ctx.alloc_f32(attn_part_elems(&cfg))?;
        attn_part.zero()?;
        let iop = ctx.alloc_bytes(8)?;
        let iop_pinned = ctx.alloc_pinned(8)?;
        let max_cols = h
            .max(inter)
            .max(q_dim)
            .max(cfg.moe_inter)
            .max(cfg.mla_q_lora)
            .max(cfg.n_q_heads * cfg.mla_v_dim)
            .max(256);
        let qx_xb = ctx.alloc_bytes(((max_cols / 256).max(1) as usize) * 512)?;
        let qx_moe = ctx.alloc_bytes(
            ((cfg.top_k.max(1) as usize) + 1) * ((m_inter_cfg / 256).max(1) as usize) * 512,
        )?;
        let use_dp4a = std::env::var("FIREWEB_DP4A").is_ok() && h % 256 == 0;

        Ok(Self {
            cfg,
            layers,
            x,
            xb,
            q,
            k,
            v,
            attn_out,
            gate,
            up,
            ffn_out,
            expert_tmp,
            router_logits,
            expert_indices,
            expert_weights,
            attn_part,
            iop,
            iop_pinned,
            qkv_buf: None,
            gu_buf: None,
            gemv_packed: false,
            hybrid: None,
            qx_xb,
            qx_moe,
            use_dp4a,
            kv_is_q8: false,
        })
    }

    /// Write pos/seq_len into the pinned iop staging (host-side, no GPU call).
    /// Graph replays pick this up via the captured memcpy node.
    pub fn write_iop_pinned(&self, pos: u32, seq_len: u32) {
        self.iop_pinned
            .store_u64(pos as u64 | ((seq_len as u64) << 32));
    }

    /// Enqueue the pinned -> device iop copy on `stream`.
    pub fn flush_iop(&self, stream: &CudaStream<'_>) -> Result<(), String> {
        self.iop.upload_async(&self.iop_pinned, 8, stream)
    }

    /// Host write + async device copy (used outside graph capture).
    pub fn set_iop(&self, stream: &CudaStream<'_>, pos: u32, seq_len: u32) -> Result<(), String> {
        self.write_iop_pinned(pos, seq_len);
        self.flush_iop(stream)
    }

    pub fn forward_token(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        pos: u32,
        seq_len: u32,
    ) -> Result<(), String> {
        if pos >= self.cfg.max_seq || seq_len > self.cfg.max_seq {
            return Err(format!(
                "KV position {pos} / seq_len {seq_len} exceeds max_seq {}",
                self.cfg.max_seq
            ));
        }
        self.set_iop(stream, pos, seq_len)?;
        self.forward_token_impl(kernels, stream, seq_len)
    }

    /// `seq_len_hint`: approximate sequence length at replay time, used only
    /// for launch-time policy decisions (attention splits). Inside CUDA
    /// graphs the true seq_len arrives via the iop buffer per step; the hint
    /// just picks a good splits bucket at capture time.
    pub fn forward_token_no_iop(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        seq_len_hint: u32,
    ) -> Result<(), String> {
        self.forward_token_impl(kernels, stream, seq_len_hint)
    }

    fn forward_token_impl(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        seq_len: u32,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_dim;
        let inter = self.cfg.intermediate_dim;
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let inv_sqrt_d = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let packed = self.gemv_packed;
        let dp4a = packed && self.use_dp4a && (h % 256 == 0);
        let splitk = packed && std::env::var("FIREWEB_SPLITK").is_ok();
        let gemv = |y: u64, w: u64, x: u64, rows: u32, cols: u32| -> Result<(), String> {
            if packed {
                kernels.gemv_q4_fwb_mrp(stream, y, w, x, rows, cols, 0)
            } else {
                kernels.gemv_q4_fwb_mr(stream, y, w, x, rows, cols)
            }
        };
        // Residual-fused GEMV: y already holds the residual, so the split-K
        // kernel's atomic `y += dot` reproduces `p_res` semantics.
        let gemv_res = |w: u64, x: u64, rows: u32, cols: u32| -> Result<(), String> {
            if splitk {
                kernels.gemv_q4_fwb_mrp_splitk_add(stream, self.x.ptr, w, x, rows, cols, 2)
            } else {
                kernels.gemv_q4_fwb_mrp(stream, self.x.ptr, w, x, rows, cols, self.x.ptr)
            }
        };

        // Per-token-invariant flags/env lookups, hoisted out of the layer loop.
        // In the non-graph fallback path these ran ~36x per token and each
        // env::var call scans the process environment.
        let group_attn = attn_group_eligible(&self.cfg);
        // Splits follow the live sequence length, not the allocated max_seq:
        // a chat at pos ~200 inside a 8192-slot KV shouldn't pay 16-way split
        // overhead. seq_len is exact for direct launches; inside graph replay
        // it is the capture-time hint (buckets are coarse, drift is harmless).
        let attn_splits = attention_splits(seq_len);
        let mla_nosplit = std::env::var("FIREWEB_MLA_NOSPLIT").is_ok();
        let mla_splits = mla_attn_splits(seq_len);
        let mla_warp_env = std::env::var("FIREWEB_MLA_WARP")
            .map(|v| v != "0")
            .unwrap_or(true);
        let moe_split_env = std::env::var_os("FIREWEB_MOE_SPLIT").is_some();

        // Fused rmsnorm->GEMV is opt-in (FIREWEB_FUSE_RMS): on RTX 3050
        // (sm_86) standalone rmsnorm + mrp GEMV measures faster because
        // rmsnorm_gemv_q4_fwb_mrp repeats RMSNorm in every block (16KB smem).
        // SwiGLU->wdown fusion (fuse_wd) is default-on with FIREWEB_FUSE_SWIGLU=0
        // opt-out; mrp_swiglu adds exp2/rcp ALU pressure inside the GEMV loop.
        let persist_rms = packed
            && !dp4a
            && !splitk
            && h <= 2560
            && h % 256 == 0;
        let fuse_rms = packed
            && !dp4a
            && h <= 4096
            && h % 256 == 0
            && std::env::var_os("FIREWEB_FUSE_RMS").is_some();
        // FIREWEB_FUSE_SWIGLU=0 opts out of the fused SwiGLU->wdown GEMV
        // (default on; requires packed non-DP4A non-splitk weights).
        let fuse_wd = packed
            && !dp4a
            && !splitk
            && inter % 256 == 0
            && std::env::var("FIREWEB_FUSE_SWIGLU").map(|v| v != "0").unwrap_or(true);
        for layer in &self.layers {
            // 1. Attention RMSNorm (fused into the wqkv GEMV when eligible)
            let fuse_an = (fuse_rms || persist_rms)
                && layer.kda.is_none()
                && layer.mla.is_none()
                && layer.wqkv.is_some();
            // KDA with fused beta: xb has no other consumer in this layer, so
            // the RMSNorm can live inside the w_qkvfg GEMV (persist variant).
            let fuse_kda_rms = persist_rms
                && layer
                    .kda
                    .as_ref()
                    .map(|k| k.beta_fused)
                    .unwrap_or(false);
            if !fuse_an && !fuse_kda_rms {
                kernels.rmsnorm(stream, self.xb.ptr, self.x.ptr, layer.attn_norm_w.ptr, h, self.cfg.rms_eps)?;
            }

            // 2-6. KDA / MLA / Standard GQA Attention + output projection + residual add
            if let Some(ref kda) = layer.kda {
                let hs = self.hybrid.as_ref().ok_or("missing hybrid scratch")?;
                let qd_bytes = (q_dim as u64) * 4;
                let kq = hs.kda_qkvfg.ptr;
                let kk = kq + qd_bytes;
                let kv = kq + 2 * qd_bytes;
                let kf = kq + 3 * qd_bytes;
                let kg = kq + 4 * qd_bytes;
                if dp4a {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.xb.ptr, h, 1, 0, 0)?;
                }
                let beta_ptr = if kda.beta_fused {
                    let rows_qkvfg = 5 * q_dim + self.cfg.n_q_heads;
                    if fuse_kda_rms {
                        // RMSNorm folded into the GEMV (bit-identical to
                        // rmsnorm + mrp_d1): xb is never materialized.
                        kernels.gemv_q4_fwb_mrp_d1_persist(
                            stream,
                            kq,
                            kda.w_qkvfg.ptr,
                            self.x.ptr,
                            layer.attn_norm_w.ptr,
                            rows_qkvfg,
                            h,
                            0,
                            self.cfg.rms_eps,
                        )?;
                    } else if dp4a {
                        kernels.gemv_q4_fwb_mrp_dp4a(
                            stream,
                            kq,
                            kda.w_qkvfg.ptr,
                            self.qx_xb.ptr,
                            rows_qkvfg,
                            h,
                            0,
                        )?;
                    } else {
                        gemv(kq, kda.w_qkvfg.ptr, self.xb.ptr, rows_qkvfg, h)?;
                    }
                    kq + (5 * q_dim as u64) * 4
                } else {
                    if dp4a {
                        kernels.gemv_q4_fwb_mrp_dp4a(
                            stream,
                            kq,
                            kda.w_qkvfg.ptr,
                            self.qx_xb.ptr,
                            5 * q_dim,
                            h,
                            0,
                        )?;
                        kernels.gemv_q4_fwb_mrp_dp4a(
                            stream,
                            hs.kda_beta.ptr,
                            kda.w_beta.ptr,
                            self.qx_xb.ptr,
                            self.cfg.n_q_heads,
                            h,
                            0,
                        )?;
                    } else {
                        gemv(kq, kda.w_qkvfg.ptr, self.xb.ptr, 5 * q_dim, h)?;
                        gemv(hs.kda_beta.ptr, kda.w_beta.ptr, self.xb.ptr, self.cfg.n_q_heads, h)?;
                    }
                    hs.kda_beta.ptr
                };
                kernels.conv1d_silu_qkv(
                    stream,
                    hs.kda_cq.ptr,
                    hs.kda_ck.ptr,
                    hs.kda_cv.ptr,
                    kq,
                    kk,
                    kv,
                    kda.conv_st_q.ptr,
                    kda.conv_st_k.ptr,
                    kda.conv_st_v.ptr,
                    kda.conv_w_q.ptr,
                    kda.conv_w_k.ptr,
                    kda.conv_w_v.ptr,
                    q_dim,
                )?;
                if self.cfg.head_dim == 128 {
                    kernels.kda_step_sharded(
                        stream,
                        self.q.ptr,
                        kda.ssm_state.ptr,
                        hs.kda_cq.ptr,
                        hs.kda_ck.ptr,
                        hs.kda_cv.ptr,
                        kf,
                        beta_ptr,
                        kda.ssm_a.ptr,
                        kda.ssm_dt_bias.ptr,
                        self.cfg.n_q_heads,
                        self.cfg.head_dim,
                        self.cfg.kda_lower_bound,
                    )?;
                } else {
                    kernels.kda_step(
                        stream,
                        self.q.ptr,
                        hs.kda_cq.ptr,
                        hs.kda_ck.ptr,
                        hs.kda_cv.ptr,
                        kf,
                        beta_ptr,
                        kda.ssm_a.ptr,
                        kda.ssm_dt_bias.ptr,
                        kda.ssm_state.ptr,
                        self.cfg.n_q_heads,
                        inv_sqrt_d,
                        self.cfg.kda_lower_bound,
                    )?;
                }
                kernels.rmsnorm_gated(
                    stream,
                    self.attn_out.ptr,
                    self.q.ptr,
                    kg,
                    kda.ssm_norm.ptr,
                    self.cfg.n_q_heads,
                    self.cfg.head_dim,
                    self.cfg.rms_eps,
                )?;
                if dp4a && q_dim % 256 == 0 {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.attn_out.ptr, q_dim, 1, 0, 0)?;
                    kernels.gemv_q4_fwb_mrp_dp4a(
                        stream,
                        self.x.ptr,
                        layer.wo.ptr,
                        self.qx_xb.ptr,
                        h,
                        q_dim,
                        self.x.ptr,
                    )?;
                } else if packed {
                    gemv_res(layer.wo.ptr, self.attn_out.ptr, h, q_dim)?;
                } else {
                    gemv(self.xb.ptr, layer.wo.ptr, self.attn_out.ptr, h, q_dim)?;
                    kernels.vec_add(stream, self.x.ptr, self.x.ptr, self.xb.ptr, h)?;
                }
            } else if let Some(ref mla) = layer.mla {
                let hs = self.hybrid.as_ref().ok_or("missing hybrid scratch")?;
                let nqh = self.cfg.n_q_heads;
                let q_lora = self.cfg.mla_q_lora;
                let kv_lora = self.cfg.mla_kv_lora;
                let qk_nope = self.cfg.mla_qk_nope;
                let rope_d = self.cfg.mla_rope_dim;
                let v_d = self.cfg.mla_v_dim;
                let q_head_tot = qk_nope + rope_d;
                let kc_dim = kv_lora + rope_d;
                // mla_attn_f16 / mla_attn_f16_sp smem limits: s_q[576] -> kc_dim <= 576,
                // s_acc[512] -> kv_lora <= 512. Larger dims would silently corrupt.
                if kc_dim > 576 || kv_lora > 512 {
                    return Err(format!(
                        "MLA dims exceed attention kernel smem limits (kc_dim={kc_dim} > 576 or kv_lora={kv_lora} > 512)"
                    ));
                }
                // w_qa|w_kv_a|w_gate share cols=h and (when qka_packed) one
                // contiguous weight blob + one contiguous output buffer, so
                // the three GEMVs fuse into a single launch. Rows are
                // independent -> bit-identical.
                let qka_rows = q_lora as usize + kc_dim as usize + if mla.w_gate.is_some() { nqh as usize } else { 0 };
                if dp4a {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.xb.ptr, h, 1, 0, 0)?;
                    if mla.qka_packed {
                        kernels.gemv_q4_fwb_mrp_dp4a(stream, hs.mla_qa.ptr, mla.w_qa.ptr, self.qx_xb.ptr, qka_rows as u32, h, 0)?;
                    } else {
                        kernels.gemv_q4_fwb_mrp_dp4a(stream, hs.mla_qa.ptr, mla.w_qa.ptr, self.qx_xb.ptr, q_lora, h, 0)?;
                        kernels.gemv_q4_fwb_mrp_dp4a(stream, hs.mla_kva.ptr, mla.w_kv_a.ptr, self.qx_xb.ptr, kc_dim, h, 0)?;
                        if let Some(ref wg) = mla.w_gate {
                            kernels.gemv_q4_fwb_mrp_dp4a(stream, hs.mla_gate.ptr, wg.ptr, self.qx_xb.ptr, nqh, h, 0)?;
                        }
                    }
                } else if mla.qka_packed {
                    gemv(hs.mla_qa.ptr, mla.w_qa.ptr, self.xb.ptr, qka_rows as u32, h)?;
                } else {
                    gemv(hs.mla_qa.ptr, mla.w_qa.ptr, self.xb.ptr, q_lora, h)?;
                    gemv(hs.mla_kva.ptr, mla.w_kv_a.ptr, self.xb.ptr, kc_dim, h)?;
                    if let Some(ref wg) = mla.w_gate {
                        gemv(hs.mla_gate.ptr, wg.ptr, self.xb.ptr, nqh, h)?;
                    }
                }
                kernels.rmsnorm(stream, hs.mla_qa.ptr, hs.mla_qa.ptr, mla.q_a_norm.ptr, q_lora, self.cfg.rms_eps)?;
                if dp4a && q_lora % 256 == 0 {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, hs.mla_qa.ptr, q_lora, 1, 0, 0)?;
                    kernels.gemv_q4_fwb_mrp_dp4a(
                        stream,
                        hs.mla_qb.ptr,
                        mla.w_qb.ptr,
                        self.qx_xb.ptr,
                        nqh * q_head_tot,
                        q_lora,
                        0,
                    )?;
                } else {
                    gemv(hs.mla_qb.ptr, mla.w_qb.ptr, hs.mla_qa.ptr, nqh * q_head_tot, q_lora)?;
                }
                kernels.rmsnorm(stream, hs.mla_kva.ptr, hs.mla_kva.ptr, mla.kv_a_norm.ptr, kv_lora, self.cfg.rms_eps)?;
                // Fused RoPE: q rope dims -> q_abs rope slots, kv rope dims in-place.
                // Falls back to rope_interleave x2 + copy_heads_slice for huge configs.
                let mla_rope_fused = rope_d % 2 == 0
                    && kc_dim <= 1024
                    && nqh as usize * (rope_d as usize / 2) + (rope_d as usize / 2) <= 1024;
                if mla_rope_fused {
                    kernels.mla_rope(
                        stream,
                        hs.mla_qb.ptr,
                        hs.mla_q_abs.ptr,
                        hs.mla_kva.ptr,
                        layer.k_cache.ptr,
                        self.iop.ptr,
                        self.cfg.rope_theta,
                        nqh,
                        rope_d,
                        q_head_tot,
                        qk_nope,
                        kc_dim,
                        kv_lora,
                        kc_dim,
                        kv_lora,
                        kc_dim,
                        self.cfg.max_seq,
                    )?;
                } else {
                    kernels.rope_interleave(stream, hs.mla_qb.ptr, nqh, q_head_tot, qk_nope, rope_d, self.iop.ptr, self.cfg.rope_theta)?;
                    kernels.rope_interleave(stream, hs.mla_kva.ptr, 1, kc_dim, kv_lora, rope_d, self.iop.ptr, self.cfg.rope_theta)?;
                    kernels.mla_kv_write(stream, layer.k_cache.ptr, hs.mla_kva.ptr, kc_dim, self.iop.ptr, self.cfg.max_seq)?;
                }
                if mla.kb_is_f16 {
                    kernels.batched_gemv_f16(
                        stream,
                        hs.mla_q_abs.ptr,
                        mla.w_kb.ptr,
                        hs.mla_qb.ptr,
                        0,
                        kv_lora,
                        qk_nope,
                        nqh,
                        kc_dim,
                        q_head_tot,
                        0,
                    )?;
                } else {
                    kernels.batched_gemv_f32(
                        stream,
                        hs.mla_q_abs.ptr,
                        mla.w_kb.ptr,
                        hs.mla_qb.ptr,
                        nqh,
                        kv_lora,
                        qk_nope,
                        kc_dim,
                        q_head_tot,
                        0,
                    )?;
                }
                if !mla_rope_fused {
                    kernels.copy_heads_slice(
                        stream,
                        hs.mla_q_abs.ptr,
                        hs.mla_qb.ptr,
                        nqh,
                        kc_dim,
                        kv_lora,
                        q_head_tot,
                        qk_nope,
                        rope_d,
                    )?;
                }
                let mla_inv_sd = 1.0f32 / (q_head_tot as f32).sqrt();
                if mla_nosplit {
                    kernels.mla_attn(
                        stream,
                        hs.mla_c.ptr,
                        hs.mla_q_abs.ptr,
                        layer.k_cache.ptr,
                        nqh,
                        kc_dim,
                        kv_lora,
                        self.iop.ptr,
                        mla_inv_sd,
                        self.cfg.max_seq,
                    )?;
                } else {
                // Warp-private attention fast path: 32<=kc_dim<=640, kv_lora<=512,
                // kv_lora<=kc_dim. FIREWEB_MLA_WARP=0 forces the block-cooperative kernel.
                let mla_warp_ok = mla_warp_env
                    && kc_dim >= 32
                    && kc_dim <= 640
                    && kv_lora <= 512
                    && kv_lora <= kc_dim;
                if mla_warp_ok {
                    kernels.mla_attn_split_warp(
                        stream,
                        hs.mla_q_abs.ptr,
                        layer.k_cache.ptr,
                        hs.mla_attn_part.ptr,
                        nqh,
                        kc_dim,
                        kv_lora,
                        self.iop.ptr,
                        mla_inv_sd,
                        mla_splits,
                        self.cfg.max_seq,
                    )?;
                } else {
                kernels.mla_attn_split(
                    stream,
                    hs.mla_q_abs.ptr,
                    layer.k_cache.ptr,
                    hs.mla_attn_part.ptr,
                    nqh,
                    kc_dim,
                    kv_lora,
                    self.iop.ptr,
                    mla_inv_sd,
                    mla_splits,
                    self.cfg.max_seq,
                )?;
                }
                kernels.mla_attn_merge(
                    stream,
                    hs.mla_c.ptr,
                    hs.mla_attn_part.ptr,
                    nqh,
                    kv_lora,
                    mla_splits,
                )?;
                }
                if mla.vb_is_f16 {
                    let gate_opt = if mla.w_gate.is_some() { hs.mla_gate.ptr } else { 0 };
                    kernels.batched_gemv_f16(
                        stream,
                        self.attn_out.ptr,
                        mla.w_vb.ptr,
                        hs.mla_c.ptr,
                        gate_opt,
                        v_d,
                        kv_lora,
                        nqh,
                        v_d,
                        kv_lora,
                        0,
                    )?;
                } else {
                    kernels.batched_gemv_f32(
                        stream,
                        self.attn_out.ptr,
                        mla.w_vb.ptr,
                        hs.mla_c.ptr,
                        nqh,
                        v_d,
                        kv_lora,
                        v_d,
                        kv_lora,
                        0,
                    )?;
                    if mla.w_gate.is_some() {
                        kernels.scale_heads_sigmoid(stream, self.attn_out.ptr, hs.mla_gate.ptr, nqh, v_d)?;
                    }
                }
                let mla_out_dim = nqh * v_d;
                if dp4a && mla_out_dim % 256 == 0 {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.attn_out.ptr, mla_out_dim, 1, 0, 0)?;
                    kernels.gemv_q4_fwb_mrp_dp4a(
                        stream,
                        self.x.ptr,
                        layer.wo.ptr,
                        self.qx_xb.ptr,
                        h,
                        mla_out_dim,
                        self.x.ptr,
                    )?;
                } else if packed {
                    gemv_res(layer.wo.ptr, self.attn_out.ptr, h, mla_out_dim)?;
                } else {
                    gemv(self.xb.ptr, layer.wo.ptr, self.attn_out.ptr, h, mla_out_dim)?;
                    kernels.vec_add(stream, self.x.ptr, self.x.ptr, self.xb.ptr, h)?;
                }
            } else {
                // Standard GQA QKV + QK-norm/RoPE/KV-write + Attention + Output
                if dp4a {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.xb.ptr, h, 1, 0, 0)?;
                    if let Some(ref w) = layer.wqkv {
                        kernels.gemv_q4_fwb_mrp_dp4a(
                            stream,
                            self.q.ptr,
                            w.ptr,
                            self.qx_xb.ptr,
                            q_dim + 2 * kv_dim,
                            h,
                            0,
                        )?;
                    } else {
                        kernels.gemv_q4_fwb_mrp_dp4a(stream, self.q.ptr, layer.wq.ptr, self.qx_xb.ptr, q_dim, h, 0)?;
                        kernels.gemv_q4_fwb_mrp_dp4a(stream, self.k.ptr, layer.wk.ptr, self.qx_xb.ptr, kv_dim, h, 0)?;
                        kernels.gemv_q4_fwb_mrp_dp4a(stream, self.v.ptr, layer.wv.ptr, self.qx_xb.ptr, kv_dim, h, 0)?;
                    }
                } else if let Some(ref w) = layer.wqkv {
                    if fuse_an {
                        if persist_rms {
                            kernels.gemv_q4_fwb_mrp_d1_persist(
                                stream,
                                self.q.ptr,
                                w.ptr,
                                self.x.ptr,
                                layer.attn_norm_w.ptr,
                                q_dim + 2 * kv_dim,
                                h,
                                0,
                                self.cfg.rms_eps,
                            )?;
                        } else {
                            kernels.gemv_q4_fwb_mrp_rmsnorm(
                                stream,
                                self.q.ptr,
                                w.ptr,
                                self.x.ptr,
                                layer.attn_norm_w.ptr,
                                q_dim + 2 * kv_dim,
                                h,
                                0,
                                self.cfg.rms_eps,
                            )?;
                        }
                    } else {
                        gemv(
                            self.q.ptr,
                            w.ptr,
                            self.xb.ptr,
                            q_dim + 2 * kv_dim,
                            h,
                        )?;
                    }
                } else {
                    gemv(self.q.ptr, layer.wq.ptr, self.xb.ptr, q_dim, h)?;
                    gemv(self.k.ptr, layer.wk.ptr, self.xb.ptr, kv_dim, h)?;
                    gemv(self.v.ptr, layer.wv.ptr, self.xb.ptr, kv_dim, h)?;
                }

                if (64..=512).contains(&self.cfg.head_dim)
                    && self.cfg.head_dim % 64 == 0
                    && layer.q_norm_w.is_some()
                    && layer.k_norm_w.is_some()
                {
                    let qw = layer.q_norm_w.as_ref().unwrap();
                    let kw = layer.k_norm_w.as_ref().unwrap();
                    if self.kv_is_q8 {
                        kernels.qk_rope_kv_q8(
                            stream,
                            self.q.ptr,
                            self.k.ptr,
                            self.v.ptr,
                            qw.ptr,
                            kw.ptr,
                            layer.k_cache.ptr,
                            layer.v_cache.ptr,
                            self.iop.ptr,
                            self.cfg.n_q_heads,
                            self.cfg.n_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.max_seq,
                            self.cfg.rope_theta,
                            self.cfg.rms_eps,
                        )?;
                    } else {
                        kernels.qk_rope_kv(
                            stream,
                            self.q.ptr,
                            self.k.ptr,
                            self.v.ptr,
                            qw.ptr,
                            kw.ptr,
                            layer.k_cache.ptr,
                            layer.v_cache.ptr,
                            self.iop.ptr,
                            self.cfg.n_q_heads,
                            self.cfg.n_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.max_seq,
                            self.cfg.rope_theta,
                            self.cfg.rms_eps,
                        )?;
                    }
                } else {
                    if let Some(ref w) = layer.q_norm_w {
                        kernels.qk_rmsnorm(stream, self.q.ptr, w.ptr, self.cfg.n_q_heads, self.cfg.head_dim, self.cfg.rms_eps)?;
                    }
                    if let Some(ref w) = layer.k_norm_w {
                        kernels.qk_rmsnorm(stream, self.k.ptr, w.ptr, self.cfg.n_kv_heads, self.cfg.head_dim, self.cfg.rms_eps)?;
                    }

                    kernels.rope(
                        stream,
                        self.q.ptr,
                        self.k.ptr,
                        self.cfg.n_q_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        self.iop.ptr,
                        self.cfg.rope_theta,
                    )?;

                    kernels.kv_cache_write(
                        stream,
                        layer.k_cache.ptr,
                        layer.v_cache.ptr,
                        self.k.ptr,
                        self.v.ptr,
                        self.cfg.n_kv_heads,
                        self.cfg.max_seq,
                        self.cfg.head_dim,
                        self.iop.ptr,
                    )?;
                }

                if group_attn {
                    let splits = attn_splits;
                    if self.kv_is_q8 {
                        kernels.gqa_attn_gqa_q8(
                            stream,
                            self.q.ptr,
                            layer.k_cache.ptr,
                            layer.v_cache.ptr,
                            self.attn_part.ptr,
                            self.cfg.n_q_heads,
                            self.cfg.n_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.max_seq,
                            self.iop.ptr,
                            splits,
                            inv_sqrt_d,
                        )?;
                        kernels.gqa_merge(
                            stream,
                            self.attn_out.ptr,
                            self.attn_part.ptr,
                            self.cfg.n_q_heads,
                            self.cfg.n_kv_heads,
                            self.cfg.head_dim,
                            splits,
                        )?;
                    } else {
                        let cnt_ptr = self.attn_part.ptr + attn_cnt_offset_bytes(&self.cfg);
                        kernels.gqa_attn_merged(
                            stream,
                            self.attn_out.ptr,
                            self.q.ptr,
                            layer.k_cache.ptr,
                            layer.v_cache.ptr,
                            self.attn_part.ptr,
                            cnt_ptr,
                            self.cfg.n_q_heads,
                            self.cfg.n_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.max_seq,
                            self.iop.ptr,
                            splits,
                            inv_sqrt_d,
                        )?;
                    }
                } else {
                    // gqa_attention_f16 smem is sized for head_dim <= 256; larger
                    // head_dim would silently corrupt shared-memory accumulators.
                    if self.cfg.head_dim > 256 {
                        return Err(format!(
                            "head_dim {} exceeds gqa_attention_f16 limit (256) and group-attn is ineligible",
                            self.cfg.head_dim
                        ));
                    }
                    kernels.gqa_attention(
                        stream,
                        self.attn_out.ptr,
                        self.q.ptr,
                        layer.k_cache.ptr,
                        layer.v_cache.ptr,
                        self.cfg.n_q_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        self.cfg.max_seq,
                        self.iop.ptr,
                        inv_sqrt_d,
                    )?;
                }

                if dp4a && q_dim % 256 == 0 {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.attn_out.ptr, q_dim, 1, 0, 0)?;
                    kernels.gemv_q4_fwb_mrp_dp4a(
                        stream,
                        self.x.ptr,
                        layer.wo.ptr,
                        self.qx_xb.ptr,
                        h,
                        q_dim,
                        self.x.ptr,
                    )?;
                } else if packed {
                    gemv_res(layer.wo.ptr, self.attn_out.ptr, h, q_dim)?;
                } else {
                    gemv(self.xb.ptr, layer.wo.ptr, self.attn_out.ptr, h, q_dim)?;
                    kernels.vec_add(stream, self.x.ptr, self.x.ptr, self.xb.ptr, h)?;
                }
            }

            // 7. FFN RMSNorm (fused into the wgu GEMV when eligible). For MoE
            // layers with an f16 router the norm is fused into the router
            // GEMV instead (rmsnorm_gemv_f16_f32 reproduces rmsnorm_f32
            // bit-exactly and still writes the normed xb for the top-k
            // consumers: shared-expert GEMV, indexed w_gu_exps, DP4A q8).
            let fuse_fn = (fuse_rms || persist_rms)
                && layer.moe.is_none()
                && layer.w_router.is_none()
                && layer.wgu.is_some();
            let fuse_moe_rms = layer
                .moe
                .as_ref()
                .map(|m| m.router_is_f16)
                .unwrap_or(false)
                && h % 256 == 0
                && h <= 4096;
            if !fuse_fn && !fuse_moe_rms {
                kernels.rmsnorm(stream, self.xb.ptr, self.x.ptr, layer.ffn_norm_w.ptr, h, self.cfg.rms_eps)?;
            }

            // 8. Dense SwiGLU or Sparse MoE Top-K SwiGLU
            if let Some(ref moe) = layer.moe {
                let m_inter = if self.cfg.moe_inter > 0 { self.cfg.moe_inter } else { inter };
                if moe.router_is_f16 {
                    if fuse_moe_rms {
                        kernels.rmsnorm_gemv_f16(
                            stream,
                            self.router_logits.ptr,
                            moe.w_router.ptr,
                            self.x.ptr,
                            self.xb.ptr,
                            layer.ffn_norm_w.ptr,
                            self.cfg.n_experts,
                            h,
                            self.cfg.rms_eps,
                        )?;
                    } else {
                        kernels.gemv_f16(stream, self.router_logits.ptr, moe.w_router.ptr, self.xb.ptr, self.cfg.n_experts, h)?;
                    }
                } else {
                    kernels.gemv_f32(stream, self.router_logits.ptr, moe.w_router.ptr, self.xb.ptr, self.cfg.n_experts, h)?;
                }
                if self.cfg.bailing_gate {
                    let bias_ptr = moe.exp_bias.as_ref().map(|b| b.ptr).unwrap_or(0);
                    kernels.moe_topk_bailing(
                        stream,
                        self.expert_indices.ptr,
                        self.expert_weights.ptr,
                        self.router_logits.ptr,
                        bias_ptr,
                        self.cfg.n_experts,
                        self.cfg.top_k,
                        self.cfg.n_exp_groups.max(1),
                        self.cfg.topk_group.max(1),
                        self.cfg.routed_scale,
                    )?;
                } else {
                    kernels.moe_topk_softmax(
                        stream,
                        self.expert_indices.ptr,
                        self.expert_weights.ptr,
                        self.router_logits.ptr,
                        self.cfg.n_experts,
                        self.cfg.top_k,
                    )?;
                }
                if dp4a {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.xb.ptr, h, 1, 0, 0)?;
                }
                if !moe.shexp_batched {
                    if let (Some(sgu), Some(sdown)) = (&moe.shexp_gu, &moe.shexp_down) {
                        let si = moe.shexp_inter;
                        let sup_ptr = self.gate.ptr + (si as u64) * 4;
                        if dp4a {
                            kernels.gemv_q4_fwb_mrp_dp4a(
                                stream,
                                self.gate.ptr,
                                sgu.ptr,
                                self.qx_xb.ptr,
                                2 * si,
                                h,
                                0,
                            )?;
                        } else {
                            gemv(self.gate.ptr, sgu.ptr, self.xb.ptr, 2 * si, h)?;
                        }
                        kernels.swiglu(stream, self.gate.ptr, self.gate.ptr, sup_ptr, si)?;
                        if dp4a && si % 256 == 0 && si <= (self.cfg.top_k.max(1) + 1) * m_inter {
                            kernels.quantize_q8_1(stream, self.qx_moe.ptr, self.gate.ptr, si, 1, 0, 0)?;
                            kernels.gemv_q4_fwb_mrp_dp4a(
                                stream,
                                self.x.ptr,
                                sdown.ptr,
                                self.qx_moe.ptr,
                                h,
                                si,
                                self.x.ptr,
                            )?;
                        } else if packed {
                            kernels.gemv_q4_fwb_mrp(stream, self.x.ptr, sdown.ptr, self.gate.ptr, h, si, self.x.ptr)?;
                        } else {
                            gemv(self.ffn_out.ptr, sdown.ptr, self.gate.ptr, h, si)?;
                            kernels.vec_add(stream, self.x.ptr, self.x.ptr, self.ffn_out.ptr, h)?;
                        }
                    }
                }
                let n_slots = if moe.shexp_batched {
                    self.cfg.top_k + 1
                } else {
                    self.cfg.top_k.max(1)
                };
                let gu_stride = (2 * m_inter * 4) as u64;
                if dp4a {
                    kernels.gemv_q4_fwb_mrp_dp4a_indexed(
                        stream,
                        self.gate.ptr,
                        moe.w_gu_exps.ptr,
                        self.qx_xb.ptr,
                        2 * m_inter,
                        h,
                        self.expert_indices.ptr,
                        0,
                        moe.exp_gu_stride as u64,
                        0,
                        n_slots,
                        gu_stride,
                        0,
                    )?;
                } else {
                    kernels.gemv_q4_fwb_mrp_indexed(
                        stream,
                        self.gate.ptr,
                        moe.w_gu_exps.ptr,
                        self.xb.ptr,
                        2 * m_inter,
                        h,
                        self.expert_indices.ptr,
                        0,
                        moe.exp_gu_stride as u64,
                        0,
                        n_slots,
                        gu_stride,
                        0,
                    )?;
                }
                if dp4a && m_inter % 256 == 0 && moe_split_env {
                    let qx_stride = ((m_inter / 256) * 512) as u64;
                    // Fused SwiGLU + Q8_1 quantize (replaces swiglu_moe +
                    // quantize_q8_1 pair on this path).
                    kernels.quantize_q8_1_swiglu(
                        stream,
                        self.qx_moe.ptr,
                        self.gate.ptr,
                        m_inter,
                        n_slots,
                        qx_stride,
                        gu_stride,
                        (m_inter * 4) as u64,
                    )?;
                    kernels.moe_down_reduce_dp4a(
                        stream,
                        self.x.ptr,
                        moe.w_down_exps.ptr,
                        self.qx_moe.ptr,
                        self.expert_tmp.ptr,
                        self.expert_indices.ptr,
                        self.expert_weights.ptr,
                        h,
                        m_inter,
                        moe.exp_down_stride as u64,
                        qx_stride,
                        n_slots,
                    )?;
                } else if dp4a && m_inter % 256 == 0 {
                    // Default path: fused serial-slot down reduce (measured
                    // fastest on sm_86). swiglu+quantize run as ONE kernel —
                    // bit-identical qx output, one less launch + round-trip.
                    let qx_stride = ((m_inter / 256) * 512) as u64;
                    kernels.quantize_q8_1_swiglu(
                        stream,
                        self.qx_moe.ptr,
                        self.gate.ptr,
                        m_inter,
                        n_slots,
                        qx_stride,
                        gu_stride,
                        (m_inter * 4) as u64,
                    )?;
                    kernels.moe_down_reduce_dp4a_fused(
                        stream,
                        self.x.ptr,
                        moe.w_down_exps.ptr,
                        self.qx_moe.ptr,
                        self.expert_indices.ptr,
                        self.expert_weights.ptr,
                        h,
                        m_inter,
                        moe.exp_down_stride as u64,
                        qx_stride,
                        n_slots,
                    )?;
                } else {
                    // Fused: down-GEMV computes silu(gate)*up inline in its
                    // x-load — bit-identical to swiglu_moe + moe_down_reduce,
                    // one less launch + 2*m_inter*n_slots*4B round-trip.
                    kernels.moe_down_reduce_swiglu(
                        stream,
                        self.x.ptr,
                        moe.w_down_exps.ptr,
                        self.gate.ptr,
                        self.expert_indices.ptr,
                        self.expert_weights.ptr,
                        h,
                        m_inter,
                        moe.exp_down_stride as u64,
                        gu_stride,
                        n_slots,
                    )?;
                }
            } else if let Some(ref w_router) = layer.w_router {
                // Synthetic MoE-8x benchmark path
                gemv(
                    self.router_logits.ptr,
                    w_router.ptr,
                    self.xb.ptr,
                    self.cfg.n_experts,
                    h,
                )?;
                kernels.moe_topk_softmax(
                    stream,
                    self.expert_indices.ptr,
                    self.expert_weights.ptr,
                    self.router_logits.ptr,
                    self.cfg.n_experts,
                    self.cfg.top_k,
                )?;

                for k_idx in 0..self.cfg.top_k as usize {
                    let e = k_idx % layer.w_gate.len();
                    gemv(self.gate.ptr, layer.w_gate[e].ptr, self.xb.ptr, inter, h)?;
                    gemv(self.up.ptr, layer.w_up[e].ptr, self.xb.ptr, inter, h)?;
                    kernels.swiglu(stream, self.gate.ptr, self.gate.ptr, self.up.ptr, inter)?;
                    gemv(
                        self.expert_tmp.ptr,
                        layer.w_down[e].ptr,
                        self.gate.ptr,
                        h,
                        inter,
                    )?;
                    let w = 1.0f32 / (self.cfg.top_k as f32);
                    if k_idx == 0 {
                        kernels.vec_add(stream, self.x.ptr, self.x.ptr, self.expert_tmp.ptr, h)?;
                    } else {
                        kernels.weighted_add(stream, self.x.ptr, self.expert_tmp.ptr, w, h)?;
                    }
                }
            } else {
                if dp4a {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.xb.ptr, h, 1, 0, 0)?;
                    if let Some(ref w) = layer.wgu {
                        kernels.gemv_q4_fwb_mrp_dp4a(
                            stream,
                            self.gate.ptr,
                            w.ptr,
                            self.qx_xb.ptr,
                            2 * inter,
                            h,
                            0,
                        )?;
                    } else {
                        kernels.gemv_q4_fwb_mrp_dp4a(
                            stream,
                            self.gate.ptr,
                            layer.w_gate[0].ptr,
                            self.qx_xb.ptr,
                            inter,
                            h,
                            0,
                        )?;
                        kernels.gemv_q4_fwb_mrp_dp4a(
                            stream,
                            self.up.ptr,
                            layer.w_up[0].ptr,
                            self.qx_xb.ptr,
                            inter,
                            h,
                            0,
                        )?;
                    }
                } else if let Some(ref w) = layer.wgu {
                    if fuse_fn {
                        if persist_rms {
                            kernels.gemv_q4_fwb_mrp_d1_persist(
                                stream,
                                self.gate.ptr,
                                w.ptr,
                                self.x.ptr,
                                layer.ffn_norm_w.ptr,
                                2 * inter,
                                h,
                                0,
                                self.cfg.rms_eps,
                            )?;
                        } else {
                            kernels.gemv_q4_fwb_mrp_rmsnorm(
                                stream,
                                self.gate.ptr,
                                w.ptr,
                                self.x.ptr,
                                layer.ffn_norm_w.ptr,
                                2 * inter,
                                h,
                                0,
                                self.cfg.rms_eps,
                            )?;
                        }
                    } else {
                        gemv(self.gate.ptr, w.ptr, self.xb.ptr, 2 * inter, h)?;
                    }
                } else {
                    gemv(self.gate.ptr, layer.w_gate[0].ptr, self.xb.ptr, inter, h)?;
                    gemv(self.up.ptr, layer.w_up[0].ptr, self.xb.ptr, inter, h)?;
                }
                if !fuse_wd {
                    kernels.swiglu(stream, self.gate.ptr, self.gate.ptr, self.up.ptr, inter)?;
                }
                if dp4a && inter % 256 == 0 {
                    kernels.quantize_q8_1(stream, self.qx_xb.ptr, self.gate.ptr, inter, 1, 0, 0)?;
                    kernels.gemv_q4_fwb_mrp_dp4a(
                        stream,
                        self.x.ptr,
                        layer.w_down[0].ptr,
                        self.qx_xb.ptr,
                        h,
                        inter,
                        self.x.ptr,
                    )?;
                } else if fuse_wd {
                    // Fused: wdown GEMV computes silu(gate)*up in its x-load
                    // path — bit-identical to swiglu + gemv_res, one less
                    // kernel launch and no 2*inter*4B swiglu round-trip.
                    // With a packed wgu the up half lives at gate+inter*4
                    // (the wgu GEMV writes 2*inter contiguous rows there);
                    // with separate w_gate/w_up it is the standalone buffer.
                    let up_ptr = if layer.wgu.is_some() {
                        self.gate.ptr + (inter as u64) * 4
                    } else {
                        self.up.ptr
                    };
                    kernels.gemv_q4_fwb_mrp_swiglu(
                        stream,
                        self.x.ptr,
                        layer.w_down[0].ptr,
                        self.gate.ptr,
                        up_ptr,
                        h,
                        inter,
                        self.x.ptr,
                    )?;
                } else if packed {
                    gemv_res(layer.w_down[0].ptr, self.gate.ptr, h, inter)?;
                } else {
                    gemv(self.ffn_out.ptr, layer.w_down[0].ptr, self.gate.ptr, h, inter)?;
                    kernels.vec_add(stream, self.x.ptr, self.x.ptr, self.ffn_out.ptr, h)?;
                }
            }
        }
        Ok(())
    }

    pub fn capture_graph<'b>(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'b>,
        pos: u32,
        seq_len: u32,
    ) -> Result<CudaGraphExec<'b>, String> {
        stream.begin_capture()?;
        self.forward_token(kernels, stream, pos, seq_len)?;
        stream.end_capture()
    }
}
