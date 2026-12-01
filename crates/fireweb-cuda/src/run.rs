//! Real `.fwb` model loading and token decode on GPU.
//!
//! Pipeline: parse `.fwb` index -> dequantize GGUF blocks (Q4_K/Q6_K/Q8_0/F16/F32/BF16)
//! on CPU -> requantize to the GPU-coalesced `Q4_FWB` superblock layout -> upload to VRAM
//! -> run the dense transformer decode loop (RMSNorm / QKV GEMV / qk-norm / RoPE / GQA
//! attention / SwiGLU FFN / tied-embedding LM head) with greedy sampling.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use fireweb_master::fwb::FwbFile;
use fireweb_master::gguf::{GgmlType, GgufMetadataValue};

use crate::cuda::{
    CudaContext, CudaEvent, CudaGraphExec, CudaStream, DeviceArena, DeviceBuf, PinnedBuf,
    PinnedDevBuf,
};
use crate::dequant::{dequant_row, dequant_tensor, quant_block_bytes};
use crate::model::{
    attention_splits, attn_cnt_offset_bytes, attn_group_eligible, attn_part_elems, HybridScratch,
    KdaLayerGpu, Kernels, MlaLayerGpu, MoeLayerGpu, TransformerConfig, TransformerEngine,
    TransformerLayerGpu, MLA_ATTN_SPLITS_MAX,
};
use crate::quant::{f32_slice_to_f16_bytes, quantize_q4_fwb, Q4_FWB_BLOCK_SIZE, Q4_FWB_BYTES};

const CHUNK_ELEMS: usize = 32 * 1024; // dequant/requant chunk (multiple of 256)

#[derive(Clone, Copy, PartialEq)]
enum Target {
    Wq(usize),
    Wk(usize),
    Wv(usize),
    /// Fused QKV projection (`attn_qkv.weight`): rows are q|k|v
    /// concatenated, matching the manual concat layout used for wqkv.
    WqkvFused(usize),
    Wo(usize),
    Wgate(usize),
    Wup(usize),
    /// Fused gate|up projection (`ffn_gate_up.weight`).
    WgateUp(usize),
    Wdown(usize),
    Wrouter(usize),
    WgateExps(usize),
    WupExps(usize),
    WdownExps(usize),
    WshexpGate(usize),
    WshexpUp(usize),
    WshexpDown(usize),
    AttnNorm(usize),
    FfnNorm(usize),
    QNorm(usize),
    KNorm(usize),
    // MoE bias
    ExpBias(usize),
    // KDA targets
    SsmA(usize),
    SsmBeta(usize),
    SsmConvQ(usize),
    SsmConvK(usize),
    SsmConvV(usize),
    SsmDtBias(usize),
    SsmFa(usize),
    SsmGa(usize),
    SsmNorm(usize),
    // MLA targets
    MlaQa(usize),
    MlaQaNorm(usize),
    MlaQb(usize),
    MlaKvA(usize),
    MlaKvANorm(usize),
    MlaKb(usize),
    MlaVb(usize),
    AttnGate(usize),
    OutNorm,
    LmHead,
    Embd,
    Skip,
}

struct Job {
    name: String,
    dtype: GgmlType,
    cols: usize, // dims[0] = in_features / row length
    rows: usize, // dims[1] = out_features (1 for vectors)
    n_elems: usize,
    data_offset: u64,
    byte_size: u64,
    target: Target,
}

enum JobOut {
    Q4Fwb(Vec<u8>),
    F32(Vec<f32>),
    /// token_embd: raw payload kept for CPU row dequant + Q4_FWB copy for LM head
    Embd { raw: Vec<u8>, q4fwb: Vec<u8> },
}

fn meta_map(fwb: &FwbFile) -> HashMap<&str, &GgufMetadataValue> {
    fwb.metadata
        .iter()
        .chain(fwb.tokenizer_metadata.iter())
        .map(|(k, v)| (k.as_str(), v))
        .collect()
}

fn meta_get<'a>(
    md: &'a HashMap<&'a str, &'a GgufMetadataValue>,
    arch: &str,
    key: &str,
) -> Option<&'a GgufMetadataValue> {
    md.get(format!("{arch}.{key}").as_str())
        .or_else(|| md.get(format!("llama.{key}").as_str()))
        .copied()
}

fn meta_u64(md: &HashMap<&str, &GgufMetadataValue>, arch: &str, key: &str) -> Option<u64> {
    meta_get(md, arch, key)?.as_u64()
}

fn meta_f32(md: &HashMap<&str, &GgufMetadataValue>, arch: &str, key: &str) -> Option<f32> {
    match meta_get(md, arch, key)? {
        GgufMetadataValue::Float32(x) => Some(*x),
        GgufMetadataValue::Float64(x) => Some(*x as f32),
        GgufMetadataValue::Uint32(x) => Some(*x as f32),
        GgufMetadataValue::Int32(x) => Some(*x as f32),
        _ => None,
    }
}

fn classify(name: &str, n_layers: usize) -> Target {
    if name == "token_embd.weight" || name == "embed_tokens.weight" {
        return Target::Embd;
    }
    if name == "output.weight" || name == "lm_head.weight" {
        return Target::LmHead;
    }
    if name == "output_norm.weight" || name == "final_norm.weight" {
        return Target::OutNorm;
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((lstr, suffix)) = rest.split_once('.') {
            if let Ok(l) = lstr.parse::<usize>() {
                if l < n_layers {
                    return match suffix {
                        "attn_q.weight" => Target::Wq(l),
                        "attn_k.weight" => Target::Wk(l),
                        "attn_v.weight" => Target::Wv(l),
                        "attn_qkv.weight" | "attn_qkv" => Target::WqkvFused(l),
                        "attn_output.weight" | "attn_o.weight" | "attn_out.weight" => {
                            Target::Wo(l)
                        }
                        "ffn_gate.weight" => Target::Wgate(l),
                        "ffn_up.weight" => Target::Wup(l),
                        "ffn_gate_up.weight" | "ffn_gate_up" => Target::WgateUp(l),
                        "ffn_down.weight" => Target::Wdown(l),
                        "ffn_gate_inp.weight" => Target::Wrouter(l),
                        "ffn_gate_exps.weight" => Target::WgateExps(l),
                        "ffn_up_exps.weight" => Target::WupExps(l),
                        "ffn_down_exps.weight" => Target::WdownExps(l),
                        "ffn_gate_shexp.weight" => Target::WshexpGate(l),
                        "ffn_up_shexp.weight" => Target::WshexpUp(l),
                        "ffn_down_shexp.weight" => Target::WshexpDown(l),
                        "attn_norm.weight" | "input_layernorm.weight" => Target::AttnNorm(l),
                        "ffn_norm.weight" | "post_attention_layernorm.weight" => {
                            Target::FfnNorm(l)
                        }
                        "attn_q_norm.weight" | "q_norm.weight" => Target::QNorm(l),
                        "attn_k_norm.weight" | "k_norm.weight" => Target::KNorm(l),
                        "exp_probs_b.bias" => Target::ExpBias(l),
                        "ssm_a" => Target::SsmA(l),
                        "ssm_beta.weight" => Target::SsmBeta(l),
                        "ssm_conv1d_q.weight" => Target::SsmConvQ(l),
                        "ssm_conv1d_k.weight" => Target::SsmConvK(l),
                        "ssm_conv1d_v.weight" => Target::SsmConvV(l),
                        "ssm_dt.bias" => Target::SsmDtBias(l),
                        "ssm_f_a.weight" => Target::SsmFa(l),
                        "ssm_g_a.weight" => Target::SsmGa(l),
                        "ssm_norm.weight" => Target::SsmNorm(l),
                        "attn_q_a.weight" => Target::MlaQa(l),
                        "attn_q_a_norm.weight" => Target::MlaQaNorm(l),
                        "attn_q_b.weight" => Target::MlaQb(l),
                        "attn_kv_a_mqa.weight" => Target::MlaKvA(l),
                        "attn_kv_a_norm.weight" => Target::MlaKvANorm(l),
                        "attn_k_b.weight" => Target::MlaKb(l),
                        "attn_v_b.weight" => Target::MlaVb(l),
                        "attn_gate.weight" => Target::AttnGate(l),
                        _ => Target::Skip,
                    };
                }
            }
        }
    }
    Target::Skip
}

fn read_payload(path: &Path, offset: u64, size: u64) -> Result<Vec<u8>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {path:?}: {e}"))?;
    f.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; size as usize];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

/// Dequantize `n` elements of `dtype` starting at block-aligned element offset.
fn dequant_range(src: &[u8], dtype: &GgmlType, elem_off: usize, n: usize) -> Result<Vec<f32>, String> {
    let be = quant_block_bytes(dtype);
    if be == 0 {
        // Element-wise dtype (F32/F16/BF16): no block structure.
        let esize = match dtype {
            GgmlType::F32 => 4usize,
            GgmlType::F16 | GgmlType::Bf16 => 2,
            _ => return Err(format!("unsupported dtype {dtype:?} in dequant_range")),
        };
        let sub = &src[elem_off * esize..elem_off * esize + n * esize];
        return dequant_tensor(sub, dtype, n);
    }
    let ebe = match dtype {
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8K => 256,
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 | GgmlType::Q8_1 => 32,
        _ => 1,
    };
    debug_assert_eq!(elem_off % ebe, 0);
    let blk = elem_off / ebe;
    let nblocks = n.div_ceil(ebe);
    let byte_len = nblocks * be;
    let sub = &src[blk * be..blk * be + byte_len];
    let mut out = dequant_tensor(sub, dtype, nblocks * ebe)?;
    out.truncate(n);
    Ok(out)
}

/// Convert one source tensor payload into GPU-coalesced Q4_FWB superblocks.
/// `cols` (elements per row) must be a multiple of 256.
fn convert_to_q4_fwb(src: &[u8], dtype: &GgmlType, rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if cols % Q4_FWB_BLOCK_SIZE != 0 {
        return Err(format!("cols={cols} not multiple of {}", Q4_FWB_BLOCK_SIZE));
    }
    let numel = rows * cols;
    let mut out = Vec::with_capacity(numel / Q4_FWB_BLOCK_SIZE * Q4_FWB_BYTES);
    let mut elem_off = 0usize;
    while elem_off < numel {
        let n = CHUNK_ELEMS.min(numel - elem_off);
        let vals = dequant_range(src, dtype, elem_off, n)?;
        out.extend_from_slice(&quantize_q4_fwb(&vals));
        elem_off += n;
    }
    Ok(out)
}

fn run_job(path: &Path, job: &Job) -> Result<JobOut, String> {
    let src = read_payload(path, job.data_offset, job.byte_size)?;
    match job.target {
        Target::Embd => {
            let q4 = convert_to_q4_fwb(&src, &job.dtype, job.rows, job.cols)?;
            Ok(JobOut::Embd { raw: src, q4fwb: q4 })
        }
        Target::LmHead
        | Target::Wq(_)
        | Target::Wk(_)
        | Target::Wv(_)
        | Target::WqkvFused(_)
        | Target::Wo(_)
        | Target::Wgate(_)
        | Target::Wup(_)
        | Target::WgateUp(_)
        | Target::Wdown(_)
        | Target::WgateExps(_)
        | Target::WupExps(_)
        | Target::WdownExps(_)
        | Target::WshexpGate(_)
        | Target::WshexpUp(_)
        | Target::WshexpDown(_)
        | Target::SsmBeta(_)
        | Target::SsmFa(_)
        | Target::SsmGa(_)
        | Target::MlaQa(_)
        | Target::MlaQb(_)
        | Target::MlaKvA(_)
        | Target::AttnGate(_) => {
            let q = convert_to_q4_fwb(&src, &job.dtype, job.rows, job.cols)?;
            Ok(JobOut::Q4Fwb(q))
        }
        _ => {
            let vals = dequant_tensor(&src, &job.dtype, job.n_elems)?;
            Ok(JobOut::F32(vals))
        }
    }
}

/// Scratch buffers for batched (chunked) prefill: M tokens processed through
/// the transformer at once via `gemm_q4_fwb_mrp_m{4,8,16}`.
/// Layouts are token-major rows:
///   x, xb : [BMAX][h]
///   qkv   : [BMAX][q_dim + 2*kv_dim]  (q|k|v sections per token)
///   attn  : [BMAX][q_dim]
///   gu    : [BMAX][2*inter]           (gate|up halves per token)
///   iop_arr: [BMAX] u64 [pos | seq_len<<32] — per-token iop entries so the
///            pos-dependent kernels (rope/kv-write/attention) can be launched
///            for all chunk tokens without host iop re-uploads per layer.
///            Filled on-device by `iop_fill_seq` (stream-ordered; a pinned
///            staging buffer would race when the host laps the GPU).
pub struct PrefillScratch<'a> {
    #[allow(dead_code)]
    pub bmax: usize,
    pub x: DeviceBuf<'a>,
    pub xb: DeviceBuf<'a>,
    pub qkv: DeviceBuf<'a>,
    pub attn: DeviceBuf<'a>,
    pub gu: DeviceBuf<'a>,
    pub iop_arr: DeviceBuf<'a>,
    /// Q8_1-quantized activations for the dp4a (FIREWEB_DP4A) prefill path:
    /// [BMAX][qx_bpt] bytes where qx_bpt covers the largest quantized col
    /// count (max(h, q_dim, inter)). Unused on the f32 GEMM path.
    pub qx: DeviceBuf<'a>,
}

/// Decode-tail ("remainder") unrolled graph plus its ring-out buffers.
struct RemGraph<'a> {
    exec: CudaGraphExec<'a>,
    /// Owning device allocation for `pin`'s D2H target — never read directly,
    /// kept alive so the graph's writeback buffer outlives the exec.
    #[allow(dead_code)]
    dev: DeviceBuf<'a>,
    pin: PinnedBuf<'a>,
}

/// One half of a double-buffered ping-pong ring decode graph slot.
struct PingSlot<'a> {
    ring_dev: Option<DeviceBuf<'a>>,
    ring_pin: Option<PinnedBuf<'a>>,
    graphs_n: Vec<(u32, CudaGraphExec<'a>)>,
}

impl<'a> PingSlot<'a> {
    fn new() -> Self {
        Self {
            ring_dev: None,
            ring_pin: None,
            graphs_n: Vec::new(),
        }
    }
}

/// Decode CUDA graphs for one parameter combination, captured lazily on first
/// use and replayed on every later `generate*` call (serve mode). The graphs
/// are position-independent — pos/seq_len advance on-device inside `iop` via
/// `tok_step_epilogue`, tokens advance via `tok_dev`, and bans through `ban_pin` —
/// so disjoint ping-pong slots (`slots[0]`, `slots[1]`) can execute back-to-back
/// on the GPU queue with zero WDDM inter-batch bubble.
struct DecodeGraphSet<'a> {
    rep_key: u32, // rep_penalty.to_bits()
    graph_batch: usize,
    ngram_zero: bool,
    slots: [PingSlot<'a>; 2],
    tok_out: Option<DeviceBuf<'a>>,
    /// rem[i] = unrolled graph of exactly `i` decode steps + its D2H ring
    /// (i in 2..=graph_batch), captured lazily per remainder size.
    rem: Vec<Option<RemGraph<'a>>>,
    /// Single-step forward + output-norm + LM-head + argmax graph.
    one_step: Option<CudaGraphExec<'a>>,
}

impl<'a> DecodeGraphSet<'a> {
    fn new(rep_key: u32, graph_batch: usize, ngram_zero: bool) -> Self {
        Self {
            rep_key,
            graph_batch,
            ngram_zero,
            slots: [PingSlot::new(), PingSlot::new()],
            tok_out: None,
            rem: (0..=graph_batch).map(|_| None).collect(),
            one_step: None,
        }
    }
}

/// Cross-request CUDA graph + scratch cache owned by `Runner`.
struct GraphCache<'a> {
    /// Decode graph sets, keyed by (rep_penalty, graph_batch, ngram==0).
    decode: Vec<DecodeGraphSet<'a>>,
    /// Persistent prompt-token staging for prefill, indexed by token slot.
    toks_dev: Option<DeviceBuf<'a>>,
    toks_pin: Option<PinnedBuf<'a>>,
    toks_cap: usize, // capacity in token ids
    /// Prefill single-token step-graphs by unroll count.
    prefill: Vec<Option<CudaGraphExec<'a>>>,
    /// Batched prefill chunk graphs keyed by `(m, mk, splits_bucket)`.
    chunk_graphs: Vec<(usize, u32, u32, CudaGraphExec<'a>)>,
}

impl<'a> GraphCache<'a> {
    fn new() -> Self {
        Self {
            decode: Vec::new(),
            toks_dev: None,
            toks_pin: None,
            toks_cap: 0,
            prefill: Vec::new(),
            chunk_graphs: Vec::new(),
        }
    }

    /// Find or create the decode graph set for this config (FIFO cap 4).
    fn decode_set(&mut self, rep_key: u32, graph_batch: usize, ngram_zero: bool) -> &mut DecodeGraphSet<'a> {
        if let Some(i) = self.decode.iter().position(|d| {
            d.rep_key == rep_key && d.graph_batch == graph_batch && d.ngram_zero == ngram_zero
        }) {
            return &mut self.decode[i];
        }
        if self.decode.len() >= 4 {
            self.decode.remove(0);
        }
        self.decode.push(DecodeGraphSet::new(rep_key, graph_batch, ngram_zero));
        self.decode.last_mut().unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    fn chunk_graph(
        &mut self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'a>,
        runner: &Runner<'a>,
        m: usize,
        mk: u32,
        pos_end: u32,
    ) -> Option<&CudaGraphExec<'a>> {
        let splits = attention_splits(pos_end.max(1));
        if let Some(pos_idx) = self
            .chunk_graphs
            .iter()
            .position(|(cm, cmk, csp, _)| *cm == m && *cmk == mk && *csp == splits)
        {
            return Some(&self.chunk_graphs[pos_idx].3);
        }
        let exec = (|| -> Result<CudaGraphExec<'_>, String> {
            stream.begin_capture()?;
            runner.forward_prefill_chunk(kernels, stream, m, mk, pos_end)?;
            stream.end_capture()
        })()
        .ok()?;
        if self.chunk_graphs.len() >= 16 {
            self.chunk_graphs.remove(0);
        }
        self.chunk_graphs.push((m, mk, splits, exec));
        self.chunk_graphs.last().map(|e| &e.3)
    }

    /// Get (capturing on first use) the prefill graph of `steps` unrolled
    /// steps. Returns a shared ref into the cache — callers must not touch
    /// `self` while holding it. Returns None for sizes we refuse to cache
    /// (>64), when the token buffer is missing, or on capture failure —
    /// callers then fall back to raw launches.
    #[allow(clippy::too_many_arguments)]
    fn prefill_graph(
        &mut self,
        steps: usize,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'a>,
        runner: &Runner<'a>,
        eptr: u64,
        h_dim: u32,
        pos_hint: u32,
    ) -> Option<&CudaGraphExec<'a>> {
        if steps == 0 || steps > 64 {
            return None;
        }
        if self.prefill.len() <= steps {
            self.prefill.resize_with(steps + 1, || None);
        }
        if self.prefill[steps].is_none() {
            let toks_ptr = self.toks_dev.as_ref()?.ptr;
            let exec = (|| -> Result<CudaGraphExec<'_>, String> {
                stream.begin_capture()?;
                for _ in 0..steps {
                    kernels.embed_q4_k_iop(
                        stream,
                        runner.engine.x.ptr,
                        eptr,
                        toks_ptr,
                        runner.engine.iop.ptr,
                        h_dim,
                        0, // absolute indexing: idx = iop.pos
                    )?;
                    runner.engine.forward_token_no_iop(kernels, stream, pos_hint)?;
                    kernels.iop_step_bump(stream, runner.engine.iop.ptr)?;
                }
                stream.end_capture()
            })()
            .ok()?;
            self.prefill[steps] = Some(exec);
        }
        self.prefill[steps].as_ref()
    }
}

pub struct Runner<'a> {
    /// Persistent stream + ping-pong events reused across all decode/serve calls.
    stream: CudaStream<'a>,
    ev_a: CudaEvent<'a>,
    ev_b: CudaEvent<'a>,
    /// Lazily-captured decode/prefill CUDA graphs, reused across requests.
    graph_cache: RefCell<GraphCache<'a>>,
    /// Context the runner's buffers/graphs were allocated from — needed so
    /// per-request code can allocate `'a`-lifetime buffers for the cache.
    cuda_ctx: &'a CudaContext,
    pub engine: TransformerEngine<'a>,
    pub lm_head: DeviceBuf<'a>,
    pub output_norm_w: DeviceBuf<'a>,
    pub logits: DeviceBuf<'a>,
    pub tok_dev: DeviceBuf<'a>,
    pub tok_pin: PinnedBuf<'a>,
    pub embd_dev: Option<DeviceBuf<'a>>,
    pub embd_host_dev: Option<PinnedDevBuf<'a>>,
    #[allow(dead_code)]
    pub embd_is_tied: bool,
    /// u32 occurrence counts per vocab id (repetition penalty state, lazily allocated).
    pub counts_dev: Option<DeviceBuf<'a>>,
    /// Device u32[5]: [nban, ban0..ban3] read by argmax_f32.
    pub ban_dev: DeviceBuf<'a>,
    /// Pinned staging for ban_dev; graph memcpy node re-reads it per replay.
    pub ban_pin: PinnedBuf<'a>,
    pub vocab: usize,
    pub eos_id: u32,
    embd_raw: Vec<u8>,
    embd_dtype: GgmlType,
    embd_cols: usize, // elements per embedding row (= hidden_size)
    /// Batched-prefill scratch (allocated at load; used when eligible).
    pub pb: Option<PrefillScratch<'a>>,
    // Declare owning buffers AFTER engine/lm_head/output_norm_w/embd_dev so views drop first.
    _dummy: DeviceBuf<'a>,
    _slab: Option<DeviceBuf<'a>>,
    _arena: DeviceArena<'a>,
}

#[allow(dead_code)]
fn take_q4<'a>(
    map: &mut HashMap<String, JobOut>,
    ctx: &'a CudaContext,
    name: &str,
) -> Result<DeviceBuf<'a>, String> {
    match map.remove(name) {
        Some(JobOut::Q4Fwb(b)) => ctx.upload_bytes(&b),
        Some(_) => Err(format!("{name}: unexpected payload kind")),
        None => Err(format!("missing tensor {name}")),
    }
}

/// Extract a Q4_FWB payload as raw bytes (for fused-weight concatenation).
fn take_q4_bytes(map: &mut HashMap<String, JobOut>, name: &str) -> Result<Vec<u8>, String> {
    match map.remove(name) {
        Some(JobOut::Q4Fwb(b)) => Ok(b),
        Some(_) => Err(format!("{name}: unexpected payload kind")),
        None => Err(format!("missing tensor {name}")),
    }
}

/// Repack a Q4_FWB tensor (rows x n_super x 144B row-major) into the
/// warp-packed layout consumed by `quant_gemv_q4_fwb_mrp`:
///
/// PAIR-PACKED layout (v5): superblocks are grouped into pairs. For each
/// group of 4 rows, `n_pairs = ceil(n_super/2)` consecutive pair slots of
/// 1152B each (= 9 x 128B, fully 128B-aligned):
///   pair p covers superblocks s = 2p (first half) and s = 2p+1 (second):
///     [0..512)    packed nibbles of s=2p   (32 lanes x 16B, lane-major)
///     [512..1024) packed nibbles of s=2p+1
///     [1024..1088) scales of s=2p  (4 rows x 16B)
///     [1088..1152) scales of s=2p+1
/// Lane l's 16B chunk at packed_base + l*16 holds the four u32 words (one
/// per row r at l*16 + r*4) that the kernel used to fetch with 4x ld.u32
/// at r*128 + l*4, so each warp still issues ONE ld.global.v4.u32 per
/// superblock. Both packed halves and both scale bursts start on 128B
/// boundaries, eliminating the 64B-misaligned L2 wavefronts of the old
/// 576B-stride layout. When n_super is odd the last pair's second half is
/// zero padding (kernels never index it: s < n_super).
pub(crate) fn repack_q4_fwb_warp(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let n_super = cols / 256;
    let srow = n_super * 144;
    let ng = rows.div_ceil(4);
    let n_pairs = n_super.div_ceil(2);
    let gs = n_pairs * 1152;
    let mut dst = vec![0u8; ng * gs];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(ng.max(1));
    if n_threads <= 1 || ng < 64 || gs == 0 {
        for g in 0..ng {
            for s in 0..n_super {
                let p = s >> 1;
                let d = g * gs + p * 1152 + (s & 1) * 512;
                let sd = g * gs + p * 1152 + 1024 + (s & 1) * 64;
                for r in 0..4 {
                    let row = g * 4 + r;
                    if row < rows {
                        let sb = row * srow + s * 144;
                        for l in 0..32 {
                            let dd = d + l * 16 + r * 4;
                            dst[dd..dd + 4]
                                .copy_from_slice(&src[sb + 16 + l * 4..sb + 16 + l * 4 + 4]);
                        }
                        dst[sd + r * 16..sd + r * 16 + 16]
                            .copy_from_slice(&src[sb..sb + 16]);
                    }
                }
            }
        }
        return dst;
    }
    let groups_per_chunk = ng.div_ceil(n_threads);
    let chunk_bytes = groups_per_chunk * gs;
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in dst.chunks_mut(chunk_bytes).enumerate() {
            let g_start = chunk_idx * groups_per_chunk;
            let g_count = out_chunk.len() / gs;
            scope.spawn(move || {
                for local_g in 0..g_count {
                    let g = g_start + local_g;
                    for s in 0..n_super {
                        let p = s >> 1;
                        let d = local_g * gs + p * 1152 + (s & 1) * 512;
                        let sd = local_g * gs + p * 1152 + 1024 + (s & 1) * 64;
                        for r in 0..4 {
                            let row = g * 4 + r;
                            if row < rows {
                                let sb = row * srow + s * 144;
                                for l in 0..32 {
                                    let dd = d + l * 16 + r * 4;
                                    out_chunk[dd..dd + 4].copy_from_slice(
                                        &src[sb + 16 + l * 4..sb + 16 + l * 4 + 4],
                                    );
                                }
                                out_chunk[sd + r * 16..sd + r * 16 + 16]
                                    .copy_from_slice(&src[sb..sb + 16]);
                            }
                        }
                    }
                }
            });
        }
    });
    dst
}

fn cache_path_v3(fwb_path: &Path) -> PathBuf {
    fwb_path.with_extension("fwbc3")
}

fn take_f32_bytes(map: &mut HashMap<String, JobOut>, name: &str) -> Result<Vec<u8>, String> {
    match map.remove(name) {
        Some(JobOut::F32(v)) => {
            let mut out = Vec::with_capacity(v.len() * 4);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        Some(_) => Err(format!("{name}: unexpected payload kind")),
        None => Err(format!("missing tensor {name}")),
    }
}

fn take_f32_as_f16_bytes(map: &mut HashMap<String, JobOut>, name: &str) -> Result<Vec<u8>, String> {
    match map.remove(name) {
        Some(JobOut::F32(v)) => Ok(f32_slice_to_f16_bytes(&v)),
        Some(_) => Err(format!("{name}: unexpected payload kind")),
        None => Err(format!("missing tensor {name}")),
    }
}

fn take_norm_bytes(
    map: &mut HashMap<String, JobOut>,
    name: &str,
) -> Result<Option<Vec<u8>>, String> {
    match map.remove(name) {
        Some(JobOut::F32(v)) => {
            let mut out = Vec::with_capacity(v.len() * 4);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(Some(out))
        }
        Some(_) => Err(format!("{name}: unexpected payload kind")),
        None => Ok(None),
    }
}

// ============================================================================
// .fwbc weight cache: stores the converted JobOut payloads (post-dequant/
// requant, pre-GPU-assembly) so repeat loads skip the ~8s CPU conversion.
// Layout: "FWBC" | u32 version | u64 fingerprint | u32 record_count |
//         per record: u32 name_len, name, u8 kind, payload
// kind 0 = Q4Fwb(bytes) | 1 = F32(f32 LE bytes) | 2 = Embd{raw, q4fwb}
// ============================================================================

fn fwbc_fingerprint(
    jobs: &[Job],
    n_layers: usize,
    hidden: usize,
    inter: usize,
    n_heads: u32,
    n_kv: u32,
    theta: f32,
    rms_eps: f32,
    head_dim: usize,
    vocab: usize,
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for v in [
        n_layers as u64,
        hidden as u64,
        inter as u64,
        n_heads as u64,
        n_kv as u64,
        head_dim as u64,
        vocab as u64,
    ] {
        mix(&v.to_le_bytes());
    }
    mix(&theta.to_bits().to_le_bytes());
    mix(&rms_eps.to_bits().to_le_bytes());
    for j in jobs {
        mix(j.name.as_bytes());
        mix(&[0]);
        mix(&j.dtype.as_u32().to_le_bytes());
        for v in [j.cols as u64, j.rows as u64, j.n_elems as u64, j.byte_size] {
            mix(&v.to_le_bytes());
        }
    }
    h
}

#[allow(dead_code)]
fn write_fwbc(
    path: &Path,
    fingerprint: u64,
    map: &HashMap<String, JobOut>,
) -> Result<(), String> {
    let tmp = path.with_extension("fwbc.tmp");
    let f = File::create(&tmp).map_err(|e| format!("create {tmp:?}: {e}"))?;
    let mut w = std::io::BufWriter::with_capacity(8 * 1024 * 1024, f);
    use std::io::Write;
    w.write_all(b"FWBC").map_err(|e| e.to_string())?;
    w.write_all(&1u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&fingerprint.to_le_bytes()).map_err(|e| e.to_string())?;
    let mut names: Vec<&String> = map.keys().collect();
    names.sort();
    w.write_all(&(names.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for name in names {
        let nb = name.as_bytes();
        w.write_all(&(nb.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(nb).map_err(|e| e.to_string())?;
        match &map[name] {
            JobOut::Q4Fwb(b) => {
                w.write_all(&[0u8]).map_err(|e| e.to_string())?;
                w.write_all(&(b.len() as u64).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                w.write_all(b).map_err(|e| e.to_string())?;
            }
            JobOut::F32(v) => {
                w.write_all(&[1u8]).map_err(|e| e.to_string())?;
                w.write_all(&(v.len() as u64).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                for x in v {
                    w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
            JobOut::Embd { raw, q4fwb } => {
                w.write_all(&[2u8]).map_err(|e| e.to_string())?;
                w.write_all(&(raw.len() as u64).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                w.write_all(raw).map_err(|e| e.to_string())?;
                w.write_all(&(q4fwb.len() as u64).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                w.write_all(q4fwb).map_err(|e| e.to_string())?;
            }
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {tmp:?}: {e}"))?;
    Ok(())
}

fn read_fwbc(
    path: &Path,
    fingerprint: u64,
    jobs: &[Job],
) -> Option<HashMap<String, JobOut>> {
    use std::io::Read;
    let f = File::open(path).ok()?;
    let mut r = std::io::BufReader::with_capacity(8 * 1024 * 1024, f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"FWBC" {
        return None;
    }
    let mut buf8 = [0u8; 8];
    let mut buf4 = [0u8; 4];
    r.read_exact(&mut buf4).ok()?;
    if u32::from_le_bytes(buf4) != 1 {
        return None;
    }
    r.read_exact(&mut buf8).ok()?;
    if u64::from_le_bytes(buf8) != fingerprint {
        return None;
    }
    r.read_exact(&mut buf4).ok()?;
    let count = u32::from_le_bytes(buf4) as usize;
    let mut map = HashMap::with_capacity(count);
    let read_u64 = |r: &mut std::io::BufReader<File>| -> Option<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    };
    let read_u32 = |r: &mut std::io::BufReader<File>| -> Option<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    };
    for _ in 0..count {
        let nlen = read_u32(&mut r)? as usize;
        let mut nb = vec![0u8; nlen];
        r.read_exact(&mut nb).ok()?;
        let name = String::from_utf8(nb).ok()?;
        let mut kind = [0u8; 1];
        r.read_exact(&mut kind).ok()?;
        let out = match kind[0] {
            0 => {
                let len = read_u64(&mut r)? as usize;
                let mut b = vec![0u8; len];
                r.read_exact(&mut b).ok()?;
                JobOut::Q4Fwb(b)
            }
            1 => {
                let n = read_u64(&mut r)? as usize;
                let mut b = vec![0u8; n * 4];
                r.read_exact(&mut b).ok()?;
                let v = b
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                JobOut::F32(v)
            }
            2 => {
                let rlen = read_u64(&mut r)? as usize;
                let mut raw = vec![0u8; rlen];
                r.read_exact(&mut raw).ok()?;
                let qlen = read_u64(&mut r)? as usize;
                let mut q4 = vec![0u8; qlen];
                r.read_exact(&mut q4).ok()?;
                JobOut::Embd { raw, q4fwb: q4 }
            }
            _ => return None,
        };
        map.insert(name, out);
    }
    if !jobs.iter().all(|j| map.contains_key(&j.name)) {
        return None;
    }
    Some(map)
}

pub fn load_model<'a>(
    ctx: &'a CudaContext,
    path: &Path,
    max_seq: u32,
    threads: usize,
) -> Result<Runner<'a>, String> {
    let t0 = Instant::now();
    let no_cache = std::env::var_os("FIREWEB_NO_CACHE").is_some();
    let fwb_sig = crate::loader::fwb_signature(path)?;
    let fwbc3_path = cache_path_v3(path);

    // Single-file .fwb with embedded FWC3 slab is authoritative when present.
    let mut loaded = match crate::loader::read_embedded_fwb(ctx, path) {
        Ok(Some(ls)) => {
            println!(
                "Loaded embedded .fwb slab in {:.2}s",
                t0.elapsed().as_secs_f64()
            );
            Some(ls)
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("warning: embedded slab read failed ({e}), trying sidecar cache");
            None
        }
    };

    if loaded.is_none() && !no_cache {
        loaded = match crate::loader::read_fwbc3(ctx, &fwbc3_path, &fwb_sig)? {
            Some(ls) => {
                println!(
                    "Loaded .fwbc3 slab cache in {:.2}s",
                    t0.elapsed().as_secs_f64()
                );
                Some(ls)
            }
            None => None,
        };
    }

    // Whether lm_head is tied to token_embd (no separate output.weight tensor).
    // Only known on the cache-miss path; cache hits default to true (unused so far).
    let mut embd_is_tied = true;

    if loaded.is_none() {
        let mut file = File::open(path).map_err(|e| format!("open {path:?}: {e}"))?;
        let fwb = FwbFile::open(&mut file).map_err(|e| format!("parse .fwb: {e}"))?;

        let md = meta_map(&fwb);
        let arch = match md.get("general.architecture") {
            Some(GgufMetadataValue::String(s)) => s.clone(),
            _ => "llama".to_string(),
        };
        let n_layers = meta_u64(&md, &arch, "block_count").unwrap_or(0) as usize;
        let hidden = meta_u64(&md, &arch, "embedding_length").unwrap_or(0) as usize;
        let inter = meta_u64(&md, &arch, "feed_forward_length").unwrap_or(0) as usize;
        let n_heads = meta_u64(&md, &arch, "attention.head_count").unwrap_or(0) as u32;
        let n_kv = match meta_get(&md, &arch, "attention.head_count_kv") {
            Some(GgufMetadataValue::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_u64())
                .filter(|&x| x > 0)
                .max()
                .unwrap_or(1) as u32,
            Some(v) => v.as_u64().unwrap_or(n_heads as u64) as u32,
            None => n_heads,
        };
        let theta = meta_f32(&md, &arch, "rope.freq_base").unwrap_or(10000.0);
        let rms_eps = meta_f32(&md, &arch, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let moe_inter = meta_u64(&md, &arch, "expert_feed_forward_length").unwrap_or(0) as u32;
        let shexp_inter_meta = meta_u64(&md, &arch, "expert_shared_feed_forward_length")
            .unwrap_or(moe_inter as u64) as u32;
        let n_exp_groups = meta_u64(&md, &arch, "expert_group_count").unwrap_or(0) as u32;
        let topk_group = meta_u64(&md, &arch, "expert_group_used_count").unwrap_or(0) as u32;
        let routed_scale = meta_f32(&md, &arch, "expert_weights_scale").unwrap_or(1.0);
        let gating_func = meta_u64(&md, &arch, "expert_gating_func").unwrap_or(0);
        let bailing_gate = arch == "bailingmoe3" || gating_func == 2;
        let kda_lower_bound = meta_f32(&md, &arch, "kda.gate_lower_bound").unwrap_or(-5.0);
        let mla_q_lora = meta_u64(&md, &arch, "attention.q_lora_rank").unwrap_or(0) as u32;
        let mla_kv_lora = meta_u64(&md, &arch, "attention.kv_lora_rank").unwrap_or(0) as u32;
        let mla_rope_dim = meta_u64(&md, &arch, "rope.dimension_count").unwrap_or(0) as u32;
        let mla_key_len = meta_u64(&md, &arch, "attention.key_length_mla").unwrap_or(0) as u32;
        let mla_v_dim = meta_u64(&md, &arch, "attention.value_length_mla").unwrap_or(0) as u32;
        let mla_qk_nope = mla_key_len.saturating_sub(mla_rope_dim);
        let eos_id = md
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| match v {
                GgufMetadataValue::Array(a) => a.first().and_then(|x| x.as_u64()),
                _ => v.as_u64(),
            })
            .unwrap_or(2) as u32;
        if n_layers == 0 || hidden == 0 || n_heads == 0 {
            return Err("missing architecture metadata in .fwb".into());
        }

        let mut jobs: Vec<Job> = Vec::new();
        let mut embd_dims: Option<[u64; 4]> = None;
        let mut embd_dtype: Option<GgmlType> = None;
        let mut has_moe = false;
        let mut has_output_w = false;
        for t in &fwb.tensors {
            if t.name.contains("_exps.") || t.name.contains("shexp") {
                has_moe = true;
            }
            let target = classify(&t.name, n_layers);
            if target == Target::LmHead {
                has_output_w = true;
            }
            if target == Target::Skip {
                continue;
            }
            let n_dims = t.n_dims as usize;
            let d0 = t.dims[0] as usize;
            let rows_prod = if n_dims > 1 {
                t.dims.iter().skip(1).take(n_dims - 1).product::<u64>() as usize
            } else {
                1
            };
            let (cols, rows) = if n_dims <= 1 || rows_prod == 0 {
                (d0, 1)
            } else {
                (d0, rows_prod)
            };
            let n_elems = t.dims.iter().take(n_dims).product::<u64>() as usize;
            if target == Target::Embd {
                embd_dims = Some(t.dims);
                embd_dtype = Some(t.ggml_type);
            }
            jobs.push(Job {
                name: t.name.clone(),
                dtype: t.ggml_type,
                cols,
                rows,
                n_elems,
                data_offset: t.data_offset,
                byte_size: t.byte_size,
                target,
            });
        }
        let n_experts = fwb.header.n_experts;
        let top_k = (fwb.header.n_experts_used as u32).max(if n_experts > 0 { 1 } else { 0 });
        let embd_dims = embd_dims.ok_or("token_embd.weight not found")?;
        let embd_dtype = embd_dtype.ok_or("token_embd.weight not found")?;
        let embd_cols = embd_dims[0] as usize;
        let vocab = embd_dims[1] as usize;
        if embd_cols != hidden {
            return Err(format!("embedding_length mismatch: meta={hidden} embd={embd_cols}"));
        }

        // head_dim from attn_q out_features / n_heads
        let q_rows = jobs
            .iter()
            .find(|j| matches!(j.target, Target::Wq(0)))
            .map(|j| j.rows)
            .unwrap_or(0);
        let head_dim = if q_rows > 0 && n_heads > 0 {
            q_rows / n_heads as usize
        } else {
            hidden / n_heads.max(1) as usize
        };
        if head_dim == 0 || head_dim % 32 != 0 {
            return Err(format!("unsupported head_dim={head_dim} (must be multiple of 32)"));
        }

        let cfg = TransformerConfig {
            name: "fwb-model",
            n_layers,
            hidden_dim: hidden as u32,
            intermediate_dim: inter as u32,
            n_q_heads: n_heads,
            n_kv_heads: n_kv,
            head_dim: head_dim as u32,
            max_seq,
            n_experts: if has_moe { n_experts } else { 0 },
            top_k: if has_moe { top_k } else { 0 },
            rope_theta: theta,
            rms_eps,
            moe_inter,
            n_exp_groups,
            topk_group,
            routed_scale,
            bailing_gate,
            kda_lower_bound,
            mla_q_lora,
            mla_kv_lora,
            mla_qk_nope,
            mla_rope_dim,
            mla_v_dim,
        };

        println!(
            "Loading .fwb: {}L H={} I={} heads={}/{} hd={} vocab={} theta={} eps={:.2e}",
            n_layers, hidden, inter, n_heads, n_kv, head_dim, vocab, theta, rms_eps
        );

        let cache_path = path.with_extension("fwbc");
        let fingerprint = fwbc_fingerprint(
            &jobs, n_layers, hidden, inter, n_heads, n_kv, theta, rms_eps, head_dim, vocab,
        );
        let mut map: HashMap<String, JobOut> = if no_cache {
            HashMap::new()
        } else {
            read_fwbc(&cache_path, fingerprint, &jobs).unwrap_or_default()
        };
        if map.len() == jobs.len() && jobs.iter().all(|j| map.contains_key(&j.name)) {
            println!(
                "Loaded .fwbc weight cache in {:.2}s",
                t0.elapsed().as_secs_f64()
            );
        } else {
            map.clear();
            let jobs = Arc::new(jobs);
            let path = Arc::new(PathBuf::from(path));
            let n_threads = threads.max(1);
            let mut chunks: Vec<Vec<usize>> = vec![Vec::new(); n_threads];
            let mut order: Vec<usize> = (0..jobs.len()).collect();
            order.sort_by_key(|&i| std::cmp::Reverse(jobs[i].byte_size));
            let mut loads = vec![0u64; n_threads];
            for &i in &order {
                let t = loads.iter().enumerate().min_by_key(|(_, l)| *l).unwrap().0;
                chunks[t].push(i);
                loads[t] += jobs[i].byte_size;
            }
            map = HashMap::with_capacity(jobs.len());
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in chunks {
                    if chunk.is_empty() {
                        continue;
                    }
                    let jobs = Arc::clone(&jobs);
                    let path = Arc::clone(&path);
                    handles.push(s.spawn(move || {
                        let mut local = Vec::new();
                        for &i in &chunk {
                            let job = &jobs[i];
                            let out = run_job(&path, job)
                                .map_err(|e| format!("{}: {e}", job.name))?;
                            local.push((job.name.clone(), out));
                        }
                        Ok::<_, String>(local)
                    }));
                }
                for h in handles {
                    let local = h.join().map_err(|_| "worker panicked".to_string())??;
                    for (n, o) in local {
                        map.insert(n, o);
                    }
                }
                Ok::<_, String>(())
            })?;
            println!("Weights converted in {:.2}s", t0.elapsed().as_secs_f64());
        }

        let h = cfg.hidden_dim;
        let q_dim_l = cfg.n_q_heads as usize * cfg.head_dim as usize;
        let row_bytes = (h as usize / 256) * 144;
        let m_inter_eff = if moe_inter > 0 { moe_inter as usize } else { inter };
        let shexp_inter_eff = if shexp_inter_meta > 0 { shexp_inter_meta as usize } else { m_inter_eff };
        let mut blobs: Vec<(String, Vec<u8>)> = Vec::with_capacity(n_layers * 14 + 4);
        let mut layer_specs: Vec<crate::loader::LayerSpec> = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = format!("blk.{l}.");
            let is_kda = map.contains_key(&format!("{p}ssm_a"));
            let is_mla = !is_kda && map.contains_key(&format!("{p}attn_q_a.weight"));
            let mut kda_has_dt_bias = false;
            let mut mla_has_gate = false;
            if is_kda {
                // KDA attention layer (fuse beta onto kda_qkvfgb when n_heads % 4 == 0)
                let mut qkvfg_b = take_q4_bytes(&mut map, &format!("{p}attn_q.weight"))?;
                qkvfg_b.extend_from_slice(&take_q4_bytes(&mut map, &format!("{p}attn_k.weight"))?);
                qkvfg_b.extend_from_slice(&take_q4_bytes(&mut map, &format!("{p}attn_v.weight"))?);
                qkvfg_b.extend_from_slice(&take_q4_bytes(&mut map, &format!("{p}ssm_f_a.weight"))?);
                qkvfg_b.extend_from_slice(&take_q4_bytes(&mut map, &format!("{p}ssm_g_a.weight"))?);
                let beta_b = take_q4_bytes(&mut map, &format!("{p}ssm_beta.weight"))?;
                if n_heads % 4 == 0 {
                    qkvfg_b.extend_from_slice(&beta_b);
                    let rows = qkvfg_b.len() / row_bytes;
                    blobs.push((format!("{p}kda_qkvfgb"), repack_q4_fwb_warp(&qkvfg_b, rows, h as usize)));
                } else {
                    let rows = qkvfg_b.len() / row_bytes;
                    blobs.push((format!("{p}kda_qkvfg"), repack_q4_fwb_warp(&qkvfg_b, rows, h as usize)));
                    blobs.push((format!("{p}kda_beta"), repack_q4_fwb_warp(&beta_b, n_heads as usize, h as usize)));
                }
                blobs.push((format!("{p}kda_conv_q"), take_f32_bytes(&mut map, &format!("{p}ssm_conv1d_q.weight"))?));
                blobs.push((format!("{p}kda_conv_k"), take_f32_bytes(&mut map, &format!("{p}ssm_conv1d_k.weight"))?));
                blobs.push((format!("{p}kda_conv_v"), take_f32_bytes(&mut map, &format!("{p}ssm_conv1d_v.weight"))?));
                blobs.push((format!("{p}kda_a"), take_f32_bytes(&mut map, &format!("{p}ssm_a"))?));
                if let Some(dt) = take_norm_bytes(&mut map, &format!("{p}ssm_dt.bias"))? {
                    kda_has_dt_bias = true;
                    blobs.push((format!("{p}kda_dt"), dt));
                }
                blobs.push((format!("{p}kda_norm"), take_f32_bytes(&mut map, &format!("{p}ssm_norm.weight"))?));
                let wo_b = take_q4_bytes(&mut map, &format!("{p}attn_output.weight"))?;
                blobs.push((format!("{p}wo"), repack_q4_fwb_warp(&wo_b, h as usize, q_dim_l)));
            } else if is_mla {
                // MLA attention layer (store kb/vb in F16)
                let qa_b = take_q4_bytes(&mut map, &format!("{p}attn_q_a.weight"))?;
                let qb_b = take_q4_bytes(&mut map, &format!("{p}attn_q_b.weight"))?;
                let qb_rows = (n_heads * (mla_qk_nope + mla_rope_dim)) as usize;
                blobs.push((format!("{p}mla_qb"), repack_q4_fwb_warp(&qb_b, qb_rows, mla_q_lora as usize)));
                let kva_b = take_q4_bytes(&mut map, &format!("{p}attn_kv_a_mqa.weight"))?;
                let kva_rows = kva_b.len() / row_bytes;
                blobs.push((format!("{p}mla_kva_norm"), take_f32_bytes(&mut map, &format!("{p}attn_kv_a_norm.weight"))?));
                blobs.push((format!("{p}mla_kb"), take_f32_as_f16_bytes(&mut map, &format!("{p}attn_k_b.weight"))?));
                blobs.push((format!("{p}mla_vb"), take_f32_as_f16_bytes(&mut map, &format!("{p}attn_v_b.weight"))?));
                let gb_opt = if map.contains_key(&format!("{p}attn_gate.weight")) {
                    mla_has_gate = true;
                    Some(take_q4_bytes(&mut map, &format!("{p}attn_gate.weight"))?)
                } else {
                    None
                };
                // Pack w_qa + w_kv_a + w_gate into ONE Q4_FWB blob (rows are
                // independent -> bit-identical) so the three input GEMVs can
                // launch as a single kernel. repack groups rows in 4s, so
                // every section must start on a 4-row boundary.
                let pack_qka = (mla_q_lora as usize) % 4 == 0 && kva_rows % 4 == 0;
                if pack_qka {
                    let mut qka_b = qa_b;
                    qka_b.extend_from_slice(&kva_b);
                    if let Some(gb) = &gb_opt {
                        qka_b.extend_from_slice(gb);
                    }
                    let qka_rows = qka_b.len() / row_bytes;
                    blobs.push((format!("{p}mla_qka"), repack_q4_fwb_warp(&qka_b, qka_rows, h as usize)));
                } else {
                    blobs.push((format!("{p}mla_qa"), repack_q4_fwb_warp(&qa_b, mla_q_lora as usize, h as usize)));
                    blobs.push((format!("{p}mla_kva"), repack_q4_fwb_warp(&kva_b, kva_rows, h as usize)));
                    if let Some(gb) = &gb_opt {
                        blobs.push((format!("{p}mla_gate"), repack_q4_fwb_warp(gb, n_heads as usize, h as usize)));
                    }
                }
                blobs.push((format!("{p}mla_qa_norm"), take_f32_bytes(&mut map, &format!("{p}attn_q_a_norm.weight"))?));
                let wo_b = take_q4_bytes(&mut map, &format!("{p}attn_output.weight"))?;
                blobs.push((format!("{p}wo"), repack_q4_fwb_warp(&wo_b, h as usize, (n_heads * mla_v_dim) as usize)));
            } else if map.contains_key(&format!("{p}attn_q.weight")) {
                let mut wqkv_b = take_q4_bytes(&mut map, &format!("{p}attn_q.weight"))?;
                wqkv_b.extend_from_slice(&take_q4_bytes(&mut map, &format!("{p}attn_k.weight"))?);
                wqkv_b.extend_from_slice(&take_q4_bytes(&mut map, &format!("{p}attn_v.weight"))?);
                let wqkv_rows = wqkv_b.len() / row_bytes;
                blobs.push((format!("{p}wqkv"), repack_q4_fwb_warp(&wqkv_b, wqkv_rows, h as usize)));
                let wo_b = take_q4_bytes(&mut map, &format!("{p}attn_output.weight"))?;
                blobs.push((format!("{p}wo"), repack_q4_fwb_warp(&wo_b, h as usize, q_dim_l)));
            }

            let is_moe = map.contains_key(&format!("{p}ffn_gate_inp.weight"));
            let mut has_exp_bias = false;
            let mut has_shexp = false;
            if is_moe {
                blobs.push((format!("{p}w_router"), take_f32_as_f16_bytes(&mut map, &format!("{p}ffn_gate_inp.weight"))?));
                if let Some(eb) = take_norm_bytes(&mut map, &format!("{p}exp_probs_b.bias"))? {
                    has_exp_bias = true;
                    blobs.push((format!("{p}exp_bias"), eb));
                }
                has_shexp = map.contains_key(&format!("{p}ffn_gate_shexp.weight"));
                let batch_shexp = has_shexp && shexp_inter_eff == m_inter_eff;
                let mut shexp_gu_packed = None;
                let mut shexp_down_packed = None;
                if has_shexp {
                    let mut sgu = take_q4_bytes(&mut map, &format!("{p}ffn_gate_shexp.weight"))?;
                    sgu.extend_from_slice(&take_q4_bytes(&mut map, &format!("{p}ffn_up_shexp.weight"))?);
                    let s_rows = sgu.len() / row_bytes;
                    let sgu_p = repack_q4_fwb_warp(&sgu, s_rows, h as usize);
                    let sd = take_q4_bytes(&mut map, &format!("{p}ffn_down_shexp.weight"))?;
                    let sd_p = repack_q4_fwb_warp(&sd, h as usize, shexp_inter_eff);
                    if batch_shexp {
                        shexp_gu_packed = Some(sgu_p);
                        shexp_down_packed = Some(sd_p);
                    } else {
                        blobs.push((format!("{p}shexp_gu"), sgu_p));
                        blobs.push((format!("{p}shexp_down"), sd_p));
                    }
                }
                let g_exps = take_q4_bytes(&mut map, &format!("{p}ffn_gate_exps.weight"))?;
                let u_exps = take_q4_bytes(&mut map, &format!("{p}ffn_up_exps.weight"))?;
                let d_exps = take_q4_bytes(&mut map, &format!("{p}ffn_down_exps.weight"))?;
                let ne = n_experts as usize;
                let extra = if batch_shexp { 1 } else { 0 };
                let exp_row_bytes = m_inter_eff * row_bytes;
                let d_exp_bytes = (h as usize) * (m_inter_eff / 256) * 144;
                let mut gu_packed = Vec::with_capacity(
                    g_exps.len() * 2 + (ne + extra) * 1152 + shexp_gu_packed.as_ref().map_or(0, |v| v.len()),
                );
                let mut dn_packed = Vec::with_capacity(
                    d_exps.len() + (ne + extra) * 1152 + shexp_down_packed.as_ref().map_or(0, |v| v.len()),
                );
                for e in 0..ne {
                    let mut gu_e = Vec::with_capacity(2 * exp_row_bytes);
                    gu_e.extend_from_slice(&g_exps[e * exp_row_bytes..(e + 1) * exp_row_bytes]);
                    gu_e.extend_from_slice(&u_exps[e * exp_row_bytes..(e + 1) * exp_row_bytes]);
                    gu_packed.extend_from_slice(&repack_q4_fwb_warp(&gu_e, 2 * m_inter_eff, h as usize));
                    dn_packed.extend_from_slice(&repack_q4_fwb_warp(
                        &d_exps[e * d_exp_bytes..(e + 1) * d_exp_bytes],
                        h as usize,
                        m_inter_eff,
                    ));
                }
                if let (Some(sgu_p), Some(sd_p)) = (shexp_gu_packed, shexp_down_packed) {
                    gu_packed.extend_from_slice(&sgu_p);
                    dn_packed.extend_from_slice(&sd_p);
                }
                blobs.push((format!("{p}w_gu_exps"), gu_packed));
                blobs.push((format!("{p}w_down_exps"), dn_packed));
            } else {
                let mut wgu_b = take_q4_bytes(&mut map, &format!("{p}ffn_gate.weight"))?;
                wgu_b.extend_from_slice(&take_q4_bytes(&mut map, &format!("{p}ffn_up.weight"))?);
                let wgu_rows = wgu_b.len() / row_bytes;
                blobs.push((format!("{p}wgu"), repack_q4_fwb_warp(&wgu_b, wgu_rows, h as usize)));
                let d_b = take_q4_bytes(&mut map, &format!("{p}ffn_down.weight"))?;
                let d_cols = d_b.len() / (h as usize * 144 / 256);
                blobs.push((format!("{p}wdown"), repack_q4_fwb_warp(&d_b, h as usize, d_cols)));
            }
            blobs.push((format!("{p}attn_norm"), take_f32_bytes(&mut map, &format!("{p}attn_norm.weight"))?));
            blobs.push((format!("{p}ffn_norm"), take_f32_bytes(&mut map, &format!("{p}ffn_norm.weight"))?));
            let mut has_q_norm = false;
            let mut has_k_norm = false;
            if let Some(qn) = take_norm_bytes(&mut map, &format!("{p}attn_q_norm.weight"))? {
                has_q_norm = true;
                blobs.push((format!("{p}q_norm"), qn));
            }
            if let Some(kn) = take_norm_bytes(&mut map, &format!("{p}attn_k_norm.weight"))? {
                has_k_norm = true;
                blobs.push((format!("{p}k_norm"), kn));
            }
            layer_specs.push(crate::loader::LayerSpec {
                is_kda,
                is_mla,
                is_moe,
                shexp_inter: if is_moe && has_shexp { shexp_inter_eff as u32 } else { 0 },
                kda_has_dt_bias,
                mla_has_gate,
                has_q_norm,
                has_k_norm,
                has_exp_bias,
                has_shexp,
            });
        }
        blobs.push(("output_norm".into(), take_f32_bytes(&mut map, "output_norm.weight")?));
        let (mut embd_raw, embd_q4fwb) = match map.remove("token_embd.weight") {
            Some(JobOut::Embd { raw, q4fwb }) => (raw, Some(q4fwb)),
            _ => (Vec::new(), None),
        };
        if embd_raw.is_empty() {
            return Err("token_embd raw payload missing".into());
        }
        let lm_packed = if has_output_w {
            let ob = take_q4_bytes(&mut map, "output.weight")?;
            repack_q4_fwb_warp(&ob, vocab, h as usize)
        } else {
            let bytes = embd_q4fwb.ok_or("token_embd Q4_FWB payload missing")?;
            repack_q4_fwb_warp(&bytes, vocab, h as usize)
        };
        blobs.push(("lm_head".into(), lm_packed));
        embd_is_tied = !has_output_w;
        if matches!(embd_dtype, GgmlType::Q4K) {
            blobs.push(("token_embd.weight".into(), std::mem::take(&mut embd_raw)));
        }

        let elem_per_blk = match embd_dtype {
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8K => 256,
            GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q8_1 => 32,
            _ => 1,
        };
        let embd_row_bytes = ((embd_cols / elem_per_blk) * quant_block_bytes(&embd_dtype)) as u32;
        let (toc, total_slab_bytes) = crate::loader::build_slab_toc(&blobs);
        let header = crate::loader::SlabHeader {
            fwb_sig,
            config: cfg,
            vocab: vocab as u32,
            eos_id,
            embd_dtype_u32: embd_dtype.as_u32(),
            embd_cols: embd_cols as u32,
            embd_row_bytes,
            gemv_packed: true,
            shexp_inter: shexp_inter_eff as u32,
            layer_specs,
            total_slab_bytes,
            embd_raw_len: embd_raw.len() as u64,
            toc,
        };

        if !no_cache {
            // Preferred: embed the slab into the .fwb itself (single-file model),
            // then remove legacy sidecar caches. Fall back to .fwbc3 sidecar.
            match crate::loader::upgrade_fwb_with_slab(path, &header, &embd_raw, &blobs) {
                Ok(()) => {
                    crate::loader::cleanup_sidecar_caches(path);
                    println!("Embedded FWC3 slab into {}", path.display());
                }
                Err(e) => {
                    eprintln!("warning: .fwb slab embed failed ({e}), writing .fwbc3 sidecar");
                    if let Err(e2) = crate::loader::write_fwbc3(&fwbc3_path, &header, &embd_raw, &blobs) {
                        eprintln!("warning: .fwbc3 cache write failed: {e2}");
                    }
                }
            }
        }
        loaded = Some(crate::loader::upload_blobs_to_slab(ctx, header, embd_raw, &blobs)?);
    }

    let mut loaded = loaded.ok_or("slab loader did not produce LoadedSlab")?;
    let mut cfg = loaded.header.config;
    cfg.max_seq = max_seq;
    let vocab = loaded.header.vocab as usize;
    let eos_id = loaded.header.eos_id;
    let embd_dtype = loaded.header.embd_dtype();
    let embd_cols = loaded.header.embd_cols as usize;
    let gemv_packed = loaded.header.gemv_packed;
    let shexp_inter_eff = loaded.header.shexp_inter;
    let layer_specs = loaded.header.layer_specs.clone();
    let embd_raw = std::mem::take(&mut loaded.embd_raw);

    // Q8_0 KV cache: opt-in only (FIREWEB_KV_Q8=1) so default runs match
    // what a stock user gets elsewhere (f16 KV). ~34B per 32 elems vs 64B.
    let kv_is_q8 = std::env::var_os("FIREWEB_KV_Q8").is_some()
        && attn_group_eligible(&cfg)
        && layer_specs
            .iter()
            .all(|s| s.is_kda || s.is_mla || (s.has_q_norm && s.has_k_norm));

    let n_layers = cfg.n_layers;
    let h = cfg.hidden_dim;
    let inter = cfg.intermediate_dim as usize;
    let n_heads = cfg.n_q_heads;
    let n_kv = cfg.n_kv_heads;
    let head_dim = cfg.head_dim as usize;
    let moe_inter = cfg.moe_inter;
    let n_experts = cfg.n_experts;
    let mla_q_lora = cfg.mla_q_lora;
    let mla_kv_lora = cfg.mla_kv_lora;
    let mla_qk_nope = cfg.mla_qk_nope;
    let mla_rope_dim = cfg.mla_rope_dim;
    let mla_v_dim = cfg.mla_v_dim;
    let q_dim = n_heads as usize * head_dim;
    let kv_dim = n_kv as usize * head_dim;
    let kv_elems = |ms: u32| n_kv as usize * ms as usize * head_dim;

    // Bump-allocate all model scratch/weight buffers from a few large chunks
    // instead of ~40 individual cuMemAlloc_v2 calls (faster load, less VRAM
    // fragmentation). Views are non-owning; the arena owns the chunks.
    let mut arena = DeviceArena::new(ctx, 32 << 20);
    // Single shared 4-byte dummy buffer for all unused layer slots.
    let dummy = ctx.alloc_bytes(4)?;
    let mut has_hybrid = false;
    let mut layers = Vec::with_capacity(n_layers);
    for (l, spec) in layer_specs.iter().enumerate() {
        let p = format!("blk.{l}.");
        let (kda, mla, wqkv, wo, k_cache, v_cache) = if spec.is_kda {
            has_hybrid = true;
            let conv_st_q = arena.alloc_f32(q_dim * 3)?;
            let conv_st_k = arena.alloc_f32(q_dim * 3)?;
            let conv_st_v = arena.alloc_f32(q_dim * 3)?;
            let ssm_state = arena.alloc_f32(n_heads as usize * head_dim * head_dim)?;
            let (w_qkvfg, w_beta, beta_fused) =
                if let Some(w_qkvfgb) = loaded.take_view(&format!("{p}kda_qkvfgb")) {
                    (w_qkvfgb, dummy.view(0, 4), true)
                } else {
                    (
                        loaded.take_view_req(&format!("{p}kda_qkvfg"))?,
                        loaded.take_view_req(&format!("{p}kda_beta"))?,
                        false,
                    )
                };
            let ssm_dt_bias = if spec.kda_has_dt_bias {
                loaded.take_view_req(&format!("{p}kda_dt"))?
            } else {
                dummy.view(0, 4)
            };
            let kda_gpu = KdaLayerGpu {
                w_qkvfg,
                w_beta,
                beta_fused,
                conv_w_q: loaded.take_view_req(&format!("{p}kda_conv_q"))?,
                conv_w_k: loaded.take_view_req(&format!("{p}kda_conv_k"))?,
                conv_w_v: loaded.take_view_req(&format!("{p}kda_conv_v"))?,
                conv_st_q,
                conv_st_k,
                conv_st_v,
                ssm_a: loaded.take_view_req(&format!("{p}kda_a"))?,
                ssm_dt_bias,
                ssm_norm: loaded.take_view_req(&format!("{p}kda_norm"))?,
                ssm_state,
            };
            let wo_b = loaded.take_view_req(&format!("{p}wo"))?;
            (Some(kda_gpu), None, None, wo_b, dummy.view(0, 4), dummy.view(0, 4))
        } else if spec.is_mla {
            has_hybrid = true;
            let mla_kc_dim = (mla_kv_lora + mla_rope_dim) as usize;
            let k_cache = arena.alloc_bytes(max_seq as usize * mla_kc_dim * 2)?;
            let w_kb = loaded.take_view_req(&format!("{p}mla_kb"))?;
            let w_vb = loaded.take_view_req(&format!("{p}mla_vb"))?;
            let kb_elems = n_heads as usize * mla_kv_lora as usize * mla_qk_nope as usize;
            let vb_elems = n_heads as usize * mla_v_dim as usize * mla_kv_lora as usize;
            let kb_is_f16 = w_kb.bytes == kb_elems * 2;
            let vb_is_f16 = w_vb.bytes == vb_elems * 2;
            // Prefer the fused w_qa|w_kv_a|w_gate blob (single input GEMV);
            // fall back to the three separate blobs on older caches.
            let qka = loaded.take_view(&format!("{p}mla_qka"));
            let (w_qa, w_kv_a, w_gate, qka_packed) = if let Some(qka) = qka {
                // pair-packed group stride: n_pairs = ceil(n_super/2) slots of 1152B
                let gs = (h as usize / 256).div_ceil(2) * 1152;
                let qa_rows = mla_q_lora as usize;
                let kva_rows = mla_kc_dim;
                let qa_sec = qa_rows / 4 * gs;
                let kva_sec = kva_rows / 4 * gs;
                let w_qa = qka.view(0, qa_sec);
                let w_kv_a = qka.view(qa_sec, kva_sec);
                let w_gate = if spec.mla_has_gate {
                    let g_rows = n_heads as usize;
                    Some(qka.view(qa_sec + kva_sec, g_rows.div_ceil(4) * gs))
                } else {
                    None
                };
                (w_qa, w_kv_a, w_gate, true)
            } else {
                let w_gate = if spec.mla_has_gate {
                    Some(loaded.take_view_req(&format!("{p}mla_gate"))?)
                } else {
                    None
                };
                (
                    loaded.take_view_req(&format!("{p}mla_qa"))?,
                    loaded.take_view_req(&format!("{p}mla_kva"))?,
                    w_gate,
                    false,
                )
            };
            let mla_gpu = MlaLayerGpu {
                w_qa,
                q_a_norm: loaded.take_view_req(&format!("{p}mla_qa_norm"))?,
                w_qb: loaded.take_view_req(&format!("{p}mla_qb"))?,
                w_kv_a,
                kv_a_norm: loaded.take_view_req(&format!("{p}mla_kva_norm"))?,
                w_kb,
                w_vb,
                kb_is_f16,
                vb_is_f16,
                w_gate,
                qka_packed,
            };
            let wo_b = loaded.take_view_req(&format!("{p}wo"))?;
            (None, Some(mla_gpu), None, wo_b, k_cache, dummy.view(0, 4))
        } else {
            // Q8_0 cache: 34 bytes per 32 elems (2B scale + 32 x s8); f16: 64B.
            let kv_bytes = if kv_is_q8 {
                kv_elems(max_seq) / 32 * 34
            } else {
                kv_elems(max_seq) * 2
            };
            let k_cache = arena.alloc_bytes(kv_bytes)?;
            let v_cache = arena.alloc_bytes(kv_bytes)?;
            let qkv = loaded.take_view_req(&format!("{p}wqkv"))?;
            let wo_b = loaded.take_view_req(&format!("{p}wo"))?;
            (None, None, Some(qkv), wo_b, k_cache, v_cache)
        };

        let (w_gate, w_up, w_down, w_router, wgu, moe) = if spec.is_moe {
            let r_w = loaded.take_view_req(&format!("{p}w_router"))?;
            let router_is_f16 = r_w.bytes == (n_experts as usize * h as usize) * 2;
            let exp_bias = if spec.has_exp_bias {
                Some(loaded.take_view_req(&format!("{p}exp_bias"))?)
            } else {
                None
            };
            let shexp_gu = loaded.take_view(&format!("{p}shexp_gu"));
            let shexp_down = loaded.take_view(&format!("{p}shexp_down"));
            let shexp_batched = spec.has_shexp && shexp_gu.is_none();
            let w_gu_exps = loaded.take_view_req(&format!("{p}w_gu_exps"))?;
            let w_down_exps = loaded.take_view_req(&format!("{p}w_down_exps"))?;
            let ne = n_experts.max(1) as usize + if shexp_batched { 1 } else { 0 };
            let exp_gu_stride = w_gu_exps.bytes / ne;
            let exp_down_stride = w_down_exps.bytes / ne;
            let moe_gpu = MoeLayerGpu {
                w_router: r_w,
                router_is_f16,
                exp_bias,
                w_gu_exps,
                w_down_exps,
                exp_gu_stride,
                exp_down_stride,
                shexp_gu,
                shexp_down,
                shexp_inter: if spec.shexp_inter > 0 { spec.shexp_inter } else { shexp_inter_eff },
                shexp_batched,
            };
            (
                vec![dummy.view(0, 4)],
                vec![dummy.view(0, 4)],
                vec![dummy.view(0, 4)],
                None,
                None,
                Some(moe_gpu),
            )
        } else {
            let wgu_b = loaded.take_view_req(&format!("{p}wgu"))?;
            let d_buf = loaded.take_view_req(&format!("{p}wdown"))?;
            (
                vec![dummy.view(0, 4)],
                vec![dummy.view(0, 4)],
                vec![d_buf],
                None,
                Some(wgu_b),
                None,
            )
        };
        layers.push(TransformerLayerGpu {
            attn_norm_w: loaded.take_view_req(&format!("{p}attn_norm"))?,
            ffn_norm_w: loaded.take_view_req(&format!("{p}ffn_norm"))?,
            wq: dummy.view(0, 4),
            wk: dummy.view(0, 4),
            wv: dummy.view(0, 4),
            wo,
            k_cache,
            v_cache,
            w_gate,
            w_up,
            w_down,
            w_router,
            q_norm_w: if spec.has_q_norm {
                Some(loaded.take_view_req(&format!("{p}q_norm"))?)
            } else {
                None
            },
            k_norm_w: if spec.has_k_norm {
                Some(loaded.take_view_req(&format!("{p}k_norm"))?)
            } else {
                None
            },
            wqkv,
            wgu,
            kda,
            mla,
            moe,
        });
    }

    let output_norm_w = loaded.take_view_req("output_norm")?;
    let lm_head = loaded.take_view_req("lm_head")?;
    let embd_dev = if let Some(edev) = loaded.take_view("token_embd.weight") {
        Some(edev)
    } else if matches!(embd_dtype, GgmlType::Q4K) && !embd_raw.is_empty() {
        Some(ctx.upload_bytes(&embd_raw)?)
    } else {
        None
    };
    // UVA host-mapped embedding table extracted from the slab at load time
    // (untied-embd models like Ling): device kernels read it through dev_ptr.
    let embd_host_dev = loaded.embd_host.take();
    let slab = loaded.slab;

    let x = arena.alloc_f32(h as usize)?;
    let xb = arena.alloc_f32(h as usize)?;
    let qkv_buf = arena.alloc_f32(q_dim + 2 * kv_dim)?;
    let q = qkv_buf.view(0, q_dim * 4);
    let k = qkv_buf.view(q_dim * 4, kv_dim * 4);
    let v = qkv_buf.view((q_dim + kv_dim) * 4, kv_dim * 4);
    let attn_out = arena.alloc_f32(q_dim.max(n_heads as usize * mla_v_dim.max(1) as usize))?;
    let gu_max = inter.max(moe_inter as usize).max(shexp_inter_eff as usize);
    let moe_slots = cfg.top_k.max(1) as usize + 1;
    let moe_gu_elems = moe_slots * 2 * (moe_inter.max(inter as u32) as usize);
    let gu_buf = arena.alloc_f32((2 * gu_max).max(moe_gu_elems))?;
    let gate = gu_buf.view(0, gu_buf.bytes);
    let up = gu_buf.view(gu_max * 4, gu_max * 4);
    let ffn_out = arena.alloc_f32(h as usize)?;
    let expert_tmp = arena.alloc_f32(moe_slots * (h as usize))?;
    let router_logits = arena.alloc_f32(cfg.n_experts.max(1) as usize)?;
    let expert_indices = arena.alloc_f32(moe_slots)?;
    let expert_weights = arena.alloc_f32(moe_slots)?;
    let qx_xb_elems = (h as usize)
        .max(q_dim)
        .max(n_heads as usize * mla_v_dim.max(1) as usize)
        .max(inter)
        .max(mla_q_lora as usize)
        .max(256);
    let qx_xb = arena.alloc_bytes(qx_xb_elems.div_ceil(256) * 512)?;
    let qx_moe = if cfg.n_experts > 0 {
        let m_eff = (moe_inter as usize).max(inter).max(256);
        arena.alloc_bytes(moe_slots * (m_eff.div_ceil(256) * 512) * 2)?
    } else {
        arena.alloc_bytes(4)?
    };
    let use_dp4a = std::env::var_os("FIREWEB_DP4A").is_some()
        && (ctx.info.cc_major > 6 || (ctx.info.cc_major == 6 && ctx.info.cc_minor >= 1));
    let hybrid = if has_hybrid {
        let kc_dim = (mla_kv_lora + mla_rope_dim).max(1) as usize;
        let q_tot = (mla_qk_nope + mla_rope_dim).max(1) as usize;
        // mla_qa/kva/gate share ONE allocation so the fused w_qa|w_kv_a|
        // w_gate input GEMV can write all three outputs in a single launch
        // (row slices at q_lora / q_lora+kc_dim offsets).
        let mla_qa_len = mla_q_lora.max(1) as usize;
        let mla_kva_len = kc_dim;
        let mla_gate_len = n_heads.max(1) as usize;
        let qka_buf = arena.alloc_f32(mla_qa_len + mla_kva_len + mla_gate_len)?;
        let mla_kva_v = qka_buf.view(mla_qa_len * 4, mla_kva_len * 4);
        let mla_gate_v = qka_buf.view((mla_qa_len + mla_kva_len) * 4, mla_gate_len * 4);
        Some(HybridScratch {
            kda_qkvfg: arena.alloc_f32(5 * q_dim + (n_heads as usize).max(16))?,
            kda_cq: arena.alloc_f32(q_dim)?,
            kda_ck: arena.alloc_f32(q_dim)?,
            kda_cv: arena.alloc_f32(q_dim)?,
            kda_beta: arena.alloc_f32(n_heads as usize)?,
            mla_qa: qka_buf,
            mla_qb: arena.alloc_f32(n_heads as usize * q_tot)?,
            mla_kva: mla_kva_v,
            mla_q_abs: arena.alloc_f32(n_heads as usize * kc_dim)?,
            mla_c: arena.alloc_f32(n_heads as usize * mla_kv_lora.max(1) as usize)?,
            mla_gate: mla_gate_v,
            mla_attn_part: arena.alloc_f32(
                n_heads as usize
                    * MLA_ATTN_SPLITS_MAX as usize
                    * (mla_kv_lora.max(1) as usize + 2),
            )?,
        })
    } else {
        None
    };
    let logits = arena.alloc_f32(vocab)?;
    let tok_dev = arena.alloc_bytes(8)?;
    let tok_pin = ctx.alloc_pinned(8)?;
    let counts_dev = arena.alloc_bytes(vocab * 4)?;
    let ban_dev = arena.alloc_bytes(20)?;
    let mut ban_pin = ctx.alloc_pinned(20)?;
    {
        let s = ban_pin.as_mut_slice();
        s[0..4].copy_from_slice(&0u32.to_le_bytes());
        for k in 1..5 {
            s[k * 4..k * 4 + 4].copy_from_slice(&0xffffffffu32.to_le_bytes());
        }
    }
    let attn_part = arena.alloc_f32(attn_part_elems(&cfg))?;
    attn_part.zero()?;
    let iop = arena.alloc_bytes(8)?;
    let iop_pinned = ctx.alloc_pinned(8)?;

    let engine = TransformerEngine {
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
        qx_xb,
        qx_moe,
        attn_part,
        iop,
        iop_pinned,
        qkv_buf: Some(qkv_buf),
        gu_buf: Some(gu_buf),
        gemv_packed,
        use_dp4a,
        kv_is_q8,
        hybrid,
    };

    println!("Model resident on GPU in {:.2}s", t0.elapsed().as_secs_f64());
    eprintln!(
        "[diag] gemv_packed={} kv_is_q8={} use_dp4a={} hybrid={} n_layers={} h={} inter={}",
        engine.gemv_packed,
        engine.kv_is_q8,
        engine.use_dp4a,
        engine.hybrid.is_some(),
        engine.cfg.n_layers,
        engine.cfg.hidden_dim,
        engine.cfg.intermediate_dim
    );
    {
        let c = &engine.cfg;
        let nkda = engine.layers.iter().filter(|l| l.kda.is_some()).count();
        let nmla = engine.layers.iter().filter(|l| l.mla.is_some()).count();
        let nmoe = engine.layers.iter().filter(|l| l.moe.is_some()).count();
        eprintln!(
            "[diag2] n_experts={} top_k={} moe_inter={} n_q_heads={} head_dim={} q_lora={} kv_lora={} qk_nope={} rope_d={} v_d={} kda={} mla={} moe={}",
            c.n_experts, c.top_k, c.moe_inter, c.n_q_heads, c.head_dim,
            c.mla_q_lora, c.mla_kv_lora, c.mla_qk_nope, c.mla_rope_dim, c.mla_v_dim,
            nkda, nmla, nmoe
        );
    }
    // Batched-prefill scratch (BMAX=16 tokens). Allocated unconditionally —
    // only ~2 MiB — and used by generate_prefixed when the model is eligible.
    let pb = {
        let bmax = 16usize;
        let h = engine.cfg.hidden_dim as usize;
        let q_dim = (engine.cfg.n_q_heads * engine.cfg.head_dim) as usize;
        let kv_dim = (engine.cfg.n_kv_heads * engine.cfg.head_dim) as usize;
        let inter = engine.cfg.intermediate_dim as usize;
        let qx_cols = h.max(q_dim).max(inter).max(256);
        let qx_bpt = qx_cols.div_ceil(256) * 512; // bytes per token
        let pb = PrefillScratch {
            bmax,
            x: ctx.alloc_f32(bmax * h)?,
            xb: ctx.alloc_f32(bmax * h)?,
            qkv: ctx.alloc_f32(bmax * (q_dim + 2 * kv_dim))?,
            attn: ctx.alloc_f32(bmax * q_dim)?,
            gu: ctx.alloc_f32(bmax * 2 * inter)?,
            iop_arr: ctx.alloc_bytes(bmax * 8)?,
            qx: ctx.alloc_bytes(bmax * qx_bpt)?,
        };
        // Zero x/xb once so padded tail tokens never see NaN/garbage activations.
        pb.x.zero()?;
        pb.xb.zero()?;
        pb.gu.zero()?;
        Some(pb)
    };
    let stream = ctx.create_stream()?;
    let ev_a = ctx.create_event()?;
    let ev_b = ctx.create_event()?;
    Ok(Runner {
        stream,
        ev_a,
        ev_b,
        graph_cache: RefCell::new(GraphCache::new()),
        cuda_ctx: ctx,
        engine,
        lm_head,
        pb,
        output_norm_w,
        logits,
        tok_dev,
        tok_pin,
        embd_dev,
        embd_host_dev,
        embd_is_tied,
        counts_dev: Some(counts_dev),
        ban_dev,
        ban_pin,
        vocab,
        eos_id,
        embd_raw,
        embd_dtype,
        embd_cols,
        _dummy: dummy,
        _slab: Some(slab),
        _arena: arena,
    })
}

impl<'a> Runner<'a> {
    /// Embed one token id into `engine.x` (dequantize row on CPU, upload f32).
    pub fn embed(&self, token_id: u32) -> Result<(), String> {
        if self.embd_raw.is_empty() {
            return Err("CPU embd_raw unavailable for slab-resident Q4K embeddings; use embed_on_stream".into());
        }
        let row = dequant_row(&self.embd_raw, &self.embd_dtype, self.embd_cols, token_id as usize)?;
        self.engine.x.upload_f32_into(&row)
    }

    /// Device-accessible pointer to the token-embedding table: device slab
    /// view, uploaded copy, or UVA host-mapped buffer — whichever is active.
    fn embd_ptr(&self) -> Option<u64> {
        if let Some(ref e) = self.embd_dev {
            Some(e.ptr)
        } else {
            self.embd_host_dev.as_ref().map(|p| p.dev_ptr)
        }
    }

    /// Capture one `graph_batch`-step ping-pong decode CUDA graph into `dec.slots[slot_idx]`.
    #[allow(clippy::too_many_arguments)]
    fn capture_ping_slot(
        &self,
        kernels: &Kernels<'_>,
        dec: &mut DecodeGraphSet<'a>,
        slot_idx: usize,
        capture_pos: u32,
        splits_bucket: u32,
        graph_batch: usize,
        eff_pen: f32,
    ) -> Result<Option<usize>, String> {
        let edev_ptr = match self.embd_ptr() {
            Some(p) if dec.ngram_zero && graph_batch > 0 => p,
            _ => return Ok(None),
        };
        if let Some(idx) = dec.slots[slot_idx]
            .graphs_n
            .iter()
            .position(|(s, _)| *s == splits_bucket)
        {
            return Ok(Some(idx));
        }
        let ring_bytes = graph_batch * 4;
        if dec.slots[slot_idx].ring_dev.is_none() {
            dec.slots[slot_idx].ring_dev = Some(self.cuda_ctx.alloc_bytes(ring_bytes)?);
        }
        if dec.slots[slot_idx].ring_pin.is_none() {
            dec.slots[slot_idx].ring_pin = Some(self.cuda_ctx.alloc_pinned(ring_bytes)?);
        }
        if dec.tok_out.is_none() {
            dec.tok_out = Some(self.cuda_ctx.alloc_bytes(8)?);
        }
        let tok_out_ptr = dec.tok_out.as_ref().unwrap().ptr;
        let ring_dev = dec.slots[slot_idx].ring_dev.as_ref().unwrap();
        let ring_ptr = ring_dev.ptr;
        let ring_pin = dec.slots[slot_idx].ring_pin.as_ref().unwrap();
        let h = self.engine.cfg.hidden_dim;
        let rep_pen_on = (eff_pen - 1.0).abs() > 1e-6;
        let stream = &self.stream;
        let exec = (|| -> Result<CudaGraphExec<'_>, String> {
            stream.begin_capture()?;
            for step_i in 0..graph_batch as u32 {
                kernels.embed_q4_k(stream, self.engine.x.ptr, edev_ptr, self.tok_dev.ptr, h)?;
                self.engine
                    .forward_token_no_iop(kernels, stream, capture_pos + graph_batch as u32)?;
                self.output_norm_lm_head(kernels, stream, self.engine.x.ptr, h)?;
                kernels.argmax(
                    stream,
                    tok_out_ptr,
                    self.logits.ptr,
                    self.counts_dev.as_ref().unwrap().ptr,
                    self.ban_dev.ptr,
                    self.vocab as u32,
                    eff_pen,
                )?;
                // rep-penalty count bump is fused into the epilogue
                // (counts=0 disables it) — one less graph node per step.
                kernels.tok_step_epilogue(
                    stream,
                    tok_out_ptr,
                    self.tok_dev.ptr,
                    ring_ptr,
                    step_i,
                    self.engine.iop.ptr,
                    if rep_pen_on {
                        self.counts_dev.as_ref().unwrap().ptr
                    } else {
                        0
                    },
                )?;
            }
            ring_dev.download_async_into_pinned(ring_pin, ring_bytes, stream)?;
            stream.end_capture()
        })();
        if let Ok(exec) = exec {
            dec.slots[slot_idx].graphs_n.push((splits_bucket, exec));
            Ok(Some(dec.slots[slot_idx].graphs_n.len() - 1))
        } else {
            Ok(None)
        }
    }

    /// Pre-capture decode ping-pong graphs and prefill chunk graphs across all
    /// reachable `attention_splits` buckets so short replies and long-context
    /// bucket crossings incur zero mid-generation capture stalls.
    pub fn warmup_graphs(&self, kernels: &Kernels<'_>) -> Result<(), String> {
        if std::env::var_os("FIREWEB_NO_GRAPH").is_some() || self.embd_ptr().is_none() {
            return Ok(());
        }
        let max_seq = self.engine.cfg.max_seq.max(1);
        let is_hybrid = self.engine.hybrid.is_some();
        let mut buckets: Vec<(u32, u32)> = Vec::new();
        if is_hybrid {
            buckets.push((0, 16.min(max_seq)));
        } else {
            for &probe in &[16u32, 656u32, 2576u32] {
                if probe <= max_seq || buckets.is_empty() {
                    let pos = probe.min(max_seq.saturating_sub(1));
                    let sp = attention_splits(probe.min(max_seq));
                    if !buckets.iter().any(|(s, _)| *s == sp) {
                        buckets.push((sp, pos));
                    }
                }
            }
        }

        let graph_batch: usize = std::env::var("FIREWEB_GRAPH_BATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let mut gc = self.graph_cache.borrow_mut();
        if graph_batch > 0 {
            for &rep_pen in &[1.0f32, 1.06f32] {
                let dec = gc.decode_set(rep_pen.to_bits(), graph_batch, true);
                for &(sp, pos) in &buckets {
                    let _ = self.capture_ping_slot(kernels, dec, 0, pos, sp, graph_batch, rep_pen)?;
                    let _ = self.capture_ping_slot(kernels, dec, 1, pos, sp, graph_batch, rep_pen)?;
                }
            }
        }

        let cap = (max_seq as usize).max(4096);
        if gc.toks_cap < cap {
            gc.toks_dev = Some(self.cuda_ctx.alloc_bytes(cap * 4)?);
            gc.toks_pin = Some(self.cuda_ctx.alloc_pinned(cap * 4)?);
            gc.toks_cap = cap;
        }
        if self.prefill_batch_eligible() && std::env::var_os("FIREWEB_NO_PREFILL_GRAPH").is_none() {
            for &(_, pos) in &buckets {
                let pos_end = pos.max(8).min(max_seq);
                let _ = gc.chunk_graph(kernels, &self.stream, self, 8, 8, pos_end);
                let _ = gc.chunk_graph(kernels, &self.stream, self, 4, 4, pos_end);
            }
        }
        self.stream.sync()
    }

    /// Embed one token id into `engine.x`, using GPU `embed_q4_k` whenever a
    /// device-accessible embedding pointer exists (same condition the decode
    /// CUDA graph uses). The CPU `embd_raw` path is only a fallback for models
    /// with no device/UVA embedding table — it does a blocking HtoD copy plus
    /// a full-device sync per token, so it must not shadow the GPU path.
    fn embed_on_stream(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        token_id: u32,
    ) -> Result<(), String> {
        if let Some(eptr) = self.embd_ptr() {
            self.tok_pin.store_u64((!token_id) as u64);
            self.tok_dev.upload_async(&self.tok_pin, 8, stream)?;
            kernels.embed_q4_k(
                stream,
                self.engine.x.ptr,
                eptr,
                self.tok_dev.ptr,
                self.engine.cfg.hidden_dim,
            )
        } else if !self.embd_raw.is_empty() {
            self.embed(token_id)
        } else {
            Err("missing token embedding buffer".into())
        }
    }

    /// Whether this model can use the batched (chunked) prefill path:
    /// dense standard-GQA layers only, packed Q4_FWB weights, fused
    /// qk_rope_kv attention path, no hybrid/MoE, all GEMM cols %256==0.
    /// dp4a (FIREWEB_DP4A) is supported via quantize_q8_1 + the batched
    /// dp4a GEMM — per-token math is identical to the decode dp4a path.
    pub fn prefill_batch_eligible(&self) -> bool {
        let e = &self.engine;
        if self.pb.is_none() || !e.gemv_packed || e.hybrid.is_some() {
            return false;
        }
        let c = &e.cfg;
        let dims = [
            c.hidden_dim,
            c.intermediate_dim,
            c.n_q_heads * c.head_dim,
            c.n_kv_heads * c.head_dim,
            c.n_q_heads * c.head_dim + 2 * c.n_kv_heads * c.head_dim,
            2 * c.intermediate_dim,
        ];
        if !dims.iter().all(|&d| d > 0 && d % 256 == 0) {
            return false;
        }
        let fused_ok =
            (64..=512).contains(&c.head_dim) && c.head_dim % 64 == 0;
        e.layers.iter().all(|l| {
            l.kda.is_none()
                && l.mla.is_none()
                && l.moe.is_none()
                && l.w_router.is_none()
                && fused_ok
                && l.q_norm_w.is_some()
                && l.k_norm_w.is_some()
                && l.w_gate.len() == 1
                && l.w_up.len() == 1
                && l.w_down.len() == 1
        })
    }

    /// Fill pb.iop_arr[0..m] with (pos | seq_len<<32) entries for absolute KV
    /// positions pos_base..pos_base+m-1. Done by an on-device kernel so the
    /// values are stream-ordered — the host may already be enqueueing the next
    /// chunk's kernels while the GPU is still working through this one, so a
    /// pinned staging buffer would be overwritten before its async copy ran.
    fn prefill_iop_fill(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        pos_base: u32,
        m: usize,
    ) -> Result<(), String> {
        let pb = self.pb.as_ref().ok_or("missing prefill scratch")?;
        kernels.iop_fill_seq(stream, pb.iop_arr.ptr, pos_base, m as u32)
    }

    /// Run `m` prompt tokens (embedded rows 0..m of pb.x) through all layers.
    /// `mk` selects the GEMM kernel variant (>= m, one of 4/8/16). KV positions
    /// for the chunk must already be encoded in pb.iop_arr (see
    /// prefill_iop_fill): entry t carries pos/seq_len for token t, so every
    /// pos-dependent kernel (rope/kv-write/attention) is launched per token
    /// with its own iop pointer — no host iop re-upload per layer.
    /// Bit-identical to running the single-token path m times.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_chunk(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        m: usize,
        mk: u32,
        pos_end: u32,
    ) -> Result<(), String> {
        let e = &self.engine;
        let c = &e.cfg;
        let h = c.hidden_dim;
        let inter = c.intermediate_dim;
        let q_dim = c.n_q_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let s_qkv = q_dim + 2 * kv_dim;
        let pb = self.pb.as_ref().ok_or("missing prefill scratch")?;
        let mu = m as u32;
        let inv_sd = 1.0f32 / (c.head_dim as f32).sqrt();
        let splits = attention_splits(pos_end.max(1));
        let group = attn_group_eligible(c);
        let kvq8 = e.kv_is_q8;
        let dp4a = e.use_dp4a;
        // Q8_1 activation strides (bytes) for the dp4a prefill path: each
        // quantized col-count c occupies (c/256)*512 bytes per token.
        let qx_bpt = |cols: usize| ((cols / 256) * 512) as u64;
        for layer in &e.layers {
            // 1. attention RMSNorm over m rows
            kernels.rmsnorm_rows(
                stream, pb.xb.ptr, pb.x.ptr, layer.attn_norm_w.ptr, h, c.rms_eps, mu, h, h,
            )?;
            // 2. QKV projection (fused wqkv or separate wq/wk/wv into qkv sections)
            if dp4a {
                kernels.quantize_q8_1(
                    stream, pb.qx.ptr, pb.xb.ptr, h, mu, qx_bpt(h as usize), (h * 4) as u64,
                )?;
                if let Some(ref w) = layer.wqkv {
                    kernels.gemv_q4_fwb_mrp_dp4a_batch(
                        stream, pb.qkv.ptr, w.ptr, pb.qx.ptr, s_qkv, h, 0, mu,
                        (s_qkv * 4) as u64, qx_bpt(h as usize), 0,
                    )?;
                } else {
                    kernels.gemv_q4_fwb_mrp_dp4a_batch(
                        stream, pb.qkv.ptr, layer.wq.ptr, pb.qx.ptr, q_dim, h, 0, mu,
                        (s_qkv * 4) as u64, qx_bpt(h as usize), 0,
                    )?;
                    kernels.gemv_q4_fwb_mrp_dp4a_batch(
                        stream, pb.qkv.ptr + (q_dim as u64) * 4, layer.wk.ptr, pb.qx.ptr,
                        kv_dim, h, 0, mu, (s_qkv * 4) as u64, qx_bpt(h as usize), 0,
                    )?;
                    kernels.gemv_q4_fwb_mrp_dp4a_batch(
                        stream, pb.qkv.ptr + ((q_dim + kv_dim) as u64) * 4, layer.wv.ptr,
                        pb.qx.ptr, kv_dim, h, 0, mu, (s_qkv * 4) as u64, qx_bpt(h as usize), 0,
                    )?;
                }
            } else if let Some(ref w) = layer.wqkv {
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.qkv.ptr, w.ptr, pb.xb.ptr, s_qkv, h, 0, mu,
                    s_qkv as u64, h as u64, 0,
                )?;
            } else {
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.qkv.ptr, layer.wq.ptr, pb.xb.ptr, q_dim, h, 0, mu,
                    s_qkv as u64, h as u64, 0,
                )?;
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.qkv.ptr + (q_dim as u64) * 4, layer.wk.ptr, pb.xb.ptr,
                    kv_dim, h, 0, mu, s_qkv as u64, h as u64, 0,
                )?;
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.qkv.ptr + ((q_dim + kv_dim) as u64) * 4, layer.wv.ptr,
                    pb.xb.ptr, kv_dim, h, 0, mu, s_qkv as u64, h as u64, 0,
                )?;
            }
            // 3. QK-norm + RoPE + KV write (batched in FP16 mode), then causal attention.
            //    iop_arr[t] already encodes pos=pos_base+t, seq_len=pos+1.
            let qw = layer.q_norm_w.as_ref().unwrap().ptr;
            let kw = layer.k_norm_w.as_ref().unwrap().ptr;
            if !kvq8 {
                kernels.qk_rope_kv_batch(
                    stream, pb.qkv.ptr, qw, kw, layer.k_cache.ptr, layer.v_cache.ptr,
                    pb.iop_arr.ptr, c.n_q_heads, c.n_kv_heads, c.head_dim, c.max_seq,
                    c.rope_theta, c.rms_eps, mu,
                )?;
            }
            for t in 0..m {
                let iop = pb.iop_arr.ptr + (t as u64) * 8;
                let qb = pb.qkv.ptr + (t as u64) * (s_qkv as u64) * 4;
                if kvq8 {
                    let kb = qb + (q_dim as u64) * 4;
                    let vb = qb + ((q_dim + kv_dim) as u64) * 4;
                    kernels.qk_rope_kv_q8(
                        stream, qb, kb, vb, qw, kw, layer.k_cache.ptr, layer.v_cache.ptr,
                        iop, c.n_q_heads, c.n_kv_heads, c.head_dim, c.max_seq,
                        c.rope_theta, c.rms_eps,
                    )?;
                }
                let ao = pb.attn.ptr + (t as u64) * (q_dim as u64) * 4;
                if group {
                    if kvq8 {
                        kernels.gqa_attn_gqa_q8(
                            stream, qb, layer.k_cache.ptr, layer.v_cache.ptr,
                            e.attn_part.ptr, c.n_q_heads, c.n_kv_heads, c.head_dim,
                            c.max_seq, iop, splits, inv_sd,
                        )?;
                        kernels.gqa_merge(
                            stream, ao, e.attn_part.ptr, c.n_q_heads, c.n_kv_heads,
                            c.head_dim, splits,
                        )?;
                    } else {
                        let cnt_ptr = e.attn_part.ptr + attn_cnt_offset_bytes(c);
                        kernels.gqa_attn_merged(
                            stream, ao, qb, layer.k_cache.ptr, layer.v_cache.ptr,
                            e.attn_part.ptr, cnt_ptr, c.n_q_heads, c.n_kv_heads, c.head_dim,
                            c.max_seq, iop, splits, inv_sd,
                        )?;
                    }
                } else {
                    if c.head_dim > 256 {
                        return Err(format!(
                            "head_dim {} exceeds gqa_attention_f16 limit (256)",
                            c.head_dim
                        ));
                    }
                    kernels.gqa_attention(
                        stream, ao, qb, layer.k_cache.ptr, layer.v_cache.ptr,
                        c.n_q_heads, c.n_kv_heads, c.head_dim, c.max_seq, iop, inv_sd,
                    )?;
                }
            }
            // 4. output projection + residual: x += wo . attn_out
            if dp4a {
                kernels.quantize_q8_1(
                    stream, pb.qx.ptr, pb.attn.ptr, q_dim, mu,
                    qx_bpt(q_dim as usize), (q_dim * 4) as u64,
                )?;
                kernels.gemv_q4_fwb_mrp_dp4a_batch(
                    stream, pb.x.ptr, layer.wo.ptr, pb.qx.ptr, h, q_dim, pb.x.ptr, mu,
                    (h * 4) as u64, qx_bpt(q_dim as usize), (h * 4) as u64,
                )?;
            } else {
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.x.ptr, layer.wo.ptr, pb.attn.ptr, h, q_dim, pb.x.ptr, mu,
                    h as u64, q_dim as u64, h as u64,
                )?;
            }
            // 5. FFN RMSNorm over m rows
            kernels.rmsnorm_rows(
                stream, pb.xb.ptr, pb.x.ptr, layer.ffn_norm_w.ptr, h, c.rms_eps, mu, h, h,
            )?;
            // 6. gate|up projection into pb.gu rows of stride 2*inter
            if dp4a {
                kernels.quantize_q8_1(
                    stream, pb.qx.ptr, pb.xb.ptr, h, mu, qx_bpt(h as usize), (h * 4) as u64,
                )?;
                if let Some(ref w) = layer.wgu {
                    kernels.gemv_q4_fwb_mrp_dp4a_batch(
                        stream, pb.gu.ptr, w.ptr, pb.qx.ptr, 2 * inter, h, 0, mu,
                        ((2 * inter) * 4) as u64, qx_bpt(h as usize), 0,
                    )?;
                } else {
                    kernels.gemv_q4_fwb_mrp_dp4a_batch(
                        stream, pb.gu.ptr, layer.w_gate[0].ptr, pb.qx.ptr, inter, h, 0, mu,
                        ((2 * inter) * 4) as u64, qx_bpt(h as usize), 0,
                    )?;
                    kernels.gemv_q4_fwb_mrp_dp4a_batch(
                        stream, pb.gu.ptr + (inter as u64) * 4, layer.w_up[0].ptr, pb.qx.ptr,
                        inter, h, 0, mu, ((2 * inter) * 4) as u64, qx_bpt(h as usize), 0,
                    )?;
                }
            } else if let Some(ref w) = layer.wgu {
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.gu.ptr, w.ptr, pb.xb.ptr, 2 * inter, h, 0, mu,
                    (2 * inter) as u64, h as u64, 0,
                )?;
            } else {
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.gu.ptr, layer.w_gate[0].ptr, pb.xb.ptr, inter, h, 0, mu,
                    (2 * inter) as u64, h as u64, 0,
                )?;
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.gu.ptr + (inter as u64) * 4, layer.w_up[0].ptr,
                    pb.xb.ptr, inter, h, 0, mu, (2 * inter) as u64, h as u64, 0,
                )?;
            }
            // 7. SwiGLU per token row (gate|up halves -> gate half)
            if dp4a {
                // Fused SwiGLU + Q8_1 quantize: qx = quantize(silu(g)*u)
                // — bit-identical to swiglu + quantize_q8_1 per token.
                kernels.quantize_q8_1_swiglu(
                    stream, pb.qx.ptr, pb.gu.ptr, inter, mu,
                    qx_bpt(inter as usize), ((2 * inter) * 4) as u64, (inter * 4) as u64,
                )?;
            } else {
                kernels.swiglu_batch(stream, pb.gu.ptr, inter, mu, 2 * inter)?;
            }
            // 8. down projection + residual: x += w_down . swiglu_out
            if dp4a {
                kernels.gemv_q4_fwb_mrp_dp4a_batch(
                    stream, pb.x.ptr, layer.w_down[0].ptr, pb.qx.ptr, h, inter,
                    pb.x.ptr, mu, (h * 4) as u64, qx_bpt(inter as usize), (h * 4) as u64,
                )?;
            } else {
                kernels.gemm_q4_fwb_mrp_batch(
                    stream, mk, pb.x.ptr, layer.w_down[0].ptr, pb.gu.ptr, h, inter,
                    pb.x.ptr, mu, h as u64, (2 * inter) as u64, h as u64,
                )?;
            }
        }
        Ok(())
    }

    fn lm_head_gemv(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        h: u32,
    ) -> Result<(), String> {
        if self.engine.gemv_packed && self.engine.use_dp4a && h % 256 == 0 {
            kernels.quantize_q8_1(
                stream,
                self.engine.qx_xb.ptr,
                self.engine.xb.ptr,
                h,
                1,
                0,
                0,
            )?;
            kernels.gemv_q4_fwb_mrp_dp4a(
                stream,
                self.logits.ptr,
                self.lm_head.ptr,
                self.engine.qx_xb.ptr,
                self.vocab as u32,
                h,
                0,
            )
        } else if self.engine.gemv_packed {
            kernels.gemv_q4_fwb_mrp(
                stream,
                self.logits.ptr,
                self.lm_head.ptr,
                self.engine.xb.ptr,
                self.vocab as u32,
                h,
                0,
            )
        } else {
            kernels.gemv_q4_fwb_mr(
                stream,
                self.logits.ptr,
                self.lm_head.ptr,
                self.engine.xb.ptr,
                self.vocab as u32,
                h,
            )
        }
    }

    fn output_norm_lm_head(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        x_in: u64,
        h: u32,
    ) -> Result<(), String> {
        kernels.rmsnorm(
            stream,
            self.engine.xb.ptr,
            x_in,
            self.output_norm_w.ptr,
            h,
            self.engine.cfg.rms_eps,
        )?;
        self.lm_head_gemv(kernels, stream, h)
    }

    /// Decode step for the token already embedded in `x` at KV position `pos`.
    /// Returns greedy-argmax next-token id (with repetition controls).
    pub fn step(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        pos: u32,
        penalty: f32,
        bans: &[u32],
    ) -> Result<u32, String> {
        self.engine.forward_token(kernels, stream, pos, pos + 1)?;
        let h = self.engine.cfg.hidden_dim;
        self.output_norm_lm_head(kernels, stream, self.engine.x.ptr, h)?;
        self.gpu_argmax(kernels, stream, penalty, bans)
    }

    /// Write the ban list into pinned staging (graph memcpy node picks it up).
    pub fn set_bans_pinned(&self, bans: &[u32]) {
        let nban = bans.len().min(4) as u32;
        self.ban_pin.store_u32(0, nban);
        for k in 0..4 {
            self.ban_pin.store_u32(1 + k, bans.get(k).copied().unwrap_or(0xffffffff));
        }
    }

    /// Zero tok_dev, run GPU argmax over logits (with penalty + bans), bump the
    /// winner's occurrence count, return the token id.
    pub fn gpu_argmax(
        &self,
        kernels: &Kernels<'_>,
        stream: &CudaStream<'_>,
        penalty: f32,
        bans: &[u32],
    ) -> Result<u32, String> {
        self.set_bans_pinned(bans);
        self.ban_dev.upload_async(&self.ban_pin, 20, stream)?;
        self.tok_dev.zero_async(stream)?;
        kernels.argmax(
            stream,
            self.tok_dev.ptr,
            self.logits.ptr,
            self.counts_dev.as_ref().unwrap().ptr,
            self.ban_dev.ptr,
            self.vocab as u32,
            penalty,
        )?;
        // counts[] is only read by argmax when penalty != 1.0; skip the bump.
        if (penalty - 1.0).abs() > 1e-6 {
            kernels.token_count_bump(stream, self.counts_dev.as_ref().unwrap().ptr, self.tok_dev.ptr)?;
        }
        self.tok_dev
            .download_async_into_pinned(&self.tok_pin, 8, stream)?;
        stream.sync()?;
        let packed = self.tok_pin.load_u64();
        // low 32 bits = 0xFFFFFFFF - idx  =>  idx = !low32
        let gpu_id = (!(packed as u32)) as u32;
        if debug_argmax() {
            let logits = self.logits.download_f32(self.vocab)?;
            let mut top: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            eprintln!("ARGMAX gpu={} top5={:?}", gpu_id, &top[..5]);
        }
        Ok(gpu_id)
    }
}

/// FIREWEB_DEBUG_ARGMAX is read on every non-graph decode step; cache it —
/// `env::var` walks the process environment (~µs each).
fn debug_argmax() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("FIREWEB_DEBUG_ARGMAX").is_ok())
}

/// Tokens that would complete an already-seen n-gram (no_repeat_ngram_size).
/// `context` = all token ids fed so far (prompt + generated). Returns up to 4
/// banned ids: for prefix P = last n-1 tokens, any token following an earlier
/// occurrence of P is banned.
fn ngram_bans(context: &[u32], ngram: usize) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    if ngram < 2 || context.len() < ngram {
        return out;
    }
    let n = ngram;
    let plen = n - 1;
    let prefix = &context[context.len() - plen..];
    let limit = context.len().saturating_sub(n);
    for i in 0..limit {
        if &context[i..i + plen] == prefix {
            let cand = context[i + plen];
            if !out.contains(&cand) {
                out.push(cand);
                if out.len() >= 4 {
                    break;
                }
            }
        }
    }
    out
}

/// Run prompt + greedy decode with repetition controls.
/// `rep_penalty` > 1.0 divides positive logits / multiplies negative logits of
/// already-generated tokens; `no_repeat_ngram` > 1 bans tokens that would
/// complete a seen n-gram. Returns generated token ids (excluding prompt).
pub fn generate(
    ctx: &CudaContext,
    kernels: &Kernels<'_>,
    runner: &Runner<'_>,
    prompt_ids: &[u32],
    max_new: usize,
    rep_penalty: f32,
    no_repeat_ngram: u32,
) -> Result<Vec<u32>, String> {
    generate_prefixed(
        ctx,
        kernels,
        runner,
        prompt_ids,
        0,
        max_new,
        rep_penalty,
        no_repeat_ngram,
    )
    .map(|(ids, _kv_len, _dt)| ids)
}

/// `generate` variant with prefix-KV reuse. The KV caches are positional
/// device buffers that are NOT cleared between calls on the same `Runner`
/// (only KDA conv/SSM state and rep-penalty counts are reset per call), so if
/// the first `skip` tokens of `prompt_ids` are already sitting at KV positions
/// 0..skip-1 from a previous call, prefill only processes `prompt_ids[skip..]`
/// starting at absolute position `skip`. RoPE/attention read `pos`/`seq_len`
/// from the iop buffer, so reused entries stay valid.
///
/// IMPORTANT: callers must pass `skip > 0` only for non-hybrid models. KDA
/// layers keep recurrent conv/SSM state that is zeroed at the top of every
/// call, so skipping prefill would leave that state inconsistent with the
/// reused KV. MLA latent caches are positional but are conservatively treated
/// the same (callers should gate on `engine.hybrid.is_none()`).
///
/// `hist`/ngram bans still see the FULL `prompt_ids`. Returns
/// `(generated_ids, kv_len, decode_secs)` where `kv_len` is the number of
/// leading KV positions guaranteed to hold `prompt_ids ++ generated[..]` in
/// order — it can be smaller than `prompt_ids.len() + generated.len()` when
/// the final sampled token was produced but never embedded (e.g. max_new
/// hit). `decode_secs` is wall time of the decode phase only (graph capture
/// + replay/direct loop), excluding prefill.
pub fn generate_prefixed<'a>(
    ctx: &CudaContext,
    kernels: &Kernels<'_>,
    runner: &Runner<'a>,
    prompt_ids: &[u32],
    skip: usize,
    max_new: usize,
    rep_penalty: f32,
    no_repeat_ngram: u32,
) -> Result<(Vec<u32>, u32, f64), String> {
    generate_prefixed_stream(
        ctx,
        kernels,
        runner,
        prompt_ids,
        skip,
        max_new,
        rep_penalty,
        no_repeat_ngram,
        |_| {},
    )
}

/// Streaming variant of `generate_prefixed`: invokes `on_tok(tid)` as each
/// generated token (excluding `eos_id`) commits, using double-buffered
/// pipelined CUDA graphs to overlap host work & streaming with GPU decode.
#[allow(clippy::too_many_arguments)]
pub fn generate_prefixed_stream<'a, F: FnMut(u32)>(
    ctx: &CudaContext,
    kernels: &Kernels<'_>,
    runner: &Runner<'a>,
    prompt_ids: &[u32],
    skip: usize,
    max_new: usize,
    rep_penalty: f32,
    no_repeat_ngram: u32,
    mut on_tok: F,
) -> Result<(Vec<u32>, u32, f64), String> {
    if skip > prompt_ids.len() {
        return Err(format!("prefix skip {skip} > prompt len {}", prompt_ids.len()));
    }
    // Keep at least the last prompt token in the prefill suffix: it is needed
    // to produce logits (pending) for the first decode step. Re-feeding it at
    // its own position rewrites identical KV, so this is always safe.
    let skip = skip.min(prompt_ids.len().saturating_sub(1));
    let stream = &runner.stream;
    let mut pos = skip as u32;
    let mut pending: Option<u32> = None;
    let ngram = no_repeat_ngram as usize;
    let mut hist: Vec<u32> = prompt_ids.to_vec();
    let rep_pen_on = (rep_penalty - 1.0).abs() > 1e-6;
    let eff_pen = if rep_pen_on { rep_penalty } else { 1.0f32 };
    if rep_pen_on {
        runner.counts_dev.as_ref().unwrap().zero_async(stream)?;
    }
    for layer in &runner.engine.layers {
        if let Some(ref kda) = layer.kda {
            kda.conv_st_q.zero_async(stream)?;
            kda.conv_st_k.zero_async(stream)?;
            kda.conv_st_v.zero_async(stream)?;
            kda.ssm_state.zero_async(stream)?;
        }
    }
    let _shexp_pins = if runner.engine.cfg.n_experts > 0 {
        let tk = runner.engine.cfg.top_k as usize;
        let p_idx = ctx.alloc_pinned(4)?;
        let p_wt = ctx.alloc_pinned(4)?;
        p_idx.store_u32(0, runner.engine.cfg.n_experts);
        p_wt.store_u32(0, 1.0f32.to_bits());
        runner
            .engine
            .expert_indices
            .view(tk * 4, 4)
            .upload_async(&p_idx, 4, stream)?;
        runner
            .engine
            .expert_weights
            .view(tk * 4, 4)
            .upload_async(&p_wt, 4, stream)?;
        Some((p_idx, p_wt))
    } else {
        None
    };

    // Tokens not covered by the reused KV prefix still need prefill.
    let suffix = &prompt_ids[skip..];
    if let Some(eptr) = runner.embd_ptr() {
        let h_dim = runner.engine.cfg.hidden_dim;
        let inv_bytes: Vec<u8> = prompt_ids.iter().flat_map(|&t| (!t).to_le_bytes()).collect();
        let nbytes = inv_bytes.len();
        let toks_ptr = {
            let mut gc = runner.graph_cache.borrow_mut();
            if gc.toks_cap < prompt_ids.len() {
                let cap = prompt_ids.len().max(4096);
                gc.toks_dev = Some(runner.cuda_ctx.alloc_bytes(cap * 4)?);
                gc.toks_pin = Some(runner.cuda_ctx.alloc_pinned(cap * 4)?);
                gc.toks_cap = cap;
            }
            gc.toks_pin
                .as_mut()
                .unwrap()
                .as_mut_slice()[..nbytes]
                .copy_from_slice(&inv_bytes);
            let dev = gc.toks_dev.as_ref().unwrap();
            dev.upload_async(gc.toks_pin.as_ref().unwrap(), nbytes, stream)?;
            dev.ptr
        };
        if runner.prefill_batch_eligible()
            && suffix.len() >= 4
            && std::env::var_os("FIREWEB_NO_BATCH_PREFILL").is_none()
        {
            // ---- Batched chunked prefill: M tokens through GEMM + ChunkGraph ----
            let pb = runner.pb.as_ref().unwrap();
            let h64 = h_dim as u64;
            let mut i = 0usize;
            let mut last_row = 0usize;
            let max_mk: usize = std::env::var("FIREWEB_PREFILL_M")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8)
                .min(16);
            let no_cgraph = std::env::var_os("FIREWEB_NO_PREFILL_GRAPH").is_some();
            while i < suffix.len() {
                let rem = suffix.len() - i;
                let want = if rem >= 16 {
                    16usize
                } else if rem >= 9 {
                    16
                } else if rem >= 8 {
                    8
                } else if rem >= 5 {
                    8
                } else {
                    4
                };
                let mk = if want <= max_mk {
                    want
                } else if max_mk >= 8 && rem >= 8 {
                    8
                } else {
                    4
                };
                let m = rem.min(mk as usize);
                if pos + m as u32 > runner.engine.cfg.max_seq {
                    return Err(format!(
                        "prefill chunk exceeds max_seq {} (pos {pos} + {m})",
                        runner.engine.cfg.max_seq
                    ));
                }
                for t in 0..m {
                    kernels.embed_q4_k(
                        stream,
                        pb.x.ptr + (t as u64) * h64 * 4,
                        eptr,
                        toks_ptr + ((pos as u64 + t as u64) * 4),
                        h_dim,
                    )?;
                }
                runner.prefill_iop_fill(kernels, stream, pos, m)?;
                let pos_end = pos + m as u32;
                let mut launched_cg = false;
                if !no_cgraph {
                    let mut gc = runner.graph_cache.borrow_mut();
                    if let Some(cg) = gc.chunk_graph(kernels, stream, runner, m, mk as u32, pos_end) {
                        cg.launch(stream)?;
                        launched_cg = true;
                    }
                }
                if !launched_cg {
                    runner.forward_prefill_chunk(kernels, stream, m, mk as u32, pos_end)?;
                }
                last_row = m - 1;
                pos = pos_end;
                i += m;
            }
            // Logits for the last prompt token -> first decode token (`pending`).
            let bans = ngram_bans(&hist, ngram);
            runner.output_norm_lm_head(kernels, stream, pb.x.ptr + (last_row as u64) * h64 * 4, h_dim)?;
            pending = Some(runner.gpu_argmax(kernels, stream, eff_pen, &bans)?);
        } else {
        runner.engine.set_iop(stream, pos, pos + 1)?;
        let no_pgraph = std::env::var_os("FIREWEB_NO_PREFILL_GRAPH").is_some();
        let mut gbatch: usize = std::env::var("FIREWEB_PREFILL_GRAPH_BATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(16);
        let graphable = suffix.len().saturating_sub(1);
        gbatch = gbatch.min(graphable);
        let mut i = 0usize;
        if gbatch > 0 && !no_pgraph {
            let mut gc = runner.graph_cache.borrow_mut();
            let mut bulk_ok = false;
            if let Some(g) = gc.prefill_graph(
                gbatch,
                kernels,
                stream,
                runner,
                eptr,
                h_dim,
                pos + gbatch as u32,
            ) {
                bulk_ok = true;
                while i + gbatch <= graphable {
                    g.launch(stream)?;
                    i += gbatch;
                    pos += gbatch as u32;
                }
            }
            let tail = graphable - i;
            if tail > 0 && (tail != gbatch || bulk_ok) {
                if let Some(gt) = gc.prefill_graph(
                    tail,
                    kernels,
                    stream,
                    runner,
                    eptr,
                    h_dim,
                    pos + tail as u32,
                ) {
                    gt.launch(stream)?;
                    i += tail;
                    pos += tail as u32;
                }
            }
        }
        for i in i..suffix.len() {
            kernels.embed_q4_k(
                stream,
                runner.engine.x.ptr,
                eptr,
                toks_ptr + (pos as u64) * 4,
                h_dim,
            )?;
            runner.engine.forward_token_no_iop(kernels, stream, pos + 1)?;
            if i + 1 == suffix.len() {
                let bans = ngram_bans(&hist, ngram);
                runner.output_norm_lm_head(kernels, stream, runner.engine.x.ptr, h_dim)?;
                pending = Some(runner.gpu_argmax(kernels, stream, eff_pen, &bans)?);
            } else {
                kernels.iop_step_bump(stream, runner.engine.iop.ptr)?;
            }
            pos += 1;
        }
        }
    } else {
        for (i, &tid) in suffix.iter().enumerate() {
            runner.embed(tid)?;
            if i + 1 == suffix.len() {
                let bans = ngram_bans(&hist, ngram);
                pending = Some(runner.step(kernels, stream, pos, eff_pen, &bans)?);
            } else {
                runner.engine.forward_token(kernels, stream, pos, pos + 1)?;
                stream.sync()?;
            }
            pos += 1;
        }
    }

    let profile = std::env::var("FIREWEB_PROFILE").is_ok();
    let mut t_embed = std::time::Duration::ZERO;
    let mut t_step = std::time::Duration::ZERO;
    let t_decode0 = std::time::Instant::now();

    let mut out = Vec::with_capacity(max_new);

    // Capture the whole decode step (forward + output norm + LM head + GPU
    // argmax + D2H) into a CUDA graph. pos/seq_len reach kernels through the
    // iop device buffer, fed by a captured pinned->device memcpy node, so a
    // replay only needs a host write to iop_pinned before launch.
    let h = runner.engine.cfg.hidden_dim;
    let no_graph = std::env::var("FIREWEB_NO_GRAPH").is_ok();
    // counts[] only feed argmax's repetition penalty; skip count_bump launches
    // entirely when penalty == 1.0 (output is bit-identical).
    let rep_pen_on = (rep_penalty - 1.0).abs() > 1e-6;
    let capture_one = |capture_pos: u32| -> Result<CudaGraphExec<'_>, String> {
        stream.begin_capture()?;
        if let Some(eptr) = runner.embd_ptr() {
            kernels.embed_q4_k(stream, runner.engine.x.ptr, eptr, runner.tok_dev.ptr, h)?;
        }
        runner.engine.forward_token(kernels, stream, capture_pos, capture_pos + 1)?;
        runner.output_norm_lm_head(kernels, stream, runner.engine.x.ptr, h)?;
        runner.tok_dev.zero_async(stream)?;
        // ban list upload node: reads ban_pin at each replay
        runner
            .ban_dev
            .upload_async(&runner.ban_pin, 20, stream)?;
        kernels.argmax(
            stream,
            runner.tok_dev.ptr,
            runner.logits.ptr,
            runner.counts_dev.as_ref().unwrap().ptr,
            runner.ban_dev.ptr,
            runner.vocab as u32,
            eff_pen,
        )?;
        if rep_pen_on {
            kernels.token_count_bump(stream, runner.counts_dev.as_ref().unwrap().ptr, runner.tok_dev.ptr)?;
        }
        runner
            .tok_dev
            .download_async_into_pinned(&runner.tok_pin, 8, stream)?;
        stream.end_capture()
    };

    if !no_graph {
        // Double-buffered ping-pong CUDA graphs (default 8-step when >=16, 4-step when 8..15).
        // Removing set_iop from the captured step graph lets two disjoint ring slots
        // run back-to-back on the GPU stream with zero WDDM inter-batch bubble while
        // streaming decoded chunks live to the caller.
        let default_batch = if max_new >= 16 {
            8
        } else if max_new >= 8 {
            4
        } else {
            0
        };
        let graph_batch: usize = std::env::var("FIREWEB_GRAPH_BATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_batch);
        let rep_key = eff_pen.to_bits();
        let ngram_zero = ngram == 0;
        let embd_some = runner.embd_ptr().is_some();
        let mut gc = runner.graph_cache.borrow_mut();
        let dec = gc.decode_set(rep_key, graph_batch, ngram_zero);

        let is_hybrid = runner.engine.hybrid.is_some();
        let init_splits = if !is_hybrid {
            attention_splits(pos + graph_batch as u32)
        } else {
            0
        };
        let s0_ok = runner
            .capture_ping_slot(kernels, dec, 0, pos, init_splits, graph_batch, eff_pen)?
            .is_some();
        let s1_ok = if s0_ok {
            runner
                .capture_ping_slot(kernels, dec, 1, pos, init_splits, graph_batch, eff_pen)?
                .is_some()
        } else {
            false
        };
        let init_ok = s0_ok && s1_ok;

        if profile {
            eprintln!(
                "CUDA graph {} ({}-step ping-pong, init splits={})",
                if init_ok { "cached/captured" } else { "unavailable" },
                graph_batch,
                init_splits
            );
        }

        let graph_n_active = init_ok
            && graph_batch <= max_new
            && pending.is_some()
            && pending != Some(runner.eos_id)
            && (pos + graph_batch as u32) <= runner.engine.cfg.max_seq;
        if graph_n_active {
            runner.ban_dev.upload_async(&runner.ban_pin, 20, stream)?;
            dec.tok_out.as_ref().unwrap().zero_async(stream)?;
            runner.engine.set_iop(stream, pos, pos + 1)?;

            let mut toks = vec![0u32; graph_batch];
            let mut q_pos = pos;
            let mut queued: [Option<usize>; 2] = [None, None];
            // Launch only slot 0 on the very first batch so short replies (<=8 tokens)
            // don't pay for a speculative slot-1 batch that gets discarded on EOS.
            // Multi-batch replies immediately fill both ping-pong slots after batch 0.
            if let Some(g0) = runner.capture_ping_slot(
                kernels,
                dec,
                0,
                q_pos,
                init_splits,
                graph_batch,
                eff_pen,
            )? {
                dec.slots[0].graphs_n[g0].1.launch(stream)?;
                stream.record(&runner.ev_a)?;
                queued[0] = Some(g0);
                q_pos += graph_batch as u32;
            }

            let mut cur = 0usize;
            while let Some(_g_cur) = queued[cur].take() {
                let ts = Instant::now();
                if cur == 0 {
                    runner.ev_a.sync()?;
                } else {
                    runner.ev_b.sync()?;
                }
                {
                    let s = dec.slots[cur].ring_pin.as_mut().unwrap().as_mut_slice();
                    for (i, slot) in toks.iter_mut().enumerate() {
                        let b = i * 4;
                        *slot = u32::from_le_bytes([s[b], s[b + 1], s[b + 2], s[b + 3]]);
                    }
                }
                if profile {
                    t_step += ts.elapsed();
                }

                let first_tid = pending.take().unwrap();
                out.push(first_tid);
                hist.push(first_tid);
                on_tok(first_tid);

                let mut hit_eos = false;
                for &nxt in &toks[..graph_batch - 1] {
                    if nxt == runner.eos_id || out.len() >= max_new {
                        hit_eos = true;
                        break;
                    }
                    out.push(nxt);
                    hist.push(nxt);
                    on_tok(nxt);
                }
                if !hit_eos {
                    let last_t = toks[graph_batch - 1];
                    if last_t == runner.eos_id {
                        hit_eos = true;
                        pending = None;
                    } else {
                        pending = Some(last_t);
                    }
                }

                let other = cur ^ 1;
                let was_other_queued = queued[other].is_some();
                if hit_eos || pending.is_none() || out.len() >= max_new {
                    // The other slot's graph is speculative: its tokens are
                    // discarded, so DON'T wait on its event — that would add
                    // up to graph_batch tokens of latency before returning.
                    // The stream is FIFO-ordered, so any later work (this
                    // call's remainder paths are all gated on a live `pending`
                    // and are skipped here; the next request's prefill/decode)
                    // is correctly serialized behind it. Its KV writes land at
                    // positions >= the returned pos, which the next call
                    // overwrites (prefix-KV reuse only trusts positions <
                    // kv_valid_len), and iop/rep-counts/KDA state are reset at
                    // the top of every call. Its ring_pin is per-slot and is
                    // never read after this point.
                    queued[other] = None;
                    pos = (prompt_ids.len() + out.len()) as u32;
                    break;
                }
                pos = (prompt_ids.len() + out.len()) as u32;

                let after_other_out = out.len() + if was_other_queued { graph_batch } else { 0 };
                if after_other_out + graph_batch <= max_new
                    && q_pos + graph_batch as u32 <= runner.engine.cfg.max_seq
                {
                    let next_sp = if !is_hybrid {
                        attention_splits(q_pos + graph_batch as u32)
                    } else {
                        0
                    };
                    if was_other_queued {
                        if dec.slots[cur].graphs_n.iter().any(|(s, _)| *s == next_sp) {
                            if let Some(g_next) = runner.capture_ping_slot(
                                kernels,
                                dec,
                                cur,
                                q_pos,
                                next_sp,
                                graph_batch,
                                eff_pen,
                            )? {
                                dec.slots[cur].graphs_n[g_next].1.launch(stream)?;
                                if cur == 0 {
                                    stream.record(&runner.ev_a)?;
                                } else {
                                    stream.record(&runner.ev_b)?;
                                }
                                queued[cur] = Some(g_next);
                                q_pos += graph_batch as u32;
                            }
                        }
                    } else {
                        // Queue was empty (e.g. after batch 0 or crossing split boundary):
                        // capture BOTH slots while stream is quiescent, then enqueue 1 or 2.
                        if let (Some(g_cur), Some(g_oth)) = (
                            runner.capture_ping_slot(
                                kernels,
                                dec,
                                cur,
                                q_pos,
                                next_sp,
                                graph_batch,
                                eff_pen,
                            )?,
                            runner.capture_ping_slot(
                                kernels,
                                dec,
                                other,
                                q_pos,
                                next_sp,
                                graph_batch,
                                eff_pen,
                            )?,
                        ) {
                            dec.slots[cur].graphs_n[g_cur].1.launch(stream)?;
                            if cur == 0 {
                                stream.record(&runner.ev_a)?;
                            } else {
                                stream.record(&runner.ev_b)?;
                            }
                            queued[cur] = Some(g_cur);
                            q_pos += graph_batch as u32;

                            if out.len() + 2 * graph_batch <= max_new
                                && q_pos + graph_batch as u32 <= runner.engine.cfg.max_seq
                            {
                                let sp_next2 = if !is_hybrid {
                                    attention_splits(q_pos + graph_batch as u32)
                                } else {
                                    0
                                };
                                if sp_next2 == next_sp {
                                    dec.slots[other].graphs_n[g_oth].1.launch(stream)?;
                                    if other == 0 {
                                        stream.record(&runner.ev_a)?;
                                    } else {
                                        stream.record(&runner.ev_b)?;
                                    }
                                    queued[other] = Some(g_oth);
                                    q_pos += graph_batch as u32;
                                }
                            }
                        }
                    }
                }
                cur = if was_other_queued { other } else { cur };
            }
        }

        // Remainder graph: handles < graph_batch trailing tokens cleanly.
        if graph_n_active
            && pending.is_some()
            && pending != Some(runner.eos_id)
            && out.len() < max_new
        {
            let rem = max_new - out.len();
            if rem == 1 {
                let tid = pending.unwrap();
                out.push(tid);
                hist.push(tid);
                on_tok(tid);
                pending = None;
            } else if rem >= 2
                && rem <= graph_batch
                && (pos + rem as u32) <= runner.engine.cfg.max_seq
                && embd_some
            {
                let rem_graph = {
                    let slot = &mut dec.rem[rem];
                    if slot.is_none() {
                        let rem_bytes = rem * 4;
                        if let (Ok(rem_dev), Ok(rem_pin)) = (
                            runner.cuda_ctx.alloc_bytes(rem_bytes),
                            runner.cuda_ctx.alloc_pinned(rem_bytes),
                        ) {
                            let tok_out_ptr = dec.tok_out.as_ref().unwrap().ptr;
                            let edev_ptr = runner.embd_ptr().unwrap();
                            let exec_rem = (|| -> Result<CudaGraphExec<'_>, String> {
                                stream.begin_capture()?;
                                runner.engine.set_iop(stream, pos, pos + 1)?;
                                for step_i in 0..rem as u32 {
                                    kernels.embed_q4_k(stream, runner.engine.x.ptr, edev_ptr, runner.tok_dev.ptr, h)?;
                                    runner.engine.forward_token_no_iop(kernels, stream, pos + rem as u32)?;
                                    runner.output_norm_lm_head(kernels, stream, runner.engine.x.ptr, h)?;
                                    kernels.argmax(
                                        stream,
                                        tok_out_ptr,
                                        runner.logits.ptr,
                                        runner.counts_dev.as_ref().unwrap().ptr,
                                        runner.ban_dev.ptr,
                                        runner.vocab as u32,
                                        eff_pen,
                                    )?;
                                    // rep-penalty count bump fused into epilogue
                                    kernels.tok_step_epilogue(
                                        stream,
                                        tok_out_ptr,
                                        runner.tok_dev.ptr,
                                        rem_dev.ptr,
                                        step_i,
                                        runner.engine.iop.ptr,
                                        if rep_pen_on {
                                            runner.counts_dev.as_ref().unwrap().ptr
                                        } else {
                                            0
                                        },
                                    )?;
                                }
                                rem_dev.download_async_into_pinned(&rem_pin, rem_bytes, stream)?;
                                stream.end_capture()
                            })();
                            if let Ok(exec) = exec_rem {
                                *slot = Some(RemGraph { exec, dev: rem_dev, pin: rem_pin });
                            }
                        }
                    }
                    slot.as_mut()
                };
                if let Some(rg) = rem_graph {
                    let tid = pending.unwrap();
                    out.push(tid);
                    hist.push(tid);
                    on_tok(tid);
                    runner.engine.write_iop_pinned(pos, pos + 1);
                    rg.exec.launch(stream)?;
                    stream.sync()?;
                    let s = rg.pin.as_mut_slice();
                    let mut rt = vec![0u32; rem];
                    for (i, slot) in rt.iter_mut().enumerate() {
                        let b = i * 4;
                        *slot = u32::from_le_bytes([s[b], s[b + 1], s[b + 2], s[b + 3]]);
                    }
                    pos += rem as u32;
                    let mut hit_eos = false;
                    for &nxt in &rt[..rem - 1] {
                        if nxt == runner.eos_id || out.len() >= max_new {
                            hit_eos = true;
                            pending = None;
                            break;
                        }
                        out.push(nxt);
                        hist.push(nxt);
                        on_tok(nxt);
                    }
                    if !hit_eos {
                        let last_t = rt[rem - 1];
                        if last_t == runner.eos_id {
                            pending = None;
                        } else {
                            pending = Some(last_t);
                        }
                    }
                }
            }
        }

        if out.len() + 1 < max_new && pending.is_some() && pending != Some(runner.eos_id) {
            // Single-step graph: captured once per config, replayed per token.
            if dec.one_step.is_none() {
                dec.one_step = capture_one(pos).ok();
            }
            if let Some(exec) = dec.one_step.as_ref() {
                while out.len() < max_new && pos < runner.engine.cfg.max_seq {
                    let tid = match pending {
                        Some(t) => t,
                        None => break,
                    };
                    if tid == runner.eos_id {
                        break;
                    }
                    out.push(tid);
                    hist.push(tid);
                    on_tok(tid);
                    if out.len() >= max_new {
                        break;
                    }
                    let te = Instant::now();
                    if runner.embd_ptr().is_none() {
                        runner.embed(tid)?;
                    }
                    let ts = Instant::now();
                    let bans = ngram_bans(&hist, ngram);
                    runner.set_bans_pinned(&bans);
                    runner.engine.write_iop_pinned(pos, pos + 1);
                    exec.launch(stream)?;
                    stream.sync()?;
                    let packed = runner.tok_pin.load_u64();
                    pending = Some((!(packed as u32)) as u32);
                    let te2 = Instant::now();
                    if profile {
                        t_embed += ts - te;
                        t_step += te2 - ts;
                    }
                    pos += 1;
                }
            }
        }
    }
    if out.len() < max_new && pending.is_some() && pending != Some(runner.eos_id) {
        if profile && !no_graph {
            eprintln!("CUDA graph capture skipped/partial, finishing per-step launches");
        }
        while out.len() < max_new && pos < runner.engine.cfg.max_seq {
            let tid = match pending {
                Some(t) => t,
                None => break,
            };
            if tid == runner.eos_id {
                break;
            }
            out.push(tid);
            hist.push(tid);
            on_tok(tid);
            if out.len() >= max_new {
                break;
            }
            let te = Instant::now();
            runner.embed_on_stream(kernels, stream, tid)?;
            let ts = Instant::now();
            let bans = ngram_bans(&hist, ngram);
            pending = Some(runner.step(kernels, stream, pos, eff_pen, &bans)?);
            let te2 = Instant::now();
            if profile {
                t_embed += ts - te;
                t_step += te2 - ts;
            }
            pos += 1;
        }
    }
    if profile {
        eprintln!(
            "PROFILE decode: embed {:.3}s step {:.3}s ({} tok)",
            t_embed.as_secs_f64(),
            t_step.as_secs_f64(),
            out.len()
        );
    }
    Ok((out, pos, t_decode0.elapsed().as_secs_f64()))
}
