use std::io::Cursor;
use std::time::Instant;

use fireweb_repack::f16::{f16_to_f32, f32_to_f16};
use fireweb_repack::fwb::{
    FWB_PAGE_ALIGN, FWB_Q4K_SB_BYTES, FWB_Q4K_SB_ELEMS, FWB_Q6K_SB_BYTES, FWB_Q6K_SB_ELEMS,
    FWB_Q8_0_SB_BYTES, FWB_Q8_0_SB_ELEMS, FWB_SUPERBLOCK_ALIGN, FwbQuantType, MoeProjRole,
    dequantize_fwb_q4k_superblock, dequantize_fwb_q6k_superblock, dequantize_fwb_q8_0_superblock,
};
use fireweb_repack::gguf::{
    GGUF_MAGIC, GgmlType, dequantize_gguf_q4_k_block, dequantize_gguf_q6_k_block,
    dequantize_gguf_q8_0_block,
};
use fireweb_repack::metrics::{analyze_bandwidth_gains, crc32};
use fireweb_repack::repack::{gguf_to_fwb, read_fwb_index};

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u32() & 0xFF) as u8;
        }
    }
}

fn make_q4_k_blocks(rng: &mut Lcg, n_blocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; n_blocks * 144];
    for b in 0..n_blocks {
        let blk = &mut out[b * 144..(b + 1) * 144];
        let d = f32_to_f16(0.025 + (b as f32) * 0.001);
        let dmin = f32_to_f16(0.012 + (b as f32) * 0.0005);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin.to_le_bytes());
        rng.fill_bytes(&mut blk[4..144]);
    }
    out
}

fn make_q6_k_blocks(rng: &mut Lcg, n_blocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; n_blocks * 210];
    for b in 0..n_blocks {
        let blk = &mut out[b * 210..(b + 1) * 210];
        rng.fill_bytes(&mut blk[0..208]);
        let d = f32_to_f16(0.015 + (b as f32) * 0.0007);
        blk[208..210].copy_from_slice(&d.to_le_bytes());
    }
    out
}

fn make_q8_0_blocks(rng: &mut Lcg, n_blocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; n_blocks * 34];
    for b in 0..n_blocks {
        let blk = &mut out[b * 34..(b + 1) * 34];
        let d = f32_to_f16(0.031 + (b as f32) * 0.0002);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        rng.fill_bytes(&mut blk[2..34]);
    }
    out
}

struct TensorSpec<'a> {
    name: &'a str,
    dims: &'a [u64],
    ggml_type: GgmlType,
    data: Vec<u8>,
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_synthetic_gguf(tensors: &[TensorSpec<'_>]) -> Vec<u8> {
    let mut buf = Vec::new();
    let kvs: Vec<(&str, u32)> = vec![
        ("llama.block_count", 2),
        ("llama.expert_count", 4),
        ("llama.expert_used_count", 2),
        ("llama.expert_shared_count", 1),
    ];

    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&((kvs.len() + 1) as u64).to_le_bytes());

    // general.architecture (string)
    write_gguf_string(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_string(&mut buf, "llama");

    for (k, v) in kvs {
        write_gguf_string(&mut buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // U32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    let mut cur_rel_off: u64 = 0;
    for t in tensors {
        write_gguf_string(&mut buf, t.name);
        buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in t.dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
        buf.extend_from_slice(&cur_rel_off.to_le_bytes());
        cur_rel_off += t.data.len() as u64;
    }

    // Align to 32 bytes
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for t in tensors {
        buf.extend_from_slice(&t.data);
    }
    buf
}

#[test]
fn test_bit_exact_q4k_q6k_q8_0_f16_and_moe_index() {
    let mut rng = Lcg(0xDEAD_BEEF_CAFE_BABE);

    // 11 Q4_K blocks (tests 1 full 8-block superblock + 3-block tail superblock)
    let q4k_dense = make_q4_k_blocks(&mut rng, 11);
    // 6 Q6_K blocks (tests 1 full 4-block superblock + 2-block tail superblock)
    let q6k_dense = make_q6_k_blocks(&mut rng, 6);
    // 70 Q8_0 blocks (tests 1 full 64-block superblock + 6-block tail superblock)
    let q8_dense = make_q8_0_blocks(&mut rng, 70);

    // F16 norm weights (128 elements = 256 bytes)
    let mut f16_data = Vec::with_capacity(256);
    for i in 0..128 {
        f16_data.extend_from_slice(&f32_to_f16(1.0 + (i as f32) * 0.01).to_le_bytes());
    }

    // MoE 3D tensor: [512, 4, 4] -> 4 experts, each 2048 elements = 8 Q4_K blocks (exact 1 superblock!)
    let moe_gate_data = make_q4_k_blocks(&mut rng, 4 * 8);
    // MoE 3D tensor: [512, 2, 4] -> 4 experts, each 1024 elements = 4 Q6_K blocks (exact 1 superblock!)
    let moe_down_data = make_q6_k_blocks(&mut rng, 4 * 4);
    // Shared expert 2D tensor: [512, 4] -> 2048 elements = 8 Q4_K blocks
    let shared_gate_data = make_q4_k_blocks(&mut rng, 8);

    let specs = vec![
        TensorSpec {
            name: "blk.0.attn_q.weight",
            dims: &[256, 11],
            ggml_type: GgmlType::Q4_K,
            data: q4k_dense.clone(),
        },
        TensorSpec {
            name: "blk.0.attn_v.weight",
            dims: &[256, 6],
            ggml_type: GgmlType::Q6_K,
            data: q6k_dense.clone(),
        },
        TensorSpec {
            name: "token_embd.weight",
            dims: &[32, 70],
            ggml_type: GgmlType::Q8_0,
            data: q8_dense.clone(),
        },
        TensorSpec {
            name: "output_norm.weight",
            dims: &[128],
            ggml_type: GgmlType::F16,
            data: f16_data.clone(),
        },
        TensorSpec {
            name: "blk.0.ffn_gate_exps.weight",
            dims: &[512, 4, 4],
            ggml_type: GgmlType::Q4_K,
            data: moe_gate_data.clone(),
        },
        TensorSpec {
            name: "blk.0.ffn_down_exps.weight",
            dims: &[512, 2, 4],
            ggml_type: GgmlType::Q6_K,
            data: moe_down_data.clone(),
        },
        TensorSpec {
            name: "blk.0.ffn_gate_shexp.weight",
            dims: &[512, 4],
            ggml_type: GgmlType::Q4_K,
            data: shared_gate_data.clone(),
        },
    ];

    let gguf_bytes = build_synthetic_gguf(&specs);
    let mut src = Cursor::new(&gguf_bytes);
    let mut dst = Cursor::new(Vec::new());

    let stats = gguf_to_fwb(&mut src, &mut dst).expect("gguf_to_fwb failed");
    assert_eq!(stats.tensors_converted, 7);
    assert_eq!(stats.moe_entries_indexed, 4 + 4 + 1); // 4 gate + 4 down + 1 shared

    let fwb_bytes = dst.into_inner();
    let mut fwb_reader = Cursor::new(&fwb_bytes);
    let idx = read_fwb_index(&mut fwb_reader).expect("read_fwb_index failed");

    // Verify alignment invariants
    for td in &idx.tensors {
        assert_eq!(
            td.data_offset % FWB_SUPERBLOCK_ALIGN as u64,
            0,
            "Tensor {} not 128B aligned",
            td.name
        );
    }
    for me in &idx.moe_entries {
        assert_eq!(
            me.file_offset % FWB_PAGE_ALIGN as u64,
            0,
            "MoE entry layer={} exp={} not 4KB page aligned",
            me.layer_id,
            me.expert_id
        );
        let slice = &fwb_bytes[me.file_offset as usize..(me.file_offset + me.byte_len) as usize];
        assert_eq!(crc32(slice), me.crc32, "CRC32 mismatch on MoE expert slice");
    }

    // 1. Bit-exact Q4_K dense check
    let q4_td = idx.tensors.iter().find(|t| t.name == "blk.0.attn_q.weight").unwrap();
    assert_eq!(q4_td.quant_type, FwbQuantType::Q4KSb);
    let mut ref_q4 = [0f32; 256];
    let mut sb_q4_out = [0f32; FWB_Q4K_SB_ELEMS];
    for sb_idx in 0..q4_td.n_superblocks as usize {
        let off = q4_td.data_offset as usize + sb_idx * FWB_Q4K_SB_BYTES;
        let sb: &[u8; FWB_Q4K_SB_BYTES] =
            fwb_bytes[off..off + FWB_Q4K_SB_BYTES].try_into().unwrap();
        dequantize_fwb_q4k_superblock(sb, &mut sb_q4_out);

        for b in 0..8 {
            let global_b = sb_idx * 8 + b;
            if global_b >= 11 {
                break;
            }
            dequantize_gguf_q4_k_block(&q4k_dense[global_b * 144..(global_b + 1) * 144], &mut ref_q4);
            for i in 0..256 {
                assert_eq!(
                    sb_q4_out[b * 256 + i].to_bits(),
                    ref_q4[i].to_bits(),
                    "Q4_K bit-exact mismatch at block {global_b}, elem {i}"
                );
            }
        }
    }

    // 2. Bit-exact Q6_K dense check
    let q6_td = idx.tensors.iter().find(|t| t.name == "blk.0.attn_v.weight").unwrap();
    assert_eq!(q6_td.quant_type, FwbQuantType::Q6KSb);
    let mut ref_q6 = [0f32; 256];
    let mut sb_q6_out = [0f32; FWB_Q6K_SB_ELEMS];
    for sb_idx in 0..q6_td.n_superblocks as usize {
        let off = q6_td.data_offset as usize + sb_idx * FWB_Q6K_SB_BYTES;
        let sb: &[u8; FWB_Q6K_SB_BYTES] =
            fwb_bytes[off..off + FWB_Q6K_SB_BYTES].try_into().unwrap();
        dequantize_fwb_q6k_superblock(sb, &mut sb_q6_out);

        for b in 0..4 {
            let global_b = sb_idx * 4 + b;
            if global_b >= 6 {
                break;
            }
            dequantize_gguf_q6_k_block(&q6k_dense[global_b * 210..(global_b + 1) * 210], &mut ref_q6);
            for i in 0..256 {
                assert_eq!(
                    sb_q6_out[b * 256 + i].to_bits(),
                    ref_q6[i].to_bits(),
                    "Q6_K bit-exact mismatch at block {global_b}, elem {i}"
                );
            }
        }
    }

    // 3. Bit-exact Q8_0 dense check
    let q8_td = idx.tensors.iter().find(|t| t.name == "token_embd.weight").unwrap();
    assert_eq!(q8_td.quant_type, FwbQuantType::Q8_0Sb);
    let mut ref_q8 = [0f32; 32];
    let mut sb_q8_out = [0f32; FWB_Q8_0_SB_ELEMS];
    for sb_idx in 0..q8_td.n_superblocks as usize {
        let off = q8_td.data_offset as usize + sb_idx * FWB_Q8_0_SB_BYTES;
        let sb: &[u8; FWB_Q8_0_SB_BYTES] =
            fwb_bytes[off..off + FWB_Q8_0_SB_BYTES].try_into().unwrap();
        dequantize_fwb_q8_0_superblock(sb, &mut sb_q8_out);

        for b in 0..64 {
            let global_b = sb_idx * 64 + b;
            if global_b >= 70 {
                break;
            }
            dequantize_gguf_q8_0_block(&q8_dense[global_b * 34..(global_b + 1) * 34], &mut ref_q8);
            for i in 0..32 {
                assert_eq!(
                    sb_q8_out[b * 32 + i].to_bits(),
                    ref_q8[i].to_bits(),
                    "Q8_0 bit-exact mismatch at block {global_b}, elem {i}"
                );
            }
        }
    }

    // 4. Bit-exact F16 check
    let f16_td = idx.tensors.iter().find(|t| t.name == "output_norm.weight").unwrap();
    for i in 0..128 {
        let orig = f16_to_f32(u16::from_le_bytes([f16_data[i * 2], f16_data[i * 2 + 1]]));
        let fwb_off = f16_td.data_offset as usize + i * 2;
        let repacked = f16_to_f32(u16::from_le_bytes([fwb_bytes[fwb_off], fwb_bytes[fwb_off + 1]]));
        assert_eq!(orig.to_bits(), repacked.to_bits());
    }

    // 5. Sparse MoE Expert Index Lookup + Bit-exact verification for Expert #2 (Gate)
    let exp2_entry = idx
        .moe_entries
        .iter()
        .find(|e| e.layer_id == 0 && e.expert_id == 2 && e.role == MoeProjRole::Gate)
        .expect("Expert 2 Gate not found in FWB_MOE_INDEX");
    assert_eq!(exp2_entry.rows, 4);
    assert_eq!(exp2_entry.cols, 512);
    assert_eq!(exp2_entry.n_superblocks, 1);

    let sb: &[u8; FWB_Q4K_SB_BYTES] = fwb_bytes
        [exp2_entry.file_offset as usize..exp2_entry.file_offset as usize + FWB_Q4K_SB_BYTES]
        .try_into()
        .unwrap();
    dequantize_fwb_q4k_superblock(sb, &mut sb_q4_out);

    let exp2_gguf_off = 2 * 8 * 144;
    for b in 0..8 {
        dequantize_gguf_q4_k_block(
            &moe_gate_data[exp2_gguf_off + b * 144..exp2_gguf_off + (b + 1) * 144],
            &mut ref_q4,
        );
        for i in 0..256 {
            assert_eq!(sb_q4_out[b * 256 + i].to_bits(), ref_q4[i].to_bits());
        }
    }
}

#[test]
fn test_bandwidth_gains_and_throughput() {
    let reports = analyze_bandwidth_gains();
    assert_eq!(reports.len(), 3);
    for r in &reports {
        assert_eq!(r.fwb_unaligned_loads_per_sb, 0);
        assert!(r.effective_bandwidth_gain > 1.4, "{} gain too low", r.quant_name);
        assert_eq!(r.fwb_superblock_bytes % 128, 0);
    }

    // Throughput micro-benchmark on 2048 Q4_K blocks (~300KB)
    let mut rng = Lcg(42);
    let q4k_blocks = make_q4_k_blocks(&mut rng, 2048);
    let gguf = build_synthetic_gguf(&[TensorSpec {
        name: "blk.0.ffn_up.weight",
        dims: &[256, 2048],
        ggml_type: GgmlType::Q4_K,
        data: q4k_blocks,
    }]);
    let mut src = Cursor::new(&gguf);
    let mut dst = Cursor::new(Vec::with_capacity(gguf.len()));
    let t0 = Instant::now();
    let stats = gguf_to_fwb(&mut src, &mut dst).unwrap();
    let elapsed = t0.elapsed();
    assert!(stats.fwb_data_bytes > 0);
    assert!(elapsed.as_secs_f64() < 2.0);
}
