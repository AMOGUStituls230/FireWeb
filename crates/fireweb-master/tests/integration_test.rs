use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use fireweb_master::fwb::{
    FWB_FLAG_CRC32_ENABLED, FWB_FLAG_HAS_MOE, FWB_FLAG_HAS_TOKENIZER, FwbFile, TensorRole,
};
use fireweb_master::gguf::{GGUF_MAGIC, GgmlType, align_up};
use fireweb_master::{ConvertOptions, convert_gguf_to_fwb};

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

fn build_test_gguf(path: &Path) -> Vec<(String, Vec<u8>)> {
    let f = File::create(path).unwrap();
    let mut w = BufWriter::new(f);

    // Tensors covering Q4_K (Q4_K_M), Q6_K, Q8_0, F16, and MoE experts
    let specs: Vec<(&str, GgmlType, [u64; 2])> = vec![
        ("blk.0.ffn_gate.1.weight", GgmlType::Q4K, [256, 2]),
        ("blk.0.ffn_gate.0.weight", GgmlType::Q4K, [256, 2]),
        ("blk.0.ffn_up.0.weight", GgmlType::Q4K, [256, 2]),
        ("blk.0.ffn_down.0.weight", GgmlType::Q4K, [256, 2]),
        ("blk.0.ffn_gate_inp.weight", GgmlType::F16, [64, 2]),
        ("blk.0.attn_q.weight", GgmlType::Q8_0, [32, 4]),
        ("blk.0.attn_norm.weight", GgmlType::F16, [64, 1]),
        ("token_embd.weight", GgmlType::Q6K, [256, 1]),
        ("output.weight", GgmlType::Q6K, [256, 1]),
    ];

    w.write_all(&GGUF_MAGIC).unwrap();
    w.write_all(&3u32.to_le_bytes()).unwrap();
    w.write_all(&(specs.len() as u64).to_le_bytes()).unwrap();
    w.write_all(&6u64.to_le_bytes()).unwrap(); // 6 KV pairs

    // Metadata
    for (k, v) in [
        ("general.architecture", "qwen2moe"),
        ("general.name", "TestMoE"),
        ("tokenizer.ggml.model", "gpt2"),
    ] {
        write_gguf_str(&mut w, k).unwrap();
        w.write_all(&8u32.to_le_bytes()).unwrap();
        write_gguf_str(&mut w, v).unwrap();
    }
    for (k, v) in [
        ("qwen2moe.block_count", 1u32),
        ("qwen2moe.expert_count", 2u32),
        ("qwen2moe.expert_used_count", 1u32),
    ] {
        write_gguf_str(&mut w, k).unwrap();
        w.write_all(&4u32.to_le_bytes()).unwrap();
        w.write_all(&v.to_le_bytes()).unwrap();
    }

    let mut payloads = Vec::new();
    let mut rel_off = 0u64;
    for (i, (name, ty, dims)) in specs.iter().enumerate() {
        let (be, bb) = ty.block_geometry().unwrap();
        let sz = ((dims[0] * dims[1]) / be) * bb;
        let aligned = align_up(rel_off, 32);

        write_gguf_str(&mut w, name).unwrap();
        w.write_all(&2u32.to_le_bytes()).unwrap();
        w.write_all(&dims[0].to_le_bytes()).unwrap();
        w.write_all(&dims[1].to_le_bytes()).unwrap();
        w.write_all(&ty.as_u32().to_le_bytes()).unwrap();
        w.write_all(&aligned.to_le_bytes()).unwrap();

        let data: Vec<u8> = (0..sz).map(|j| ((i as u64 * 17 + j) % 251) as u8).collect();
        payloads.push((name.to_string(), data));
        rel_off = aligned + sz;
    }

    w.flush().unwrap();
    let pos = w.stream_position().unwrap();
    let data_start = align_up(pos, 32);
    w.write_all(&vec![0u8; (data_start - pos) as usize]).unwrap();

    let mut cur = 0u64;
    for (_, data) in &payloads {
        let aligned = align_up(cur, 32);
        if aligned > cur {
            w.write_all(&vec![0u8; (aligned - cur) as usize]).unwrap();
            cur = aligned;
        }
        w.write_all(data).unwrap();
        cur += data.len() as u64;
    }
    w.flush().unwrap();
    payloads
}

#[test]
fn test_streaming_gguf_to_fwb_with_moe_and_crc32() {
    let dir = env::temp_dir();
    let gguf_path = dir.join("fireweb_test_moe.gguf");
    let fwb_path = dir.join("fireweb_test_moe.fwb");

    let expected = build_test_gguf(&gguf_path);
    let opts = ConvertOptions {
        alignment: 4096,
        buffer_mb: 1,
        compute_crc32: true,
        compact: false,
        threads: 0,
    };
    let stats = convert_gguf_to_fwb(&gguf_path, &fwb_path, &opts).unwrap();
    assert_eq!(stats.tensor_count, expected.len() as u64);
    assert_eq!(stats.n_layers, 1);
    assert_eq!(stats.n_experts, 2);

    let mut f = File::open(&fwb_path).unwrap();
    let fwb = FwbFile::open(&mut f).unwrap();
    assert_ne!(fwb.header.flags & FWB_FLAG_HAS_MOE, 0);
    assert_ne!(fwb.header.flags & FWB_FLAG_HAS_TOKENIZER, 0);
    assert_ne!(fwb.header.flags & FWB_FLAG_CRC32_ENABLED, 0);
    assert_eq!(fwb.layers.len(), 2); // global (-1) and blk 0

    // Verify execution-order sorting: global (-1) comes before blk 0, and expert 0 comes before expert 1
    let idx_embd = fwb.tensors.iter().position(|t| t.name == "token_embd.weight").unwrap();
    let idx_attn = fwb.tensors.iter().position(|t| t.name == "blk.0.attn_q.weight").unwrap();
    let idx_exp0 = fwb.tensors.iter().position(|t| t.name == "blk.0.ffn_gate.0.weight").unwrap();
    let idx_exp1 = fwb.tensors.iter().position(|t| t.name == "blk.0.ffn_gate.1.weight").unwrap();
    assert!(idx_embd < idx_attn);
    assert!(idx_attn < idx_exp0);
    assert!(idx_exp0 < idx_exp1);
    assert_eq!(fwb.tensors[idx_exp0].role, TensorRole::MoeExpertGate);
    assert_eq!(fwb.tensors[idx_exp0].expert_id, 0);

    // Verify 4096-byte alignment and exact byte-for-byte payload match
    for (name, exp_bytes) in &expected {
        let te = fwb.tensors.iter().find(|t| &t.name == name).unwrap();
        assert_eq!(te.data_offset % 4096, 0);
        assert_eq!(te.byte_size as usize, exp_bytes.len());
        let mut actual = vec![0u8; exp_bytes.len()];
        f.seek(SeekFrom::Start(te.data_offset)).unwrap();
        f.read_exact(&mut actual).unwrap();
        assert_eq!(&actual, exp_bytes, "Payload mismatch for {name}");
    }

    let _ = fs::remove_file(&gguf_path);
    let _ = fs::remove_file(&fwb_path);
}
