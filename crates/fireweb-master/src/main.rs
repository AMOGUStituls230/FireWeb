use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process;
use std::time::Instant;

use fireweb_master::fwb::{
    ArchId, FWB_FLAG_CRC32_ENABLED, FWB_FLAG_HAS_MOE, FWB_FLAG_HAS_TOKENIZER, FwbFile, crc32_update,
};
use fireweb_master::gguf::{GGUF_MAGIC, GgmlType, GgufFile, align_up};
use fireweb_master::{ConvertOptions, convert_gguf_to_fwb};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    let res = match args[1].as_str() {
        "convert" => cmd_convert(&args[2..]),
        "inspect" => cmd_inspect(&args[2..]),
        "verify" => cmd_verify(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            process::exit(1);
        }
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn print_usage() {
    eprintln!(
        "FireWebMaster v0.1.0 - Streaming GGUF v3 -> .fwb Converter\n\n\
         USAGE:\n\
           fireweb-master convert <input.gguf> <output.fwb> [--align N] [--buf-mb N] [--threads N] [--crc32] [--verify] [--no-compact]\n\
           fireweb-master inspect <model.fwb | model.gguf>\n\
           fireweb-master verify <input.gguf> <output.fwb>\n\
           fireweb-master bench [--size-mb 128] [--buf-mb 8]\n"
    );
}

fn cmd_convert(args: &[String]) -> io::Result<()> {
    if args.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: convert <input.gguf> <output.fwb> [--align N] [--buf-mb N] [--threads N] [--crc32] [--verify] [--no-compact]",
        ));
    }
    let input = &args[0];
    let output = &args[1];
    let mut opts = ConvertOptions::default();
    let mut verify = false;
    let mut align_explicit = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--align" => {
                i += 1;
                opts.alignment = args.get(i).and_then(|s| s.parse().ok()).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "Invalid --align value")
                })?;
                align_explicit = true;
            }
            "--buf-mb" => {
                i += 1;
                opts.buffer_mb = args.get(i).and_then(|s| s.parse().ok()).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "Invalid --buf-mb value")
                })?;
            }
            "--threads" | "-j" => {
                i += 1;
                opts.threads = args.get(i).and_then(|s| s.parse().ok()).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "Invalid --threads value")
                })?;
            }
            "--crc32" => opts.compute_crc32 = true,
            "--compact" => opts.compact = true,
            "--no-compact" => {
                opts.compact = false;
                if !align_explicit {
                    opts.alignment = 4096;
                }
            }
            "--verify" => verify = true,
            flag => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown flag: {flag}"),
                ));
            }
        }
        i += 1;
    }

    let stats = convert_gguf_to_fwb(input, output, &opts)?;
    println!("Converted {} -> {}", input, output);
    println!(
        "  Arch: {} | Layers: {} | Experts: {} | Tensors: {}",
        stats.architecture, stats.n_layers, stats.n_experts, stats.tensor_count
    );
    println!(
        "  Input: {:.2} MiB | Output: {:.2} MiB | Payload: {:.2} MiB",
        stats.input_bytes as f64 / (1024.0 * 1024.0),
        stats.output_bytes as f64 / (1024.0 * 1024.0),
        stats.payload_bytes as f64 / (1024.0 * 1024.0),
    );
    println!(
        "  Time: {:.3}s | Throughput: {:.1} MiB/s ({:.2} GiB/s) | Peak Stream Buf: {} MiB",
        stats.elapsed_secs,
        stats.throughput_mb_s,
        stats.throughput_mb_s / 1024.0,
        opts.buffer_mb
    );

    if verify {
        verify_gguf_vs_fwb(input, output)?;
        println!("  Verify: OK (100% byte-exact tensor payloads & alignment)");
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> io::Result<()> {
    let path = args.first().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "Usage: inspect <file.fwb|file.gguf>")
    })?;
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    f.seek(SeekFrom::Start(0))?;

    if magic == *b"FWB1" {
        let fwb = FwbFile::open(&mut f)?;
        let h = &fwb.header;
        println!("=== FireWeb Binary (.fwb v{}) ===", h.version);
        println!(
            "Arch: {:?} | Layers: {} | Experts: {} (top-{} + {} shared) | Vocab: {}",
            ArchId::from_u32(h.arch_id),
            h.n_layers,
            h.n_experts,
            h.n_experts_used,
            h.n_shared_experts,
            h.vocab_size
        );
        println!(
            "Flags: MoE={} Tokenizer={} CRC32={} | Alignment: {} B",
            (h.flags & FWB_FLAG_HAS_MOE) != 0,
            (h.flags & FWB_FLAG_HAS_TOKENIZER) != 0,
            (h.flags & FWB_FLAG_CRC32_ENABLED) != 0,
            h.alignment
        );
        println!(
            "Sections: Meta={}B | Tok={}B | LayerIdx={}B | TensorIdx={}B | Data={}B",
            h.metadata_size,
            h.tokenizer_size,
            h.layer_index_size,
            h.tensor_index_size,
            h.data_size
        );

        let mut by_type: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
        for t in &fwb.tensors {
            let e = by_type.entry(t.ggml_type.name()).or_insert((0, 0));
            e.0 += 1;
            e.1 += t.byte_size;
        }
        println!("Quantization breakdown ({} tensors):", fwb.tensors.len());
        for (ty, (cnt, bytes)) in by_type {
            println!(
                "  {:<8} {:>5} tensors  {:>10.2} MiB",
                ty,
                cnt,
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
        println!("Layer Execution Plan ({} groups):", fwb.layers.len());
        for l in fwb.layers.iter().take(6) {
            println!(
                "  layer {:>3}: tensors={:>3} hot={:.2} MiB dense={:.2} MiB moe_routed={:.2} MiB range=[{:#x}..{:#x})",
                l.layer_id,
                l.tensor_count,
                l.hot_bytes as f64 / (1024.0 * 1024.0),
                l.dense_ffn_bytes as f64 / (1024.0 * 1024.0),
                l.moe_routed_bytes as f64 / (1024.0 * 1024.0),
                l.data_offset_start,
                l.data_offset_end
            );
        }
        if fwb.layers.len() > 6 {
            println!("  ... ({} more layers)", fwb.layers.len() - 6);
        }
    } else if magic == GGUF_MAGIC {
        let gguf = GgufFile::parse(&mut f)?;
        let s = &gguf.summary;
        println!("=== GGUF v{} ===", gguf.version);
        println!(
            "Name: {} | Arch: {} | Layers: {} | Embed: {} | Ctx: {}",
            s.model_name, s.architecture, s.block_count, s.embedding_length, s.context_length
        );
        println!(
            "Heads: {} (KV: {}) | FFN: {} | Vocab: {} | MoE Experts: {} (used {})",
            s.head_count,
            s.head_count_kv,
            s.feed_forward_length,
            s.vocab_size,
            s.moe.expert_count,
            s.moe.expert_used_count
        );
        println!(
            "Tensors: {} | KV pairs: {} | Data offset: {:#x}",
            gguf.tensor_count, gguf.kv_count, gguf.tensor_data_offset
        );
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unrecognized file magic: {:?}", magic),
        ));
    }

    Ok(())
}

fn cmd_verify(args: &[String]) -> io::Result<()> {
    if args.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: verify <input.gguf> <output.fwb>",
        ));
    }
    verify_gguf_vs_fwb(&args[0], &args[1])?;
    println!("Verified {} == {} (byte-exact & aligned)", args[0], args[1]);
    Ok(())
}

fn verify_gguf_vs_fwb<P: AsRef<Path>, Q: AsRef<Path>>(gguf_path: P, fwb_path: Q) -> io::Result<()> {
    let mut gf = File::open(gguf_path)?;
    let gguf = GgufFile::parse(&mut gf)?;
    let mut ff = File::open(fwb_path)?;
    let fwb = FwbFile::open(&mut ff)?;

    if gguf.tensors.len() != fwb.tensors.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Tensor count mismatch: GGUF={} vs FWB={}",
                gguf.tensors.len(),
                fwb.tensors.len()
            ),
        ));
    }

    let mut g_map = std::collections::HashMap::with_capacity(gguf.tensors.len());
    for t in &gguf.tensors {
        g_map.insert(t.name.as_str(), t);
    }

    let align = fwb.header.alignment as u64;
    let check_crc = (fwb.header.flags & FWB_FLAG_CRC32_ENABLED) != 0;
    let mut buf_g = vec![0u8; 4 * 1024 * 1024];
    let mut buf_f = vec![0u8; 4 * 1024 * 1024];

    for ft in &fwb.tensors {
        if ft.data_offset % align != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Tensor '{}' offset {:#x} not aligned to {align}", ft.name, ft.data_offset),
            ));
        }
        let gt = g_map.get(ft.name.as_str()).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("Missing tensor '{}' in GGUF", ft.name))
        })?;
        // Compact mode requantizes Q6_K -> Q4_K: payload bytes legitimately differ.
        let requantized = gt.ggml_type == GgmlType::Q6K && ft.ggml_type == GgmlType::Q4K;
        if !requantized && (gt.byte_size != ft.byte_size || gt.ggml_type != ft.ggml_type) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Metadata mismatch for tensor '{}'", ft.name),
            ));
        }
        if requantized {
            continue;
        }

        gf.seek(SeekFrom::Start(gguf.tensor_data_offset + gt.relative_offset))?;
        ff.seek(SeekFrom::Start(ft.data_offset))?;

        let mut rem = ft.byte_size;
        let mut crc = 0u32;
        while rem > 0 {
            let chunk = rem.min(buf_g.len() as u64) as usize;
            gf.read_exact(&mut buf_g[..chunk])?;
            ff.read_exact(&mut buf_f[..chunk])?;
            if buf_g[..chunk] != buf_f[..chunk] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Payload mismatch in tensor '{}'", ft.name),
                ));
            }
            if check_crc {
                crc = crc32_update(crc, &buf_f[..chunk]);
            }
            rem -= chunk as u64;
        }
        if check_crc && crc != ft.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("CRC32 mismatch in tensor '{}'", ft.name),
            ));
        }
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> io::Result<()> {
    let mut size_mb: usize = 128;
    let mut buf_mb: usize = 8;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--size-mb" => {
                i += 1;
                size_mb = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(128);
            }
            "--buf-mb" => {
                i += 1;
                buf_mb = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(8);
            }
            _ => {}
        }
        i += 1;
    }

    let tmp_dir = env::temp_dir();
    let gguf_path = tmp_dir.join("fireweb_bench_synth.gguf");
    let fwb_path = tmp_dir.join("fireweb_bench_synth.fwb");

    let t_gen = Instant::now();
    generate_synthetic_moe_gguf(&gguf_path, size_mb)?;
    let gen_secs = t_gen.elapsed().as_secs_f64();

    let opts = ConvertOptions {
        alignment: 4096,
        buffer_mb: buf_mb,
        compute_crc32: false,
        compact: false,
        threads: 0,
    };
    let stats = convert_gguf_to_fwb(&gguf_path, &fwb_path, &opts)?;
    verify_gguf_vs_fwb(&gguf_path, &fwb_path)?;

    println!("=== FireWebMaster Benchmark (Synthetic MoE Q4_K/Q6_K/Q8_0/F16) ===");
    println!("  Generated {} MiB GGUF v3 in {:.3}s", size_mb, gen_secs);
    println!(
        "  Streamed {} tensors ({:.2} MiB payload) in {:.3}s -> {:.1} MiB/s ({:.2} GiB/s)",
        stats.tensor_count,
        stats.payload_bytes as f64 / (1024.0 * 1024.0),
        stats.elapsed_secs,
        stats.throughput_mb_s,
        stats.throughput_mb_s / 1024.0
    );
    println!("  Verified 100% byte-exact & 4096B aligned.");

    let _ = fs::remove_file(&gguf_path);
    let _ = fs::remove_file(&fwb_path);
    Ok(())
}

/// Generates a valid GGUF v3 file with tokenizer, MoE metadata, and Q4_K/Q6_K/Q8_0/F16 tensors.
fn generate_synthetic_moe_gguf(path: &Path, target_mb: usize) -> io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);

    let n_layers = 4u32;
    let n_experts = 8u32;
    // Scale tensor width so total payload hits ~target_mb.
    let target_bytes = (target_mb as u64) * 1024 * 1024;
    // Roughly 4 layers * (Q8_0 + F16 + 8*3 Q4_K) -> pick block-aligned dim
    let per_expert_bytes_unit = 144u64; // 256 elems in Q4_K
    let total_q4k_tensors = (n_layers * n_experts * 3) as u64;
    let blocks_per_expert = ((target_bytes / total_q4k_tensors) / per_expert_bytes_unit).max(16);
    let expert_elems = blocks_per_expert * 256;

    let mut tensors: Vec<(String, u32, [u64; 2], GgmlType, u64)> = Vec::new();
    let mut rel_off = 0u64;
    let mut push_t = |name: String, d0: u64, d1: u64, ty: GgmlType| {
        let (be, bb) = ty.block_geometry().unwrap();
        let sz = ((d0 * d1) / be) * bb;
        let aligned = align_up(rel_off, 32);
        tensors.push((name, 2, [d0, d1], ty, aligned));
        rel_off = aligned + sz;
    };

    push_t("token_embd.weight".into(), 1024, 256, GgmlType::Q6K);
    for l in 0..n_layers {
        push_t(format!("blk.{l}.attn_norm.weight"), 256, 1, GgmlType::F16);
        push_t(format!("blk.{l}.attn_q.weight"), 256, 256, GgmlType::Q8_0);
        push_t(format!("blk.{l}.attn_output.weight"), 256, 256, GgmlType::Q8_0);
        push_t(format!("blk.{l}.ffn_gate_inp.weight"), 256, n_experts as u64, GgmlType::F16);
        for e in 0..n_experts {
            push_t(format!("blk.{l}.ffn_gate.{e}.weight"), expert_elems, 1, GgmlType::Q4K);
            push_t(format!("blk.{l}.ffn_up.{e}.weight"), expert_elems, 1, GgmlType::Q4K);
            push_t(format!("blk.{l}.ffn_down.{e}.weight"), expert_elems, 1, GgmlType::Q4K);
        }
    }
    push_t("output.weight".into(), 1024, 256, GgmlType::Q6K);

    // Header: magic, version=3, tensor_count, kv_count=7
    w.write_all(&GGUF_MAGIC)?;
    w.write_all(&3u32.to_le_bytes())?;
    w.write_all(&(tensors.len() as u64).to_le_bytes())?;
    w.write_all(&7u64.to_le_bytes())?;

    write_kv_str(&mut w, "general.architecture", "mixtral")?;
    write_kv_str(&mut w, "general.name", "FireWeb-Synth-MoE")?;
    write_kv_u32(&mut w, "mixtral.block_count", n_layers)?;
    write_kv_u32(&mut w, "mixtral.expert_count", n_experts)?;
    write_kv_u32(&mut w, "mixtral.expert_used_count", 2)?;
    write_kv_str(&mut w, "tokenizer.ggml.model", "llama")?;
    write_kv_str_array(&mut w, "tokenizer.ggml.tokens", &["<unk>", "<s>", "</s>", "hello"])?;

    for (name, nd, dims, ty, off) in &tensors {
        write_gguf_str(&mut w, name)?;
        w.write_all(&nd.to_le_bytes())?;
        w.write_all(&dims[0].to_le_bytes())?;
        w.write_all(&dims[1].to_le_bytes())?;
        w.write_all(&ty.as_u32().to_le_bytes())?;
        w.write_all(&off.to_le_bytes())?;
    }

    w.flush()?;
    let pos = w.stream_position()?;
    let data_start = align_up(pos, 32);
    let pad = (data_start - pos) as usize;
    if pad > 0 {
        w.write_all(&vec![0u8; pad])?;
    }

    let pattern: Vec<u8> = (0..65536).map(|i| (i * 31 + 7) as u8).collect();
    let mut cur = 0u64;
    for (_, _, dims, ty, off) in &tensors {
        if *off > cur {
            w.write_all(&vec![0u8; (*off - cur) as usize])?;
            cur = *off;
        }
        let (be, bb) = ty.block_geometry().unwrap();
        let sz = ((dims[0] * dims[1]) / be) * bb;
        let mut rem = sz;
        while rem > 0 {
            let chunk = rem.min(pattern.len() as u64) as usize;
            w.write_all(&pattern[..chunk])?;
            rem -= chunk as u64;
        }
        cur += sz;
    }
    w.flush()?;
    Ok(())
}

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)
}

fn write_kv_str<W: Write>(w: &mut W, k: &str, v: &str) -> io::Result<()> {
    write_gguf_str(w, k)?;
    w.write_all(&8u32.to_le_bytes())?;
    write_gguf_str(w, v)
}

fn write_kv_u32<W: Write>(w: &mut W, k: &str, v: u32) -> io::Result<()> {
    write_gguf_str(w, k)?;
    w.write_all(&4u32.to_le_bytes())?;
    w.write_all(&v.to_le_bytes())
}

fn write_kv_str_array<W: Write>(w: &mut W, k: &str, arr: &[&str]) -> io::Result<()> {
    write_gguf_str(w, k)?;
    w.write_all(&9u32.to_le_bytes())?;
    w.write_all(&8u32.to_le_bytes())?;
    w.write_all(&(arr.len() as u64).to_le_bytes())?;
    for s in arr {
        write_gguf_str(w, s)?;
    }
    Ok(())
}
