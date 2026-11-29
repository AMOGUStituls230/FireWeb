use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::process;
use std::time::Instant;

use fireweb_repack::metrics::analyze_bandwidth_gains;
use fireweb_repack::repack::{gguf_to_fwb, read_fwb_index};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!("  fireweb-repack convert <input.gguf> <output.fwb>");
        eprintln!("  fireweb-repack inspect <file.fwb>");
        eprintln!("  fireweb-repack bench");
        process::exit(1);
    }

    match args[1].as_str() {
        "convert" => {
            if args.len() != 4 {
                eprintln!("Usage: fireweb-repack convert <input.gguf> <output.fwb>");
                process::exit(1);
            }
            let in_file = File::open(&args[2]).expect("Failed to open input GGUF");
            let out_file = File::create(&args[3]).expect("Failed to create output FWB");
            let mut reader = BufReader::with_capacity(256 * 1024, in_file);
            let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
            let t0 = Instant::now();
            let stats = gguf_to_fwb(&mut reader, &mut writer).expect("Conversion failed");
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "Converted {} tensors ({} MoE entries) in {:.3}s ({:.2} GB/s)",
                stats.tensors_converted,
                stats.moe_entries_indexed,
                dt,
                (stats.fwb_data_bytes as f64 / 1e9) / dt.max(1e-6)
            );
            println!(
                "GGUF data: {} B -> FWB data: {} B (total file: {} B, peak buf: {} KB)",
                stats.gguf_data_bytes,
                stats.fwb_data_bytes,
                stats.fwb_total_bytes,
                stats.peak_buffer_bytes / 1024
            );
        }
        "inspect" => {
            if args.len() != 3 {
                eprintln!("Usage: fireweb-repack inspect <file.fwb>");
                process::exit(1);
            }
            let f = File::open(&args[2]).expect("Failed to open FWB");
            let mut reader = BufReader::new(f);
            let idx = read_fwb_index(&mut reader).expect("Failed to read FWB index");
            println!(
                "FWB v{} | tensors: {} | MoE entries: {} | sb_align: {}B | page_align: {}B",
                idx.header.version,
                idx.header.n_tensors,
                idx.header.n_moe_entries,
                idx.header.superblock_align,
                idx.header.page_align
            );
            if let Some(mh) = &idx.moe_header {
                println!(
                    "MoE: {} layers, {} experts, top_k={}, shared={}",
                    mh.n_layers, mh.n_experts, mh.top_k, mh.n_shared_experts
                );
            }
        }
        "bench" => {
            println!("=== FireWebMaster SoA Superblock Bandwidth Analysis ===");
            for r in analyze_bandwidth_gains() {
                println!(
                    "{}: GGUF {}B/blk -> FWB {}B/{}blks | 128B cache lines: {} -> {} ({:.2}x gain) | unaligned loads: {} -> {} | overhead: {:.2}%",
                    r.quant_name,
                    r.gguf_block_bytes,
                    r.fwb_superblock_bytes,
                    r.blocks_per_superblock,
                    r.gguf_cache_line_touches_per_sb,
                    r.fwb_cache_line_touches_per_sb,
                    r.effective_bandwidth_gain,
                    r.gguf_unaligned_loads_per_sb,
                    r.fwb_unaligned_loads_per_sb,
                    r.storage_overhead_pct
                );
            }
        }
        other => {
            eprintln!("Unknown command: {other}");
            process::exit(1);
        }
    }
}
