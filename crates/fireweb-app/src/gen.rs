//! Generation backend: spawn `kern-rust-cuda run <model> --ids ...`.
//! Port of python/fireweb/rust_backend.py `generate_rust`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use regex::Regex;

use crate::engine::find_exe;

fn ids_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^ids:\s*\[([0-9,\s]*)\]").unwrap())
}

fn toks_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([0-9.]+)\s*tok/s").unwrap())
}

#[derive(Debug)]
pub struct GenOutput {
    pub gen_ids: Vec<u32>,
    pub raw: String,
    pub tok_per_s: Option<f64>,
}

pub fn kern_exe() -> Option<PathBuf> {
    find_exe("kern-rust-cuda")
}

/// Blocking call — run on a worker thread.
pub fn generate(
    model_path: &Path,
    prompt_ids: &[u32],
    max_tokens: u32,
) -> Result<GenOutput, String> {
    let exe = kern_exe().ok_or_else(|| {
        "kern-rust-cuda.exe not found (set FIREWEB_KERN_RUST_CUDA or put it next to the app / in target/release)".to_string()
    })?;
    let max_seq = std::cmp::max(512, prompt_ids.len() as u32 + max_tokens + 64);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    let ids_arg = prompt_ids
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");

    let out = Command::new(&exe)
        .arg("run")
        .arg(model_path)
        .arg("--ids")
        .arg(&ids_arg)
        .arg("--tokens")
        .arg(max_tokens.to_string())
        .arg("--seq")
        .arg(max_seq.to_string())
        .arg("--threads")
        .arg(threads.to_string())
        .arg("--rep-penalty")
        .arg("1.0")
        .arg("--no-repeat-ngram")
        .arg("0")
        .output()
        .map_err(|e| format!("spawn {}: {e}", exe.display()))?;

    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        return Err(format!(
            "kern-rust-cuda failed (rc={:?}):\n{stdout}\n{stderr}",
            out.status.code()
        ));
    }
    let m = ids_re()
        .captures(&stdout)
        .ok_or_else(|| format!("kern-rust-cuda produced no `ids:` line:\n{stdout}"))?;
    let gen_ids: Vec<u32> = m
        .get(1)
        .unwrap()
        .as_str()
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    let tok_per_s = toks_re()
        .captures(&stdout)
        .and_then(|c| c.get(1))
        .and_then(|g| g.as_str().parse::<f64>().ok());
    Ok(GenOutput {
        gen_ids,
        raw: stdout,
        tok_per_s,
    })
}
