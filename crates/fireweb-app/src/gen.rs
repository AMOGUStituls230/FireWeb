//! Generation backend: spawn `kern-rust-cuda run <model> --ids ...`.
//! Port of python/fireweb/rust_backend.py `generate_rust`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use regex::Regex;
use std::sync::Mutex;

use crate::engine::find_exe;

/// PID of the currently-running `kern-rust-cuda` child, so the UI can kill
/// it (Stop button). Only one generation runs at a time (single worker).
static CURRENT_PID: Mutex<Option<u32>> = Mutex::new(None);
static STOPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Kill the in-flight generation, if any. `generate` will return an error.
pub fn stop_generation() {
    STOPPED.store(true, std::sync::atomic::Ordering::Relaxed);
    let pid = CURRENT_PID.lock().ok().and_then(|g| *g);
    if let Some(pid) = pid {
        // /T kills the whole tree; kern is a leaf process anyway.
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

/// True if the last generation was killed via `stop_generation`.
pub fn was_stopped() -> bool {
    STOPPED.load(std::sync::atomic::Ordering::Relaxed)
}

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

// ---------------------------------------------------------------------------
// persistent `kern-rust-cuda serve` process — model loads once, requests are
// REQ/OK lines on stdin/stdout. Removes ~1-4s load+JIT+graph-capture per msg.
// ---------------------------------------------------------------------------

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Stdio};

pub struct ServeProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
    pub model: PathBuf,
}

impl ServeProcess {
    /// Spawn `kern serve <model>` and wait for the READY line.
    pub fn spawn_with_threads(model_path: &Path, max_seq: u32, threads: u32) -> Result<Self, String> {
        let exe = kern_exe().ok_or_else(|| {
            "kern-rust-cuda.exe not found".to_string()
        })?;
        let threads = if threads > 0 {
            threads as usize
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
        };
        let mut child = Command::new(&exe)
            .arg("serve")
            .arg(model_path)
            .arg("--seq")
            .arg(max_seq.to_string())
            .arg("--threads")
            .arg(threads.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn serve {}: {e}", exe.display()))?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = child.stdout.take().ok_or("no stdout")?;
        let mut s = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            model: model_path.to_path_buf(),
        };
        s.wait_ready()?;
        Ok(s)
    }

    pub fn spawn(model_path: &Path, max_seq: u32) -> Result<Self, String> {
        Self::spawn_with_threads(model_path, max_seq, 0)
    }

    fn wait_ready(&mut self) -> Result<(), String> {
        // stdout may contain load diagnostics before READY; scan for it.
        let mut line = String::new();
        for _ in 0..100_000 {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("serve read: {e}"))?;
            if n == 0 {
                return Err("serve exited before READY".into());
            }
            if line.trim_end() == "READY" {
                return Ok(());
            }
        }
        Err("serve READY timeout".into())
    }

    /// One request: returns generated ids + server/client tok/s.
    pub fn request(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: u32,
    ) -> Result<(Vec<u32>, Option<f64>), String> {
        self.request_stream(prompt_ids, max_tokens, |_| {})
    }

    /// Streaming request (`SREQ`) with explicit sampling penalties: invokes `on_tok(tid)`
    /// as tokens arrive live, then returns `(all_ids, tok_per_s)`.
    pub fn request_stream<F: FnMut(u32)>(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: u32,
        on_tok: F,
    ) -> Result<(Vec<u32>, Option<f64>), String> {
        self.request_stream_opts(prompt_ids, max_tokens, 1.0, 0, on_tok)
    }

    pub fn request_stream_opts<F: FnMut(u32)>(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: u32,
        rep_penalty: f32,
        no_repeat_ngram: u32,
        mut on_tok: F,
    ) -> Result<(Vec<u32>, Option<f64>), String> {
        STOPPED.store(false, std::sync::atomic::Ordering::Relaxed);
        if let Ok(mut g) = CURRENT_PID.lock() {
            *g = Some(self.child.id());
        }
        let t0 = std::time::Instant::now();
        let ids_arg = prompt_ids
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let req = format!("SREQ {max_tokens} {rep_penalty:.3} {no_repeat_ngram} {ids_arg}\n");
        let res = (|| -> Result<(Vec<u32>, Option<f64>), String> {
            self.stdin
                .write_all(req.as_bytes())
                .and_then(|_| self.stdin.flush())
                .map_err(|e| format!("serve write: {e}"))?;
            let mut line = String::new();
            loop {
                line.clear();
                let n = self
                    .stdout
                    .read_line(&mut line)
                    .map_err(|e| format!("serve read: {e}"))?;
                if n == 0 {
                    return Err("serve closed stdout".into());
                }
                let l = line.trim_end();
                if let Some(tok_s) = l.strip_prefix("TOK ") {
                    if let Ok(tid) = tok_s.trim().parse::<u32>() {
                        on_tok(tid);
                    }
                    continue;
                }
                if let Some(rest) = l.strip_prefix("OK ") {
                    let mut it = rest.split_whitespace();
                    let _n: usize = it.next().unwrap_or("0").parse().unwrap_or(0);
                    let tps = it.next().and_then(|t| t.parse::<f64>().ok());
                    let ids: Vec<u32> = it.filter_map(|t| t.parse::<u32>().ok()).collect();
                    return Ok((ids, tps.filter(|v| *v > 0.0)));
                }
                if let Some(msg) = l.strip_prefix("ERR ") {
                    return Err(format!("serve: {msg}"));
                }
            }
        })();
        if let Ok(mut g) = CURRENT_PID.lock() {
            *g = None;
        }
        let (gen, srv_tps) = res?;
        // Prefer server-measured decode tok/s; fall back to client wall time.
        let tps = srv_tps.or_else(|| {
            if gen.is_empty() {
                None
            } else {
                Some(gen.len() as f64 / t0.elapsed().as_secs_f64().max(1e-6))
            }
        });
        Ok((gen, tps))
    }
}

impl Drop for ServeProcess {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"QUIT\n");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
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

    let child = Command::new(&exe)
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
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", exe.display()))?;

    if let Ok(mut g) = CURRENT_PID.lock() {
        *g = Some(child.id());
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait {}: {e}", exe.display()))?;
    if let Ok(mut g) = CURRENT_PID.lock() {
        *g = None;
    }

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
