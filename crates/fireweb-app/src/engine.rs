//! Locate external engine binaries (kern-rust-cuda, fireweb-master) and scan models.

use std::path::{Path, PathBuf};

use crate::config::Paths;

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub name: String,
    pub path: PathBuf,
    pub size_gb: f64,
    pub repo: bool,
}

pub fn find_exe(name: &str) -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    // env override: FIREWEB_KERN_RUST_CUDA / FIREWEB_FIREWEB_MASTER
    let env_key = format!("FIREWEB_{}", name.to_uppercase().replace('-', "_"));
    if let Ok(v) = std::env::var(&env_key) {
        cands.push(PathBuf::from(v));
    }
    // next to the running exe (frozen-style layout)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cands.push(dir.join(name));
            cands.push(dir.join(format!("{name}.exe")));
        }
    }
    // ~/.FireWeb/bin
    if let Some(home) = dirs::home_dir() {
        let bin = home.join(".FireWeb").join("bin");
        cands.push(bin.join(name));
        cands.push(bin.join(format!("{name}.exe")));
    }
    // repo target/release
    if let Some(repo) = Paths::repo_root() {
        cands.push(repo.join("target").join("release").join(name));
        cands.push(repo.join("target").join("release").join(format!("{name}.exe")));
        cands.push(repo.join("target").join("debug").join(name));
        cands.push(repo.join("target").join("debug").join(format!("{name}.exe")));
    }
    for c in &cands {
        if c.exists() {
            return Some(c.clone());
        }
    }
    // PATH lookup
    which(name).or_else(|| which(&format!("{name}.exe")))
}

fn which(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
        #[cfg(windows)]
        {
            let cand = dir.join(format!("{name}.exe"));
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn scan_models(paths: &Paths) -> Vec<ModelInfo> {
    let mut out: Vec<ModelInfo> = Vec::new();
    let mut push = |p: PathBuf, repo: bool, out: &mut Vec<ModelInfo>| {
        if p.extension().and_then(|e| e.to_str()) != Some("fwb") {
            return;
        }
        if out.iter().any(|m| m.path == p) {
            return;
        }
        let size = std::fs::metadata(&p).map(|m| m.len() as f64 / 1e9).unwrap_or(0.0);
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        out.push(ModelInfo {
            name: if repo { format!("{stem} (repo)") } else { stem },
            path: p,
            size_gb: size,
            repo,
        });
    };
    if let Ok(rd) = std::fs::read_dir(&paths.models) {
        let mut v: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        v.sort();
        for p in v {
            push(p, false, &mut out);
        }
    }
    if let Some(repo) = Paths::repo_root() {
        let rmodels = repo.join("models");
        if let Ok(rd) = std::fs::read_dir(&rmodels) {
            let mut v: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            v.sort();
            for p in v {
                push(p, true, &mut out);
            }
        }
    }
    out
}

/// Port of python `convert_gguf`: run `fireweb-master convert in.gguf out.fwb`.
pub fn convert_gguf(master: &Path, gguf: &Path, out: &Path) -> Result<(), String> {
    let status = std::process::Command::new(master)
        .arg("convert")
        .arg(gguf)
        .arg(out)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .status()
        .map_err(|e| format!("spawn fireweb-master: {e}"))?;
    if !status.success() {
        return Err(format!("fireweb-master convert exited with {status}"));
    }
    Ok(())
}
