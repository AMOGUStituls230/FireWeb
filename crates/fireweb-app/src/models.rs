//! Model management: add .fwb/.gguf (auto-convert), HuggingFace GGUF download.
//! Port of the model-manager parts of gui/fireweb_gui.py.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::config::Paths;
use crate::engine::{convert_gguf, find_exe};

#[derive(Debug, Clone)]
pub enum AddOutcome {
    Added(PathBuf),
    Failed(String),
}

/// Add a local .fwb or .gguf path. Returns the installed .fwb path on success.
pub fn add_local_model(paths: &Paths, raw: &str, progress: &dyn Fn(&str)) -> AddOutcome {
    let p = PathBuf::from(raw);
    if !p.exists() {
        return AddOutcome::Failed(format!("not found: {raw}"));
    }
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    match ext.as_str() {
        "fwb" => {
            let target = paths.models.join(p.file_name().unwrap());
            if p != target {
                if let Err(e) = std::fs::copy(&p, &target) {
                    return AddOutcome::Failed(format!("copy failed: {e}"));
                }
            }
            AddOutcome::Added(target)
        }
        "gguf" => {
            progress(&format!("converting {} -> .fwb (may take a while)…", p.display()));
            match convert_local_gguf(paths, &p, progress) {
                Ok(fwb) => AddOutcome::Added(fwb),
                Err(e) => AddOutcome::Failed(format!("convert failed: {e}")),
            }
        }
        _ => AddOutcome::Failed(format!("unsupported file type: {raw}")),
    }
}

fn convert_local_gguf(
    paths: &Paths,
    gguf: &Path,
    progress: &dyn Fn(&str),
) -> Result<PathBuf, String> {
    let out = paths.models.join(format!(
        "{}.fwb",
        gguf.file_stem().unwrap().to_string_lossy()
    ));
    // copy gguf into models dir first so relative names are stable, convert, then delete
    let staged = paths.models.join(gguf.file_name().unwrap());
    if gguf != staged {
        std::fs::copy(gguf, &staged).map_err(|e| format!("copy gguf: {e}"))?;
    }
    let master = find_exe("fireweb-master")
        .ok_or("fireweb-master.exe not found (needed for .gguf conversion)")?;
    progress(&format!("running {} convert …", master.display()));
    convert_gguf(&master, &staged, &out)?;
    let _ = std::fs::remove_file(&staged);
    Ok(out)
}

// ---------------------------------------------------------------------------
// HuggingFace GGUF download
// ---------------------------------------------------------------------------

fn http_get(url: &str) -> Result<ureq::Response, String> {
    ureq::get(url)
        .timeout(std::time::Duration::from_secs(60))
        .call()
        .map_err(|e| format!("GET {url}: {e}"))
}

/// Given a HF URL (repo page or /resolve/ file), pick a GGUF file and download it.
/// Prefers Q4_K_M, then any *.gguf containing "Q4", then first .gguf.
pub fn hf_download(
    paths: &Paths,
    url: &str,
    progress: &dyn Fn(&str),
) -> Result<PathBuf, String> {
    let url = url.trim();
    if url.is_empty() {
        return Err("empty url".into());
    }
    let file_url = resolve_hf_file(url)?;
    progress(&format!("downloading {file_url}"));
    let resp = http_get(&file_url)?;
    let fname = file_url
        .rsplit('/')
        .next()
        .unwrap_or("model.gguf")
        .split('?')
        .next()
        .unwrap_or("model.gguf");
    let dest = paths.data.join("downloads").join(fname);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let mut reader = resp.into_reader();
    let mut out = std::fs::File::create(&dest).map_err(|e| format!("create {}: {e}", dest.display()))?;
    let mut buf = [0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                out.write_all(&buf[..n]).map_err(|e| format!("write: {e}"))?;
                total += n as u64;
                if total % (64 << 20) < (1 << 20) {
                    progress(&format!("downloaded {:.1} GB…", total as f64 / 1e9));
                }
            }
            Err(e) => return Err(format!("read: {e}")),
        }
    }
    out.flush().ok();
    Ok(dest)
}

fn resolve_hf_file(url: &str) -> Result<String, String> {
    // Direct resolve URL already pointing at a file
    let path_only = url.split('?').next().unwrap_or(url);
    if url.contains("/resolve/") && path_only.to_lowercase().ends_with(".gguf") {
        return Ok(url.to_string());
    }
    if path_only.to_lowercase().ends_with(".gguf") && url.contains("huggingface.co") {
        // e.g. https://huggingface.co/user/repo/blob/main/x.gguf -> resolve
        if let Some(pos) = url.find("/blob/") {
            let mut u = url[..pos].to_string();
            u = u.replacen("/blob/", "/resolve/", 1);
            return Ok(u);
        }
    }
    // Repo page: https://huggingface.co/<user>/<repo>[/tree/<rev>]
    let trimmed = url.trim_end_matches('/');
    let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    // find "huggingface.co" then user, repo
    let mut idx = None;
    for (i, p) in parts.iter().enumerate() {
        if *p == "huggingface.co" {
            idx = Some(i);
            break;
        }
    }
    let i = idx.ok_or("not a huggingface.co URL")?;
    if parts.len() < i + 3 {
        return Err("URL must be https://huggingface.co/<user>/<repo>[/...]".into());
    }
    let user = parts[i + 1];
    let repo = parts[i + 2];
    let api = format!("https://huggingface.co/api/models/{user}/{repo}");
    let resp = http_get(&api)?;
    let v: Value = serde_json::from_str(&resp.into_string().unwrap_or_default())
        .map_err(|e| format!("parse HF api: {e}"))?;
    let siblings = v
        .get("siblings")
        .and_then(|s| s.as_array())
        .ok_or("no siblings in HF api response")?;
    let mut ggufs: Vec<String> = siblings
        .iter()
        .filter_map(|s| s.get("rfilename").and_then(|r| r.as_str()))
        .filter(|r| r.to_lowercase().ends_with(".gguf"))
        .map(|r| r.to_string())
        .collect();
    if ggufs.is_empty() {
        return Err("repo has no .gguf files".into());
    }
    ggufs.sort();
    let pick = ggufs
        .iter()
        .find(|f| f.contains("Q4_K_M"))
        .or_else(|| ggufs.iter().find(|f| f.contains("Q4")))
        .or_else(|| ggufs.first())
        .unwrap()
        .clone();
    Ok(format!(
        "https://huggingface.co/{user}/{repo}/resolve/main/{pick}"
    ))
}

/// Full HF flow: download gguf -> convert -> delete gguf.
pub fn hf_add_model(paths: &Paths, url: &str, progress: &dyn Fn(&str)) -> AddOutcome {
    let gguf = match hf_download(paths, url, progress) {
        Ok(p) => p,
        Err(e) => return AddOutcome::Failed(e),
    };
    match convert_local_gguf(paths, &gguf, progress) {
        Ok(fwb) => {
            let _ = std::fs::remove_file(&gguf);
            AddOutcome::Added(fwb)
        }
        Err(e) => {
            // keep the gguf so user can retry conversion manually
            AddOutcome::Failed(format!("convert failed (gguf kept at {}): {e}", gguf.display()))
        }
    }
}
