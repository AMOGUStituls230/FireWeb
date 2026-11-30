//! ~/.FireWeb layout and config persistence (mirrors gui/fireweb_gui.py).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub model: String,
    pub max_tokens: u32,
    pub rep_penalty: f32,
    pub no_repeat_ngram: u32,
    pub max_seq: u32,
    pub threads: u32,
    pub system_prompt: String,
    pub theme: String,        // dark | light | midnight | forest
    pub accent: String,       // "#rrggbb" or ""
    pub background: String,   // "" | file path | "grad:<name>"
    pub agent_dir: String,
    pub agent_mode: String,   // strict | full
    pub max_agent_steps: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: String::new(),
            max_tokens: 512,
            rep_penalty: 1.0,
            no_repeat_ngram: 0,
            max_seq: 4096,
            threads: 0,
            system_prompt: "You are a helpful assistant.".into(),
            theme: "dark".into(),
            accent: String::new(),
            background: String::new(),
            agent_dir: dirs::home_dir()
                .map(|h| h.to_string_lossy().into_owned())
                .unwrap_or_else(|| ".".into()),
            agent_mode: "strict".into(),
            max_agent_steps: 12,
        }
    }
}

#[derive(Clone)]
pub struct Paths {
    pub data: PathBuf,
    pub models: PathBuf,
    pub backgrounds: PathBuf,
    pub chats: PathBuf,
    pub config: PathBuf,
    pub mcp: PathBuf,
}

impl Paths {
    pub fn discover() -> Self {
        let data = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".FireWeb");
        let _ = std::fs::create_dir_all(data.join("models"));
        let _ = std::fs::create_dir_all(data.join("backgrounds"));
        let _ = std::fs::create_dir_all(data.join("chats"));
        Self {
            models: data.join("models"),
            backgrounds: data.join("backgrounds"),
            chats: data.join("chats"),
            config: data.join("config.json"),
            mcp: data.join("mcp.json"),
            data,
        }
    }

    pub fn repo_root() -> Option<PathBuf> {
        // exe dir heuristics: repo layout has crates/ + models/ next to target/
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                // candidate: <repo>/target/release/fireweb-app.exe -> repo = dir/../..
                if let Some(repo) = dir.parent().and_then(|p| p.parent()) {
                    if repo.join("models").is_dir() || repo.join("crates").is_dir() {
                        return Some(repo.to_path_buf());
                    }
                }
                // dev run: cwd may be crate dir or repo root
                for cand in [
                    std::env::current_dir().ok(),
                    dir.parent().map(|p| p.to_path_buf()),
                ]
                .into_iter()
                .flatten()
                {
                    if cand.join("models").is_dir() {
                        return Some(cand);
                    }
                    if let Some(parent) = cand.parent() {
                        if parent.join("models").is_dir() {
                            return Some(parent.to_path_buf());
                        }
                    }
                }
            }
        }
        None
    }

    pub fn load_config(&self) -> Config {
        let mut cfg = Config::default();
        if let Ok(s) = std::fs::read_to_string(&self.config) {
            if let Ok(loaded) = serde_json::from_str::<serde_json::Value>(&s) {
                // merge field-wise so missing keys keep defaults
                if let Some(v) = loaded.get("model").and_then(|v| v.as_str()) {
                    cfg.model = v.to_string();
                }
                if let Some(v) = loaded.get("max_tokens").and_then(|v| v.as_u64()) {
                    cfg.max_tokens = v as u32;
                }
                if let Some(v) = loaded.get("rep_penalty").and_then(|v| v.as_f64()) {
                    cfg.rep_penalty = (v as f32).clamp(1.0, 2.0);
                }
                if let Some(v) = loaded.get("no_repeat_ngram").and_then(|v| v.as_u64()) {
                    cfg.no_repeat_ngram = v as u32;
                }
                if let Some(v) = loaded.get("max_seq").and_then(|v| v.as_u64()) {
                    cfg.max_seq = (v as u32).max(512);
                }
                if let Some(v) = loaded.get("threads").and_then(|v| v.as_u64()) {
                    cfg.threads = v as u32;
                }
                if let Some(v) = loaded.get("system_prompt").and_then(|v| v.as_str()) {
                    cfg.system_prompt = v.to_string();
                }
                if let Some(v) = loaded.get("theme").and_then(|v| v.as_str()) {
                    cfg.theme = v.to_string();
                }
                if let Some(v) = loaded.get("accent").and_then(|v| v.as_str()) {
                    cfg.accent = v.to_string();
                }
                if let Some(v) = loaded.get("background").and_then(|v| v.as_str()) {
                    cfg.background = v.to_string();
                }
                if let Some(v) = loaded.get("agent_dir").and_then(|v| v.as_str()) {
                    cfg.agent_dir = v.to_string();
                }
                if let Some(v) = loaded.get("agent_mode").and_then(|v| v.as_str()) {
                    cfg.agent_mode = v.to_string();
                }
                if let Some(v) = loaded.get("max_agent_steps").and_then(|v| v.as_u64()) {
                    cfg.max_agent_steps = v as u32;
                }
            }
        }
        cfg
    }

    pub fn save_config(&self, cfg: &Config) {
        if let Ok(s) = serde_json::to_string_pretty(cfg) {
            let _ = std::fs::write(&self.config, s);
        }
    }
}
