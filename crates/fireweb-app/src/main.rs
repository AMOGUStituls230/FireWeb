//! FireWeb App — native desktop GUI (eframe/egui) for the FireWeb CUDA engine.
//! Rust port of gui/fireweb_gui.py (NiceGUI): chat, agent+MCP, model manager,
//! settings/themes/backgrounds.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use eframe::egui;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use fireweb_app::config::{Config, Paths};
use fireweb_app::engine::{self, ModelInfo};
use fireweb_app::gen;
use fireweb_app::models;
use fireweb_app::tokenizer::{ChatMsg, FwbTokenizer, SharedTokenizer};
use fireweb_app::tools::{
    self, is_dangerous, load_mcp_config, McpClient, McpServerCfg, McpToolEntry, SharedMcp,
};

// ---------------------------------------------------------------------------
// messages worker -> UI
// ---------------------------------------------------------------------------

enum Msg {
    Status(String),
    ChatDelta { sid: String, text: String },
    ChatDone { sid: String, res: Result<(String, Option<f64>), String> },
    AgentLog(String),
    AgentDone,
    ModelOpDone(Result<PathBuf, String>),
    McpDone {
        name: String,
        result: Result<(SharedMcp, Vec<Value>), String>,
    },
    Vram(String),
    Approval { desc: String, respond: Sender<bool> },
}

// ---------------------------------------------------------------------------
// worker: owns tokenizer cache + runs blocking jobs
// ---------------------------------------------------------------------------

enum Job {
    Chat {
        sid: String,
        model: PathBuf,
        history: Vec<ChatMsg>,
        max_tokens: u32,
        rep_penalty: f32,
        no_repeat_ngram: u32,
        max_seq: u32,
        threads: u32,
        ui: Sender<Msg>,
    },
    Agent {
        model: PathBuf,
        task: String,
        workdir: PathBuf,
        mode: String,
        max_steps: u32,
        mcp_tools: Vec<McpToolEntry>,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        ui: Sender<Msg>,
    },
}

struct Worker {
    toks: HashMap<String, SharedTokenizer>,
    serve: Option<gen::ServeProcess>,
    serve_seq: u32,
    serve_threads: u32,
}

impl Worker {
    /// Generate via persistent `kern serve` process (model stays loaded,
    /// KV prefix is reused across turns). Respawns if model/ctx/threads change.
    fn generate(&mut self, model: &PathBuf, ids: &[u32], max_tokens: u32) -> Result<gen::GenOutput, String> {
        self.generate_stream(model, ids, max_tokens, 1.0, 0, 4096, 0, |_| {})
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_stream<F: FnMut(&[u32])>(
        &mut self,
        model: &PathBuf,
        ids: &[u32],
        max_tokens: u32,
        rep_penalty: f32,
        no_repeat_ngram: u32,
        cfg_seq: u32,
        threads: u32,
        mut on_chunk: F,
    ) -> Result<gen::GenOutput, String> {
        // Default to >=4096 KV slots so normal multi-turn chats keep the server
        // alive & reuse prefix KV instead of respawning after 512 tokens.
        let need_seq = std::cmp::max(cfg_seq.max(512), ids.len() as u32 + max_tokens + 64);
        let need_respawn = match &self.serve {
            Some(s) => {
                s.model != *model || need_seq > self.serve_seq || threads != self.serve_threads
            }
            None => true,
        };
        if need_respawn {
            self.serve = None; // Drop kills the old process
            let s = gen::ServeProcess::spawn_with_threads(model, need_seq, threads)?;
            self.serve_seq = need_seq;
            self.serve_threads = threads;
            self.serve = Some(s);
        }
        let mut acc: Vec<u32> = Vec::with_capacity(max_tokens as usize);
        let first = {
            let mut cb = |tid: u32| {
                acc.push(tid);
                if acc.len() % 4 == 0 || acc.len() <= 2 {
                    on_chunk(&acc);
                }
            };
            self.serve.as_mut().unwrap().request_stream_opts(
                ids,
                max_tokens,
                rep_penalty,
                no_repeat_ngram,
                &mut cb,
            )
        };
        let (gen_ids, tok_per_s) = match first {
            Ok(v) => v,
            Err(e) => {
                if gen::was_stopped() {
                    return Err(format!("stopped: {e}"));
                }
                // serve died (crashed) — respawn once and retry
                self.serve = None;
                let s = gen::ServeProcess::spawn_with_threads(model, need_seq, threads)?;
                self.serve_seq = need_seq;
                self.serve_threads = threads;
                self.serve = Some(s);
                acc.clear();
                let mut cb = |tid: u32| {
                    acc.push(tid);
                    if acc.len() % 4 == 0 || acc.len() <= 2 {
                        on_chunk(&acc);
                    }
                };
                self.serve
                    .as_mut()
                    .unwrap()
                    .request_stream_opts(ids, max_tokens, rep_penalty, no_repeat_ngram, &mut cb)
                    .map_err(|e2| format!("{e}; retry: {e2}"))?
            }
        };
        Ok(gen::GenOutput {
            gen_ids,
            raw: String::new(),
            tok_per_s,
        })
    }
}

// Persistent worker thread created in App::new.
struct WorkerHandle {
    tx: Sender<Job>,
}

impl Worker {
    fn tok(&mut self, model: &PathBuf) -> Result<SharedTokenizer, String> {
        let key = model.to_string_lossy().into_owned();
        if let Some(t) = self.toks.get(&key) {
            return Ok(t.clone());
        }
        let t = FwbTokenizer::from_fwb(model)
            .map_err(|e| format!("tokenizer load failed for {}: {e}", model.display()))?;
        let t = Arc::new(t);
        self.toks.insert(key, t.clone());
        Ok(t)
    }
}

fn spawn_worker() -> WorkerHandle {
    let (tx, rx) = channel::<Job>();
    std::thread::spawn(move || {
        let mut w = Worker {
            toks: HashMap::new(),
            serve: None,
            serve_seq: 0,
            serve_threads: 0,
        };
        while let Ok(job) = rx.recv() {
            match job {
                Job::Chat {
                    sid,
                    model,
                    history,
                    max_tokens,
                    rep_penalty,
                    no_repeat_ngram,
                    max_seq,
                    threads,
                    ui,
                } => {
                    let res = (|| -> Result<(String, Option<f64>), String> {
                        let tok = w.tok(&model)?;
                        let ids = tok.chat_template_ids(&history, true, false);
                        if ids.is_empty() {
                            return Err("empty prompt ids".into());
                        }
                        let sid_c = sid.clone();
                        let ui_c = ui.clone();
                        let tok_c = tok.clone();
                        let out = w.generate_stream(
                            &model,
                            &ids,
                            max_tokens,
                            rep_penalty,
                            no_repeat_ngram,
                            max_seq,
                            threads,
                            |acc| {
                                let text = tok_c.decode(acc, true);
                                let _ = ui_c.send(Msg::ChatDelta {
                                    sid: sid_c.clone(),
                                    text,
                                });
                            },
                        )?;
                        let text = tok.decode(&out.gen_ids, true);
                        Ok((text, out.tok_per_s))
                    })();
                    let _ = ui.send(Msg::ChatDone { sid, res });
                }
                Job::Agent {
                    model,
                    task,
                    workdir,
                    mode,
                    max_steps,
                    mcp_tools,
                    cancel,
                    ui,
                } => {
                    run_agent(&mut w, &model, &task, &workdir, &mode, max_steps, &mcp_tools, &cancel, &ui);
                    let _ = ui.send(Msg::AgentDone);
                }
            }
        }
    });
    WorkerHandle { tx }
}

fn log(ui: &Sender<Msg>, s: impl Into<String>) {
    let _ = ui.send(Msg::AgentLog(s.into()));
}

fn run_agent(
    w: &mut Worker,
    model: &PathBuf,
    task: &str,
    workdir: &PathBuf,
    mode: &str,
    max_steps: u32,
    mcp_tools: &[McpToolEntry],
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    ui: &Sender<Msg>,
) {
    let tool_names: Vec<String> = tools::LOCAL_TOOL_NAMES
        .iter()
        .map(|s| s.to_string())
        .chain(mcp_tools.iter().map(|t| t.full_name.clone()))
        .collect();
    let sys_prompt = tools::AGENT_SYSTEM.replace("{tools}", &tool_names.join(", "));
    let mut history: Vec<ChatMsg> = vec![
        ChatMsg {
            role: "system".into(),
            content: sys_prompt,
        },
        ChatMsg {
            role: "user".into(),
            content: task.to_string(),
        },
    ];

    let mut finished = false;
    for step in 0..max_steps {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            log(ui, "\n(stopped by user)".to_string());
            break;
        }
        let res: Result<bool, String> = (|| {
            let tok = w.tok(model)?;
            let ids = tok.chat_template_ids(&history, true, false);
            if ids.is_empty() {
                return Err("empty prompt ids".into());
            }
            let out = w.generate(model, &ids, 700)?;
            let text = tok.decode(&out.gen_ids, true);

            // append assistant + show tail of history
            history.push(ChatMsg {
                role: "assistant".into(),
                content: text.clone(),
            });
            let tail: Vec<String> = history
                .iter()
                .rev()
                .take(4)
                .rev()
                .enumerate()
                .map(|(i, m)| format!("[{}] {}: {}", i, m.role, &m.content[..m.content.len().min(300)]))
                .collect();
            log(ui, format!("--- step {} ---\n{}", step + 1, tail.join("\n")));

            let Some(call) = tools::parse_tool_call(&text) else {
                history.push(ChatMsg {
                    role: "user".into(),
                    content: "No tool call found. Reply with a tool call or {\"tool\":\"done\"}.".into(),
                });
                return Ok(false);
            };
            let tname = call.get("tool").and_then(|t| t.as_str()).unwrap_or("").to_string();
            let targs = call.get("args").cloned().unwrap_or(Value::Null);
            if tname == "done" {
                let summary = targs
                    .get("summary")
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                log(ui, format!("\nDONE: {summary}"));
                return Ok(true);
            }
            let needs_approval = mode == "strict" && is_dangerous(&tname);
            if needs_approval {
                let desc = format!("{} {}", tname, serde_json::to_string(&targs).unwrap_or_default());
                let desc: String = desc.chars().take(300).collect();
                let (tx, rx) = channel::<bool>();
                let _ = ui.send(Msg::Approval {
                    desc,
                    respond: tx,
                });
                let ok = rx.recv().unwrap_or(false);
                if !ok {
                    history.push(ChatMsg {
                        role: "user".into(),
                        content: format!("User DENIED tool {tname}. Choose another approach or finish."),
                    });
                    return Ok(false);
                }
            }
            let result = tools::exec_tool(&tname, &targs, workdir, mcp_tools);
            let result: String = result.chars().take(12000).collect();
            history.push(ChatMsg {
                role: "user".into(),
                content: format!("[tool {tname} result]\n{result}"),
            });
            Ok(false)
        })();
        match res {
            Ok(done) => {
                if done {
                    finished = true;
                    break;
                }
            }
            Err(e) => {
                log(ui, format!("agent error: {e}"));
                break;
            }
        }
    }
    if !finished {
        log(ui, "\n(step limit reached)".to_string());
    }
}

// ---------------------------------------------------------------------------
// UI state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Chat,
    Agent,
    Mcp,
    Models,
    Settings,
}

// ---------------------------------------------------------------------------
// chat sessions
// ---------------------------------------------------------------------------

#[derive(Clone, Serialize, Deserialize)]
struct ChatEntry {
    role: String,
    content: String,
    #[serde(default)]
    tok_s: Option<f64>,
}

#[derive(Clone, Serialize, Deserialize)]
struct ChatSession {
    id: String,
    title: String,
    #[serde(default)]
    msgs: Vec<ChatEntry>,
    #[serde(skip)]
    busy: bool,
}

impl ChatSession {
    fn new() -> Self {
        Self {
            id: format!("chat-{}", std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)),
            title: "New chat".into(),
            msgs: Vec::new(),
            busy: false,
        }
    }

    fn path(&self, dir: &std::path::Path) -> PathBuf {
        dir.join(format!("{}.json", self.id))
    }

    fn save(&self, dir: &std::path::Path) {
        if let Ok(s) = serde_json::to_string(self) {
            let _ = std::fs::write(self.path(dir), s);
        }
    }

    fn load_all(dir: &std::path::Path) -> Vec<Self> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) != Some("json") {
                    continue;
                }
                if let Ok(s) = std::fs::read_to_string(&p) {
                    if let Ok(sess) = serde_json::from_str::<ChatSession>(&s) {
                        out.push(sess);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out.reverse(); // newest first
        out
    }

    fn delete(&self, dir: &std::path::Path) {
        let _ = std::fs::remove_file(self.path(dir));
    }
}

struct McpServerUi {
    cfg: McpServerCfg,
    status: String, // "starting" | "ok (N tools)" | "error: ..."
    client: Option<SharedMcp>,
    tools: Vec<Value>,
}

struct App {
    paths: Paths,
    cfg: Config,
    worker: WorkerHandle,
    ui_tx: Sender<Msg>,
    ui_rx: Receiver<Msg>,

    tab: Tab,
    models: Vec<ModelInfo>,
    model_filter: String,

    // chat
    sessions: Vec<ChatSession>,
    active_chat: usize,
    chat_input: String,
    chat_busy: bool,
    pending_files: Vec<(String, String)>, // (name, content)
    last_tok_s: Option<f64>,
    chat_rename: Option<usize>, // session idx being renamed
    chat_params_open: bool,

    // agent
    agent_task: String,
    agent_log: String,
    agent_busy: bool,
    agent_cancel: Arc<std::sync::atomic::AtomicBool>,
    pending_approvals: Vec<(String, Sender<bool>)>,

    // mcp
    mcp_servers: Vec<McpServerUi>,

    // models tab
    model_path_input: String,
    hf_url_input: String,
    op_log: String,

    // settings
    theme_sel: String,
    accent_input: String,
    max_tokens: u32,
    agent_steps: u32,
    agent_mode_sel: String,
    agent_dir_input: String,
    bg_preset: String,
    bg_path_input: String,

    // status
    engine_ok: bool,
    master_ok: bool,
    vram: String,
    status_msg: String,
    bg_tex: Option<egui::TextureHandle>,
    bg_key: String,
}

// ---------------------------------------------------------------------------
// themes
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Theme {
    #[allow(dead_code)]
    name: &'static str,
    bg: egui::Color32,        // window background
    panel: egui::Color32,     // panels / cards
    sidebar: egui::Color32,   // sidebar bg
    fg: egui::Color32,        // primary text
    muted: egui::Color32,     // secondary text
    faint: egui::Color32,     // hints / placeholders
    border: egui::Color32,    // strokes / separators
    accent: egui::Color32,    // default accent
    user_bubble: egui::Color32,
    bot_bubble: egui::Color32,
    code_bg: egui::Color32,
    dark: bool,
}

fn theme(name: &str) -> Theme {
    let c = |r: u8, g: u8, b: u8| egui::Color32::from_rgb(r, g, b);
    match name {
        "light" => Theme {
            name: "light",
            bg: c(0xf4, 0xf5, 0xf9),
            panel: c(0xff, 0xff, 0xff),
            sidebar: c(0xeb, 0xec, 0xf2),
            fg: c(0x1d, 0x22, 0x32),
            muted: c(0x55, 0x5f, 0x75),
            faint: c(0x94, 0x9c, 0xae),
            border: c(0xd8, 0xda, 0xe4),
            accent: c(0x4a, 0x55, 0xe0),
            user_bubble: c(0xe3, 0xe5, 0xff),
            bot_bubble: c(0xf7, 0xf7, 0xf7),
            code_bg: c(0xee, 0xef, 0xf5),
            dark: false,
        },
        "midnight" => Theme {
            name: "midnight",
            bg: c(0x07, 0x0c, 0x18),
            panel: c(0x0e, 0x16, 0x2b),
            sidebar: c(0x0a, 0x12, 0x22),
            fg: c(0xdc, 0xe6, 0xff),
            muted: c(0x7f, 0x8d, 0xb3),
            faint: c(0x4d, 0x58, 0x7a),
            border: c(0x1e, 0x2b, 0x4a),
            accent: c(0x4d, 0xa3, 0xff),
            user_bubble: c(0x1b, 0x3a, 0x6b),
            bot_bubble: c(0x14, 0x20, 0x38),
            code_bg: c(0x0a, 0x12, 0x24),
            dark: true,
        },
        "forest" => Theme {
            name: "forest",
            bg: c(0x0b, 0x14, 0x11),
            panel: c(0x12, 0x1f, 0x1a),
            sidebar: c(0x0e, 0x1a, 0x15),
            fg: c(0xda, 0xf0, 0xe2),
            muted: c(0x7b, 0xa3, 0x94),
            faint: c(0x4a, 0x6d, 0x61),
            border: c(0x1f, 0x33, 0x2a),
            accent: c(0x3e, 0xcf, 0x8e),
            user_bubble: c(0x12, 0x38, 0x28),
            bot_bubble: c(0x14, 0x26, 0x1e),
            code_bg: c(0x0a, 0x18, 0x13),
            dark: true,
        },
        "ember" => Theme {
            name: "ember",
            bg: c(0x12, 0x0d, 0x0a),
            panel: c(0x1d, 0x13, 0x10),
            sidebar: c(0x17, 0x10, 0x0d),
            fg: c(0xf5, 0xe6, 0xda),
            muted: c(0xb3, 0x8d, 0x7d),
            faint: c(0x7d, 0x5c, 0x4e),
            border: c(0x36, 0x24, 0x1c),
            accent: c(0xff, 0x8a, 0x4c),
            user_bubble: c(0x4d, 0x26, 0x14),
            bot_bubble: c(0x26, 0x19, 0x15),
            code_bg: c(0x14, 0x0e, 0x0b),
            dark: true,
        },
        _ => Theme {
            name: "dark",
            bg: c(0x0d, 0x0f, 0x14),
            panel: c(0x15, 0x18, 0x21),
            sidebar: c(0x11, 0x13, 0x1a),
            fg: c(0xe8, 0xea, 0xf0),
            muted: c(0x8d, 0x95, 0xaa),
            faint: c(0x5a, 0x62, 0x78),
            border: c(0x24, 0x28, 0x36),
            accent: c(0x8b, 0x7c, 0xff),
            user_bubble: c(0x2a, 0x24, 0x55),
            bot_bubble: c(0x1b, 0x1e, 0x2a),
            code_bg: c(0x0a, 0x0c, 0x12),
            dark: true,
        },
    }
}

fn theme_names() -> &'static [&'static str] {
    &["dark", "midnight", "forest", "ember", "light"]
}

fn parse_hex(s: &str) -> Option<egui::Color32> {
    let s = s.trim().trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some(egui::Color32::from_rgb(r, g, b))
}

fn gradient_image(name: &str) -> egui::ColorImage {
    let (c1, c2) = match name {
        "sunset" => (
            egui::Color32::from_rgb(0x2b, 0x0f, 0x3a),
            egui::Color32::from_rgb(0xff, 0x7e, 0x5f),
        ),
        "ocean" => (
            egui::Color32::from_rgb(0x06, 0x2a, 0x4a),
            egui::Color32::from_rgb(0x3a, 0xc6, 0xff),
        ),
        "forest" => (
            egui::Color32::from_rgb(0x0a, 0x1f, 0x14),
            egui::Color32::from_rgb(0x2e, 0xb8, 0x7a),
        ),
        _ => (
            egui::Color32::from_rgb(0x1a, 0x0f, 0x33),
            egui::Color32::from_rgb(0x4a, 0x2c, 0xa8),
        ), // aurora
    };
    let w = 256usize;
    let h = 256usize;
    let mut img = egui::ColorImage::new([w, h], egui::Color32::BLACK);
    for y in 0..h {
        for x in 0..w {
            let t = (x as f32 + y as f32) / (w + h) as f32;
            let r = (c1.r() as f32 + (c2.r() as f32 - c1.r() as f32) * t) as u8;
            let g = (c1.g() as f32 + (c2.g() as f32 - c1.g() as f32) * t) as u8;
            let b = (c1.b() as f32 + (c2.b() as f32 - c1.b() as f32) * t) as u8;
            img[(x, y)] = egui::Color32::from_rgb(r, g, b);
        }
    }
    img
}

/// Minimal markdown renderer: ``` fenced code blocks, `inline code`,
/// **bold**, headings (#..####), and bullet lists get light styling.
fn render_markdown(ui: &mut egui::Ui, text: &str, t: Theme) {
    let mut in_code = false;
    let mut code_buf = String::new();
    let mut para: Vec<String> = Vec::new();

    fn flush_para(ui: &mut egui::Ui, para: &mut Vec<String>, t: Theme) {
        if para.is_empty() {
            return;
        }
        let joined = para.join("\n");
        para.clear();
        render_inline(ui, &joined, t);
        ui.add_space(2.0);
    }

    fn flush_code(ui: &mut egui::Ui, buf: &mut String, t: Theme) {
        if buf.is_empty() {
            return;
        }
        let code = std::mem::take(buf);
        egui::Frame::NONE
            .fill(t.code_bg)
            .stroke(egui::Stroke::new(1.0_f32, t.border))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(code.trim_end()).monospace().size(12.5),
                    )
                    .wrap(),
                );
            });
        ui.add_space(4.0);
    }

    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            if in_code {
                flush_code(ui, &mut code_buf, t);
                in_code = false;
            } else {
                flush_para(ui, &mut para, t);
                in_code = true;
            }
            continue;
        }
        if in_code {
            code_buf.push_str(line);
            code_buf.push('\n');
            continue;
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            flush_para(ui, &mut para, t);
            continue;
        }
        // headings
        let hashes = trimmed.chars().take_while(|c| *c == '#').count();
        if (1..=4).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
            flush_para(ui, &mut para, t);
            let body = trimmed[hashes..].trim();
            ui.label(
                egui::RichText::new(body)
                    .strong()
                    .size(match hashes {
                        1 => 18.0,
                        2 => 16.0,
                        _ => 14.5,
                    })
                    .color(t.fg),
            );
            continue;
        }
        para.push(trimmed.to_string());
    }
    if in_code {
        flush_code(ui, &mut code_buf, t);
    }
    flush_para(ui, &mut para, t);
}

/// Inline formatting inside a paragraph: `code` spans and **bold**.
fn render_inline(ui: &mut egui::Ui, text: &str, t: Theme) {
    // Split on `code` spans first; bold handled per segment.
    let mut rest = text;
    let mut buf = String::new();
    let mut job: Vec<(String, bool, bool)> = Vec::new(); // (text, code, bold)

    while let Some(start) = rest.find('`') {
        if start > 0 {
            buf.push_str(&rest[..start]);
        }
        let after = &rest[start + 1..];
        if let Some(end) = after.find('`') {
            if !buf.is_empty() {
                job.push((std::mem::take(&mut buf), false, false));
            }
            job.push((after[..end].to_string(), true, false));
            rest = &after[end + 1..];
        } else {
            buf.push('`');
            rest = after;
        }
    }
    buf.push_str(rest);
    if !buf.is_empty() {
        job.push((buf, false, false));
    }

    // Now split non-code segments on **bold**
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for (seg, is_code, _) in job {
            if is_code {
                ui.label(
                    egui::RichText::new(seg)
                        .monospace()
                        .size(12.5)
                        .background_color(t.code_bg)
                        .color(t.fg),
                );
                continue;
            }
            let mut s = seg.as_str();
            while !s.is_empty() {
                if let Some(bs) = s.find("**") {
                    if bs > 0 {
                        ui.label(egui::RichText::new(&s[..bs]).color(t.fg));
                    }
                    let after = &s[bs + 2..];
                    if let Some(be) = after.find("**") {
                        ui.label(
                            egui::RichText::new(&after[..be])
                                .strong()
                                .color(t.fg),
                        );
                        s = &after[be + 2..];
                    } else {
                        ui.label(egui::RichText::new("**").color(t.fg));
                        s = after;
                    }
                } else {
                    ui.label(egui::RichText::new(s).color(t.fg));
                    break;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// app
// ---------------------------------------------------------------------------

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let paths = Paths::discover();
        let cfg = paths.load_config();
        let (ui_tx, ui_rx) = channel::<Msg>();
        let worker = spawn_worker();

        let engine_ok = gen::kern_exe().is_some();
        let master_ok = engine::find_exe("fireweb-master").is_some();

        // vram poller
        {
            let tx = ui_tx.clone();
            std::thread::spawn(move || loop {
                if let Ok(out) = std::process::Command::new("nvidia-smi")
                    .args([
                        "--query-gpu=memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ])
                    .output()
                {
                    if out.status.success() {
                        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                        let _ = tx.send(Msg::Vram(s));
                    }
                }
                std::thread::sleep(std::time::Duration::from_secs(3));
            });
        }

        // mcp autostart
        {
            let tx = ui_tx.clone();
            let mcp_path = paths.mcp.clone();
            std::thread::spawn(move || {
                for srv in load_mcp_config(&mcp_path) {
                    let tx2 = tx.clone();
                    let name = srv.name.clone();
                    std::thread::spawn(move || {
                        let result = McpClient::spawn(&srv.name, &srv.command, &srv.args, &srv.env)
                            .and_then(|mut c| {
                                c.list_tools().map(|tools| (Arc::new(Mutex::new(c)), tools))
                            });
                        let result = result.map_err(|e| e);
                        let _ = tx2.send(Msg::McpDone {
                            name: name.clone(),
                            result: result.map(|(c, t)| (c, t)),
                        });
                    });
                }
            });
        }

        let models = engine::scan_models(&paths);
        let mut sessions = ChatSession::load_all(&paths.chats);
        if sessions.is_empty() {
            sessions.push(ChatSession::new());
        }

        let mut app = Self {
            theme_sel: cfg.theme.clone(),
            accent_input: cfg.accent.clone(),
            max_tokens: cfg.max_tokens,
            agent_steps: cfg.max_agent_steps,
            agent_mode_sel: cfg.agent_mode.clone(),
            agent_dir_input: cfg.agent_dir.clone(),
            bg_preset: if cfg.background.starts_with("grad:") {
                cfg.background[5..].to_string()
            } else {
                String::new()
            },
            bg_path_input: if cfg.background.starts_with("grad:") || cfg.background.is_empty() {
                String::new()
            } else {
                cfg.background.clone()
            },
            paths,
            cfg,
            worker,
            ui_tx,
            ui_rx,
            tab: Tab::Chat,
            models,
            model_filter: String::new(),
            sessions,
            active_chat: 0,
            chat_input: String::new(),
            chat_busy: false,
            pending_files: Vec::new(),
            last_tok_s: None,
            chat_rename: None,
            chat_params_open: false,
            agent_task: String::new(),
            agent_log: "agent idle".into(),
            agent_busy: false,
            agent_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            pending_approvals: Vec::new(),
            mcp_servers: Vec::new(),
            model_path_input: String::new(),
            hf_url_input: String::new(),
            op_log: String::new(),
            engine_ok,
            master_ok,
            vram: String::new(),
            status_msg: String::new(),
            bg_tex: None,
            bg_key: String::new(),
        };
        app.apply_theme(cc);
        app
    }

    fn theme(&self) -> Theme {
        theme(&self.cfg.theme)
    }

    fn apply_theme(&mut self, cc: &eframe::CreationContext<'_>) {
        let t = self.theme();
        let accent = self.accent_color().unwrap_or(t.accent);
        let mut style = (*cc.egui_ctx.style()).clone();
        style.visuals.dark_mode = t.dark;
        let v = &mut style.visuals;
        v.window_fill = t.bg;
        v.panel_fill = t.panel;
        v.extreme_bg_color = t.bg;
        v.faint_bg_color = t.sidebar;
        v.override_text_color = Some(t.fg);
        v.hyperlink_color = accent;
        v.window_stroke = egui::Stroke::new(1.0_f32, t.border);
        // widgets
        v.widgets.noninteractive.bg_fill = t.panel;
        v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, t.fg);
        v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, t.border);
        v.widgets.inactive.bg_fill = t.panel;
        v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, t.fg);
        v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, t.border);
        v.widgets.hovered.bg_fill = accent.gamma_multiply(0.28);
        v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, t.fg);
        v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, accent.gamma_multiply(0.6));
        v.widgets.active.bg_fill = accent;
        v.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, if t.dark { egui::Color32::WHITE } else { egui::Color32::BLACK });
        v.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, accent);
        v.widgets.open.bg_fill = t.sidebar;
        v.selection.bg_fill = accent.gamma_multiply(0.45);
        v.selection.stroke = egui::Stroke::new(1.0_f32, accent);
        // misc surfaces
        v.code_bg_color = t.code_bg;
        v.window_corner_radius = egui::CornerRadius::same(8);
        v.menu_corner_radius = egui::CornerRadius::same(6);
        cc.egui_ctx.set_style(style);
        cc.egui_ctx.set_pixels_per_point(1.15);
    }

    fn accent_color(&self) -> Option<egui::Color32> {
        let a = self.cfg.accent.trim();
        if a.is_empty() {
            return None;
        }
        parse_hex(a)
    }

    fn ensure_bg(&mut self, ctx: &egui::Context) {
        let key = self.cfg.background.clone();
        if key == self.bg_key {
            return;
        }
        self.bg_key = key.clone();
        self.bg_tex = None;
        if key.is_empty() {
            return;
        }
        let img = if let Some(name) = key.strip_prefix("grad:") {
            gradient_image(name)
        } else {
            match image::open(&key) {
                Ok(im) => {
                    let rgba = im.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw())
                }
                Err(e) => {
                    self.status_msg = format!("bg load failed: {e}");
                    return;
                }
            }
        };
        self.bg_tex = Some(ctx.load_texture("bg", img, egui::TextureOptions::LINEAR));
    }

    fn paint_bg(&self, ctx: &egui::Context) {
        let rect = ctx.screen_rect();
        if let Some(tex) = &self.bg_tex {
            let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            ctx.layer_painter(egui::LayerId::background())
                .image(tex.id(), rect, uv, egui::Color32::WHITE);
        }
    }

    fn save_cfg(&self) {
        self.paths.save_config(&self.cfg);
    }

    fn mcp_tool_entries(&self) -> Vec<McpToolEntry> {
        let mut out = Vec::new();
        for srv in &self.mcp_servers {
            let Some(client) = &srv.client else { continue };
            for t in &srv.tools {
                let name = t.get("name").and_then(|n| n.as_str()).unwrap_or("");
                let desc = t.get("description").and_then(|d| d.as_str()).unwrap_or("");
                out.push(McpToolEntry {
                    full_name: format!("mcp_{}_{}", srv.cfg.name, name),
                    server: srv.cfg.name.clone(),
                    tool_name: name.to_string(),
                    description: desc.to_string(),
                    client: client.clone(),
                });
            }
        }
        out
    }

    fn drain_msgs(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.ui_rx.try_recv() {
            match msg {
                Msg::Status(s) => self.status_msg = s,
                Msg::ChatDelta { sid, text } => {
                    if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid) {
                        if let Some(last) = sess
                            .msgs
                            .last_mut()
                            .filter(|m| m.role == "assistant" && m.tok_s.is_none())
                        {
                            last.content = text;
                        } else {
                            sess.msgs.push(ChatEntry {
                                role: "assistant".into(),
                                content: text,
                                tok_s: None,
                            });
                        }
                        ctx.request_repaint();
                    }
                }
                Msg::ChatDone { sid, res } => {
                    self.chat_busy = false;
                    if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid) {
                        sess.busy = false;
                        match res {
                            Ok((text, tps)) => {
                                self.last_tok_s = tps;
                                if let Some(last) = sess
                                    .msgs
                                    .last_mut()
                                    .filter(|m| m.role == "assistant" && m.tok_s.is_none())
                                {
                                    last.content = text;
                                    last.tok_s = tps;
                                } else {
                                    sess.msgs.push(ChatEntry {
                                        role: "assistant".into(),
                                        content: text,
                                        tok_s: tps,
                                    });
                                }
                            }
                            Err(e) => {
                                if sess
                                    .msgs
                                    .last()
                                    .is_some_and(|m| m.role == "assistant" && m.tok_s.is_none() && m.content.is_empty())
                                {
                                    sess.msgs.pop();
                                }
                                let stopped = e.contains("stopped") || e.contains("cancelled") || e.contains("killed");
                                sess.msgs.push(ChatEntry {
                                    role: "error".into(),
                                    content: if stopped { "(stopped)".into() } else { e },
                                    tok_s: None,
                                });
                            }
                        }
                        sess.save(&self.paths.chats);
                    }
                }
                Msg::AgentLog(s) => {
                    self.agent_log.push_str(&s);
                    self.agent_log.push('\n');
                }
                Msg::AgentDone => self.agent_busy = false,
                Msg::ModelOpDone(res) => match res {
                    Ok(p) => {
                        self.op_log.push_str(&format!("added: {}\n", p.display()));
                        self.models = engine::scan_models(&self.paths);
                        self.cfg.model = p.to_string_lossy().into_owned();
                        self.save_cfg();
                    }
                    Err(e) => self.op_log.push_str(&format!("error: {e}\n")),
                },
                Msg::McpDone { name, result } => {
                    // find or insert server entry
                    let idx = self
                        .mcp_servers
                        .iter()
                        .position(|s| s.cfg.name == name)
                        .unwrap_or_else(|| {
                            // config may not be loaded yet; create placeholder
                            self.mcp_servers.push(McpServerUi {
                                cfg: McpServerCfg {
                                    name: name.clone(),
                                    command: String::new(),
                                    args: vec![],
                                    env: HashMap::new(),
                                },
                                status: "starting".into(),
                                client: None,
                                tools: vec![],
                            });
                            self.mcp_servers.len() - 1
                        });
                    match result {
                        Ok((client, tools)) => {
                            let n = tools.len();
                            let srv = &mut self.mcp_servers[idx];
                            srv.client = Some(client);
                            srv.tools = tools;
                            srv.status = format!("ok ({n} tools)");
                        }
                        Err(e) => {
                            self.mcp_servers[idx].status = format!("error: {e}");
                        }
                    }
                }
                Msg::Vram(s) => self.vram = s,
                Msg::Approval { desc, respond } => {
                    self.pending_approvals.push((desc, respond));
                }
            }
        }
        ctx.request_repaint();
    }

    // ---- chat session helpers ----

    fn active_session(&self) -> Option<&ChatSession> {
        self.sessions.get(self.active_chat)
    }

    fn active_session_mut(&mut self) -> Option<&mut ChatSession> {
        self.sessions.get_mut(self.active_chat)
    }

    fn new_chat(&mut self) {
        let s = ChatSession::new();
        s.save(&self.paths.chats);
        self.sessions.insert(0, s);
        self.active_chat = 0;
        self.chat_input.clear();
        self.pending_files.clear();
    }

    fn delete_chat(&mut self, idx: usize) {
        if idx >= self.sessions.len() {
            return;
        }
        let s = self.sessions.remove(idx);
        s.delete(&self.paths.chats);
        if self.sessions.is_empty() {
            self.new_chat();
        } else {
            self.active_chat = self.active_chat.min(self.sessions.len() - 1);
        }
    }

    fn clear_chat(&mut self) {
        let dir = self.paths.chats.clone();
        if let Some(s) = self.active_session_mut() {
            s.msgs.clear();
            s.title = "New chat".into();
            s.save(&dir);
        }
    }

    fn add_attachment_paths(&mut self, paths: Vec<PathBuf>) {
        for p in paths {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| p.display().to_string());
            match std::fs::metadata(&p) {
                Ok(m) if m.len() > 512 * 1024 => {
                    self.status_msg = format!("{name}: too large (>512KB), skipped");
                    self.pending_files.push((name, String::new()));
                }
                _ => match std::fs::read_to_string(&p) {
                    Ok(content) => {
                        let content: String = content.chars().take(60_000).collect();
                        self.pending_files.push((name, content));
                    }
                    Err(_) => {
                        self.status_msg = format!("{name}: not a text file, skipped");
                    }
                },
            }
        }
    }

    fn send_chat(&mut self) {
        let mut text = self.chat_input.trim().to_string();
        if self.pending_files.is_empty() && text.is_empty() {
            return;
        }
        if self.cfg.model.is_empty() {
            self.status_msg = "pick a model first".into();
            return;
        }
        if self.chat_busy {
            return;
        }
        // fold attachments into the outgoing text
        if !self.pending_files.is_empty() {
            let mut parts: Vec<String> = Vec::new();
            if !text.is_empty() {
                parts.push(text.clone());
            }
            for (name, content) in self.pending_files.drain(..) {
                if content.is_empty() {
                    continue;
                }
                parts.push(format!("[Attached file: {name}]\n```\n{content}\n```"));
            }
            text = parts.join("\n\n");
        }
        if text.is_empty() {
            return;
        }
        self.chat_input.clear();

        let sid = match self.active_session_mut() {
            Some(s) => {
                if s.msgs.is_empty() {
                    s.title = text.chars().take(48).collect();
                }
                s.msgs.push(ChatEntry {
                    role: "user".into(),
                    content: text.clone(),
                    tok_s: None,
                });
                s.busy = true;
                s.id.clone()
            }
            None => return,
        };
        self.chat_busy = true;
        if let Some(s) = self.sessions.iter().find(|s| s.id == sid) {
            s.save(&self.paths.chats);
        }

        // build history from last 19 msgs of this session
        let hist_src: Vec<ChatMsg> = self
            .sessions
            .iter()
            .find(|s| s.id == sid)
            .map(|s| {
                s.msgs
                    .iter()
                    .rev()
                    .skip(1) // skip the user msg we just pushed
                    .take(19)
                    .rev()
                    .filter(|m| m.role == "user" || m.role == "assistant")
                    .map(|m| ChatMsg {
                        role: m.role.clone(),
                        content: m.content.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut hist: Vec<ChatMsg> = Vec::with_capacity(hist_src.len() + 2);
        let sys = self.cfg.system_prompt.trim();
        if !sys.is_empty() {
            hist.push(ChatMsg {
                role: "system".into(),
                content: sys.to_string(),
            });
        }
        hist.extend(hist_src);
        hist.push(ChatMsg {
            role: "user".into(),
            content: text,
        });
        let model = PathBuf::from(&self.cfg.model);
        let max_tokens = self.cfg.max_tokens;
        let rep_penalty = self.cfg.rep_penalty;
        let no_repeat_ngram = self.cfg.no_repeat_ngram;
        let max_seq = self.cfg.max_seq;
        let threads = self.cfg.threads;
        let ui = self.ui_tx.clone();
        let _ = self.worker.tx.send(Job::Chat {
            sid,
            model,
            history: hist,
            max_tokens,
            rep_penalty,
            no_repeat_ngram,
            max_seq,
            threads,
            ui,
        });
    }

    fn stop_chat(&mut self) {
        gen::stop_generation();
    }

    fn stop_agent(&mut self) {
        self.agent_cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        gen::stop_generation();
    }

    fn chat_busy_any(&self) -> bool {
        self.chat_busy || self.sessions.iter().any(|s| s.busy)
    }
}

// ---------------------------------------------------------------------------
// eframe::App
// ---------------------------------------------------------------------------

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_msgs(ctx);
        self.ensure_bg(ctx);
        self.paint_bg(ctx);

        // drag & drop files onto the window -> chat attachments
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            self.add_attachment_paths(dropped);
            ctx.request_repaint();
        }

        self.top_bar(ctx);
        self.sidebar(ctx);

        egui::CentralPanel::default().show(ctx, |ui| {
            match self.tab {
                Tab::Chat => self.ui_chat(ui),
                Tab::Agent => self.ui_agent(ui),
                Tab::Mcp => self.ui_mcp(ui),
                Tab::Models => self.ui_models(ui),
                Tab::Settings => self.ui_settings(ui),
            }
        });

        self.status_bar(ctx);
        self.approval_windows(ctx);
    }
}

impl App {
    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("topbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("FireWeb").size(18.0).strong());
                ui.label(
                    egui::RichText::new("CUDA inference engine")
                        .color(self.muted_color())
                        .small(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !self.engine_ok {
                        ui.colored_label(
                            egui::Color32::from_rgb(0xff, 0x7a, 0x7a),
                            "kern-rust-cuda: MISSING",
                        );
                    }
                    if !self.status_msg.is_empty() {
                        ui.label(egui::RichText::new(self.status_msg.as_str()).small().color(self.muted_color()));
                    }
                });
            });
        });
    }

    fn muted_color(&self) -> egui::Color32 {
        self.theme().muted
    }

    #[allow(dead_code)]
    fn fg_color(&self) -> egui::Color32 {
        self.theme().fg
    }

    fn faint_color(&self) -> egui::Color32 {
        self.theme().faint
    }

    #[allow(dead_code)]
    fn border_color(&self) -> egui::Color32 {
        self.theme().border
    }

    #[allow(dead_code)]
    fn code_bg(&self) -> egui::Color32 {
        self.theme().code_bg
    }

    fn sidebar(&mut self, ctx: &egui::Context) {
        let t = self.theme();
        egui::SidePanel::left("sidebar")
            .resizable(true)
            .default_width(250.0)
            .frame(egui::Frame::NONE.fill(t.sidebar))
            .show(ctx, |ui| {
                ui.add_space(8.0);
                // ---- Chats ----
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Chats")
                            .small()
                            .strong()
                            .color(self.muted_color()),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("+ New").clicked() {
                            self.new_chat();
                        }
                    });
                });
                egui::ScrollArea::vertical()
                    .id_salt("chat_list")
                    .max_height(180.0)
                    .show(ui, |ui| {
                        for i in 0..self.sessions.len() {
                            let (title, busy) = {
                                let s = &self.sessions[i];
                                (s.title.clone(), s.busy)
                            };
                            let selected = i == self.active_chat;
                            let label = if busy {
                                format!("* {title}")
                            } else {
                                title.clone()
                            };
                            let resp = ui.selectable_label(
                                selected,
                                egui::RichText::new(label).small(),
                            );
                            if resp.clicked() {
                                self.active_chat = i;
                                self.pending_files.clear();
                            }
                            // hover actions: rename / delete via right-click menu
                            resp.context_menu(|ui| {
                                if ui.button("Rename").clicked() {
                                    self.chat_rename = Some(i);
                                    ui.close_menu();
                                }
                                if ui.button("Delete").clicked() {
                                    self.delete_chat(i);
                                    ui.close_menu();
                                }
                            });
                            if let Some(ri) = self.chat_rename {
                                if ri == i {
                                    let mut nt = self.sessions[i].title.clone();
                                    let r = ui.text_edit_singleline(&mut nt);
                                    if r.lost_focus() {
                                        self.sessions[i].title = nt.trim().to_string();
                                        if self.sessions[i].title.is_empty() {
                                            self.sessions[i].title = "New chat".into();
                                        }
                                        self.sessions[i].save(&self.paths.chats);
                                        self.chat_rename = None;
                                    }
                                }
                            }
                        }
                    });
                ui.add_space(6.0);
                // ---- Model ----
                ui.label(
                    egui::RichText::new("Model")
                        .small()
                        .strong()
                        .color(self.muted_color()),
                );
                let filter = self.model_filter.clone();
                let mut changed = false;
                let mut picked: Option<String> = None;
                egui::ScrollArea::vertical()
                    .id_salt("model_list")
                    .max_height(140.0)
                    .show(ui, |ui| {
                        for m in &self.models {
                            let name = if m.repo { format!("{} (repo)", m.path.file_stem().unwrap().to_string_lossy()) } else { m.path.file_stem().unwrap().to_string_lossy().into_owned() };
                            if !filter.is_empty() && !name.to_lowercase().contains(&filter.to_lowercase()) {
                                continue;
                            }
                            let selected = self.cfg.model == m.path.to_string_lossy();
                            let text = format!("{}  {:.1}G", name, m.size_gb);
                            if ui
                                .selectable_label(selected, egui::RichText::new(text).monospace().small())
                                .clicked()
                            {
                                picked = Some(m.path.to_string_lossy().into_owned());
                                changed = true;
                            }
                        }
                    });
                if self.models.is_empty() {
                    ui.label(egui::RichText::new("no models — add in Models tab").small().color(self.muted_color()));
                }
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);

                let tabs = [
                    (Tab::Chat, "Chat"),
                    (Tab::Agent, "Agent"),
                    (Tab::Mcp, "MCP"),
                    (Tab::Models, "Models"),
                    (Tab::Settings, "Settings"),
                ];
                for (t, label) in tabs {
                    let resp = ui.selectable_label(
                        self.tab == t,
                        egui::RichText::new(label).size(14.0),
                    );
                    if resp.clicked() {
                        self.tab = t;
                    }
                }
                if changed {
                    if let Some(p) = picked {
                        self.cfg.model = p;
                        self.save_cfg();
                    }
                }
            });
    }

    // ---- Chat tab ----
    fn ui_chat(&mut self, ui: &mut egui::Ui) {
        let t = self.theme();
        ui.horizontal(|ui| {
            let model_lbl = if self.cfg.model.is_empty() {
                "No model selected".to_string()
            } else {
                PathBuf::from(&self.cfg.model)
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| self.cfg.model.clone())
            };
            ui.label(egui::RichText::new(model_lbl).strong().color(t.fg));
            if let Some(tps) = self.last_tok_s {
                ui.label(
                    egui::RichText::new(format!("· {tps:.1} tok/s"))
                        .monospace()
                        .color(t.accent),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Export .md").on_hover_text("Copy chat as Markdown").clicked() {
                    if let Some(sess) = self.active_session() {
                        let md = sess
                            .msgs
                            .iter()
                            .map(|m| format!("### {}\n\n{}\n", m.role, m.content))
                            .collect::<Vec<_>>()
                            .join("\n");
                        ui.ctx().copy_text(md);
                        self.status_msg = "Copied chat Markdown to clipboard".into();
                    }
                }
                if ui.small_button("Clear").on_hover_text("Clear messages in this chat").clicked() && !self.chat_busy_any() {
                    if let Some(sess) = self.sessions.get_mut(self.active_chat) {
                        sess.msgs.clear();
                        sess.save(&self.paths.chats);
                    }
                }
                let p_lbl = if self.chat_params_open { "Params ▲" } else { "Params ▼" };
                if ui.small_button(p_lbl).clicked() {
                    self.chat_params_open = !self.chat_params_open;
                }
            });
        });
        if self.chat_params_open {
            egui::Frame::NONE
                .fill(t.panel)
                .stroke(egui::Stroke::new(1.0_f32, t.border))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Max tokens:");
                        let mut mt = self.max_tokens as i32;
                        if ui.add(egui::Slider::new(&mut mt, 32..=4096)).changed() {
                            self.max_tokens = mt.max(1) as u32;
                            self.cfg.max_tokens = self.max_tokens;
                            self.save_cfg();
                        }
                        ui.label("Context:");
                        let mut sq = self.cfg.max_seq as i32;
                        if ui.add(egui::Slider::new(&mut sq, 512..=8192).step_by(512.0)).changed() {
                            self.cfg.max_seq = (sq.max(512) as u32 / 512) * 512;
                            self.save_cfg();
                        }
                        ui.label("Rep penalty:");
                        if ui.add(egui::Slider::new(&mut self.cfg.rep_penalty, 1.0..=1.5).step_by(0.02)).changed() {
                            self.save_cfg();
                        }
                        ui.label("N-gram:");
                        let mut ng = self.cfg.no_repeat_ngram as i32;
                        if ui.add(egui::Slider::new(&mut ng, 0..=8)).changed() {
                            self.cfg.no_repeat_ngram = ng.max(0) as u32;
                            self.save_cfg();
                        }
                    });
                });
            ui.add_space(4.0);
        }
        ui.separator();
        let msgs: Vec<ChatEntry> = self
            .active_session()
            .map(|s| s.msgs.clone())
            .unwrap_or_default();
        let busy = self.chat_busy_any();

        // empty state
        if msgs.is_empty() && !busy {
            ui.vertical_centered(|ui| {
                ui.add_space(ui.available_height() * 0.25);
                ui.label(
                    egui::RichText::new("FireWeb")
                        .size(34.0)
                        .strong()
                        .color(t.accent),
                );
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new("Local AI. Raw speed. Zero cloud.")
                        .color(self.muted_color()),
                );
                ui.add_space(14.0);
                let hints = [
                    "Pick a model in the sidebar",
                    "Type a message and press Enter",
                    "Attach files via the paperclip button or drag & drop",
                    "Right-click a chat to rename / delete",
                ];
                for h in hints {
                    ui.label(
                        egui::RichText::new(format!("· {h}"))
                            .color(self.faint_color())
                            .small(),
                    );
                }
            });
        } else {
            egui::ScrollArea::vertical()
                .id_salt("chat_scroll")
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    ui.add_space(8.0);
                    for (idx, m) in msgs.iter().enumerate() {
                        match m.role.as_str() {
                            "user" => {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::TOP),
                                    |ui| {
                                        egui::Frame::NONE
                                            .fill(t.user_bubble)
                                            .stroke(egui::Stroke::new(1.0_f32, t.border))
                                            .corner_radius(egui::CornerRadius::same(12))
                                            .inner_margin(egui::Margin::symmetric(12, 9))
                                            .show(ui, |ui| {
                                                ui.set_max_width(ui.available_width() * 0.78);
                                                render_markdown(ui, &m.content, self.theme());
                                            });
                                    },
                                );
                                ui.add_space(6.0);
                            }
                            "assistant" => {
                                ui.horizontal(|ui| {
                                    egui::Frame::NONE
                                        .fill(t.bot_bubble)
                                        .stroke(egui::Stroke::new(1.0_f32, t.border))
                                        .corner_radius(egui::CornerRadius::same(12))
                                        .inner_margin(egui::Margin::symmetric(12, 9))
                                        .show(ui, |ui| {
                                            ui.set_max_width(ui.available_width() * 0.88);
                                            render_markdown(ui, &m.content, self.theme());
                                        });
                                    // copy button
                                    let copy_text = m.content.clone();
                                    if ui
                                        .small_button("copy")
                                        .on_hover_text("copy")
                                        .clicked()
                                    {
                                        ui.ctx().copy_text(copy_text);
                                    }
                                });
                                if let Some(tps) = m.tok_s {
                                    ui.label(
                                        egui::RichText::new(format!("{tps:.1} tok/s"))
                                            .monospace()
                                            .size(10.0)
                                            .color(self.faint_color()),
                                    );
                                }
                                ui.add_space(6.0);
                                let _ = idx;
                            }
                            "error" => {
                                ui.horizontal(|ui| {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(0xff, 0x8a, 0x8a),
                                        egui::RichText::new(m.content.clone())
                                            .monospace()
                                            .small(),
                                    );
                                });
                                ui.add_space(4.0);
                            }
                            _ => {}
                        }
                    }
                    if busy {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(
                                egui::RichText::new("generating…")
                                    .color(self.muted_color())
                                    .italics(),
                            );
                        });
                    }
                    ui.add_space(8.0);
                });
        }

        ui.add_space(4.0);
        // attachment chips
        if !self.pending_files.is_empty() {
            ui.horizontal_wrapped(|ui| {
                for i in 0..self.pending_files.len() {
                    let name = self.pending_files[i].0.clone();
                    egui::Frame::NONE
                        .fill(t.code_bg)
                        .stroke(egui::Stroke::new(1.0_f32, t.border))
                        .corner_radius(egui::CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(name.clone())
                                        .small()
                                        .color(self.muted_color()),
                                );
                                if ui.small_button("×").clicked() {
                                    self.pending_files.remove(i);
                                }
                            });
                        });
                }
            });
            ui.add_space(2.0);
        }
        // input row
        ui.horizontal(|ui| {
            // attach button
            if ui.button("Attach").on_hover_text("attach file(s)").clicked() {
                if let Some(files) = rfd::FileDialog::new()
                    .add_filter("Text", &["txt", "md", "rs", "py", "js", "ts", "json", "toml", "log", "csv", "c", "h", "cpp", "go", "java", "xml", "yaml", "yml", "html", "css"])
                    .pick_files()
                {
                    self.add_attachment_paths(files);
                }
            }
            let resp = ui.add(
                egui::TextEdit::multiline(&mut self.chat_input)
                    .hint_text("Message…  (Enter send · Shift+Enter newline · drop files)")
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            );
            if busy {
                if ui
                    .add(egui::Button::new("Stop"))
                    .on_hover_text("stop generation")
                    .clicked()
                {
                    self.stop_chat();
                }
            } else {
                let send = ui.add_enabled(
                    !self.cfg.model.is_empty(),
                    egui::Button::new("Send"),
                );
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter))
                    && !ui.input(|i| i.modifiers.shift)
                    && resp.has_focus();
                if (send.clicked() || enter)
                    && (!self.chat_input.trim().is_empty() || !self.pending_files.is_empty())
                {
                    self.send_chat();
                }
            }
        });
        // clear-chat row
        ui.horizontal(|ui| {
            ui.add_space(ui.available_width() - 90.0);
            if ui
                .small_button("Clear chat")
                .on_hover_text("delete all messages in this chat")
                .clicked()
                && !busy
            {
                self.clear_chat();
            }
        });
    }

    // ---- Agent tab ----
    fn ui_agent(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Workdir:");
            let mut dir = self.agent_dir_input.clone();
            if ui.text_edit_singleline(&mut dir).changed() {
                self.agent_dir_input = dir.clone();
                self.cfg.agent_dir = dir;
                self.save_cfg();
            }
            if ui.button("Browse…").clicked() {
                if let Some(p) = rfd::FileDialog::new().pick_folder() {
                    self.agent_dir_input = p.to_string_lossy().into_owned();
                    self.cfg.agent_dir = self.agent_dir_input.clone();
                    self.save_cfg();
                }
            }
            ui.label("Mode:");
            egui::ComboBox::from_id_salt("agent_mode")
                .selected_text(&self.agent_mode_sel)
                .show_ui(ui, |ui| {
                    for m in ["strict", "full"] {
                        if ui.selectable_label(self.agent_mode_sel == m, m).clicked() {
                            self.agent_mode_sel = m.to_string();
                            self.cfg.agent_mode = m.to_string();
                            self.save_cfg();
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            let mut task = self.agent_task.clone();
            let resp = ui.add(
                egui::TextEdit::singleline(&mut task)
                    .hint_text("Task for agent…")
                    .desired_width(f32::INFINITY),
            );
            if self.agent_busy {
                if ui
                    .add(egui::Button::new("Stop"))
                    .on_hover_text("stop agent")
                    .clicked()
                {
                    self.stop_agent();
                }
            } else {
                let run = ui.add_enabled(true, egui::Button::new("Run agent"));
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter)) && resp.has_focus();
                if (run.clicked() || enter) && !self.agent_task.trim().is_empty() {
                    self.start_agent();
                }
            }
            if resp.changed() {
                self.agent_task = task.clone();
            }
        });
        ui.add_space(4.0);
        let log_text = self.agent_log.clone();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut log_text.clone())
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .interactive(false),
                );
            });
    }

    fn start_agent(&mut self) {
        if self.cfg.model.is_empty() {
            self.status_msg = "pick a model first".into();
            return;
        }
        if self.agent_busy {
            return;
        }
        let task = self.agent_task.trim().to_string();
        if task.is_empty() {
            return;
        }
        self.agent_task.clear();
        self.agent_busy = true;
        self.agent_log.clear();
        self.agent_cancel
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let model = PathBuf::from(&self.cfg.model);
        let workdir = PathBuf::from(&self.agent_dir_input);
        let mode = self.agent_mode_sel.clone();
        let max_steps = self.agent_steps.max(1);
        let mcp_tools = self.mcp_tool_entries();
        let cancel = self.agent_cancel.clone();
        let ui = self.ui_tx.clone();
        let _ = self.worker.tx.send(Job::Agent {
            model,
            task,
            workdir,
            mode,
            max_steps,
            mcp_tools,
            cancel,
            ui,
        });
    }

    // ---- MCP tab ----
    fn ui_mcp(&mut self, ui: &mut egui::Ui) {
        ui.label(
            egui::RichText::new(format!(
                "MCP servers (stdio, JSON-RPC). Config: {}",
                self.paths.mcp.display()
            ))
            .color(self.muted_color())
            .small(),
        );
        ui.add_space(4.0);
        if self.mcp_servers.is_empty() {
            ui.label(egui::RichText::new("no MCP servers configured / starting…").color(self.muted_color()));
            ui.label(
                egui::RichText::new(
                    "{\"servers\":[{\"name\":\"x\",\"command\":\"npx\",\"args\":[\"-y\",\"pkg\"]}]} → ~/.FireWeb/mcp.json, restart app",
                )
                .color(self.muted_color())
                .small(),
            );
        }
        for i in 0..self.mcp_servers.len() {
            let (name, status, tools) = {
                let s = &self.mcp_servers[i];
                (s.cfg.name.clone(), s.status.clone(), s.tools.clone())
            };
            ui.horizontal(|ui| {
                let ok = status.starts_with("ok");
                let dot = if ok {
                    egui::Color32::from_rgb(0x3e, 0xcf, 0x8e)
                } else if status.starts_with("error") {
                    egui::Color32::from_rgb(0xff, 0x8a, 0x8a)
                } else {
                    egui::Color32::from_rgb(0xff, 0xd2, 0x66)
                };
                ui.colored_label(dot, "*");
                ui.label(egui::RichText::new(name.as_str()).strong().monospace());
                ui.label(egui::RichText::new(status.as_str()).color(self.muted_color()).small());
            });
            if !tools.is_empty() {
                ui.indent("mcp_tools", |ui| {
                    for t in &tools {
                        let n = t.get("name").and_then(|x| x.as_str()).unwrap_or("?");
                        let d = t.get("description").and_then(|x| x.as_str()).unwrap_or("");
                        ui.label(
                            egui::RichText::new(format!("• {n} — {d}"))
                                .monospace()
                                .small()
                                .color(self.muted_color()),
                        );
                    }
                });
            }
            ui.separator();
        }
        if ui.button("Restart all MCP servers").clicked() {
            for srv in &mut self.mcp_servers {
                if let Some(c) = &mut srv.client {
                    if let Ok(mut guard) = c.lock() {
                        guard.close();
                    }
                }
                srv.client = None;
                srv.tools.clear();
                srv.status = "restarting".into();
            }
            // respawn only configured servers (placeholder entries w/o command skipped)
            let servers: Vec<McpServerCfg> = load_mcp_config(&self.paths.mcp);
            let tx = self.ui_tx.clone();
            for srv in servers {
                std::thread::spawn({
                    let tx = tx.clone();
                    move || {
                        let result = McpClient::spawn(&srv.name, &srv.command, &srv.args, &srv.env)
                            .and_then(|mut c| c.list_tools().map(|tools| (Arc::new(Mutex::new(c)), tools)));
                        let _ = tx.send(Msg::McpDone {
                            name: srv.name.clone(),
                            result,
                        });
                    }
                });
            }
        }
    }

    // ---- Models tab ----
    fn ui_models(&mut self, ui: &mut egui::Ui) {
        ui.label(
            egui::RichText::new("Models in ~/.FireWeb/models + repo")
                .color(self.muted_color())
                .small(),
        );
        ui.add_space(4.0);
        let mut selected: Option<String> = None;
        for m in &self.models {
            ui.horizontal(|ui| {
                let is_sel = self.cfg.model == m.path.to_string_lossy();
                if ui
                    .selectable_label(is_sel, egui::RichText::new(m.name.as_str()).monospace())
                    .clicked()
                {
                    selected = Some(m.path.to_string_lossy().into_owned());
                }
                ui.label(
                    egui::RichText::new(m.path.display().to_string())
                        .monospace()
                        .small()
                        .color(self.muted_color()),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{:.2} GB", m.size_gb))
                            .small()
                            .color(self.muted_color()),
                    );
                });
            });
        }
        if let Some(p) = selected {
            self.cfg.model = p;
            self.save_cfg();
        }
        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);
        ui.label(egui::RichText::new("Add model").strong());
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.model_path_input)
                    .hint_text("Path to .fwb / .gguf")
                    .desired_width(380.0),
            );
            if ui.button("Browse…").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("Models", &["fwb", "gguf"])
                    .pick_file()
                {
                    self.model_path_input = p.to_string_lossy().into_owned();
                }
            }
            if ui.button("Add").clicked() && !self.model_path_input.trim().is_empty() {
                self.add_model_path(self.model_path_input.trim().to_string());
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.hf_url_input)
                    .hint_text("HuggingFace URL (repo or .gguf resolve link)")
                    .desired_width(380.0),
            );
            if ui.button("Download+Convert").clicked() && !self.hf_url_input.trim().is_empty() {
                self.hf_download(self.hf_url_input.trim().to_string());
            }
        });
        if !self.op_log.is_empty() {
            ui.add_space(4.0);
            ui.label(egui::RichText::new("Log:").small().color(self.muted_color()));
            let log = self.op_log.clone();
            egui::ScrollArea::vertical().max_height(160.0).show(ui, |ui| {
                ui.label(egui::RichText::new(log).monospace().small());
            });
        }
    }

    fn add_model_path(&self, raw: String) {
        let tx = self.ui_tx.clone();
        let paths = self.paths.clone();
        std::thread::spawn(move || {
            let progress = |s: &str| {
                let _ = tx.send(Msg::Status(s.to_string()));
            };
            let res = match models::add_local_model(&paths, &raw, &progress) {
                models::AddOutcome::Added(p) => Ok(p),
                models::AddOutcome::Failed(e) => Err(e),
            };
            let _ = tx.send(Msg::ModelOpDone(res));
        });
    }

    fn hf_download(&self, url: String) {
        let tx = self.ui_tx.clone();
        let paths = self.paths.clone();
        std::thread::spawn(move || {
            let progress = |s: &str| {
                let _ = tx.send(Msg::Status(s.to_string()));
            };
            let res = match models::hf_add_model(&paths, &url, &progress) {
                models::AddOutcome::Added(p) => Ok(p),
                models::AddOutcome::Failed(e) => Err(e),
            };
            let _ = tx.send(Msg::ModelOpDone(res));
        });
    }

    // ---- Settings tab ----
    fn ui_settings(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Theme:");
            egui::ComboBox::from_id_salt("theme")
                .selected_text(&self.theme_sel)
                .show_ui(ui, |ui| {
                    for t in theme_names() {
                        if ui.selectable_label(self.theme_sel == *t, *t).clicked() {
                            self.theme_sel = t.to_string();
                            self.cfg.theme = t.to_string();
                            self.save_cfg();
                            self.apply_theme_static(ui.ctx());
                        }
                    }
                });
            ui.label("Accent:");
            let mut acc = self.accent_input.clone();
            if ui
                .add(egui::TextEdit::singleline(&mut acc).hint_text("#rrggbb").desired_width(90.0))
                .changed()
            {
                self.accent_input = acc.clone();
                self.cfg.accent = acc;
                self.save_cfg();
                self.apply_theme_static(ui.ctx());
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Max tokens:");
            let mut mt = self.max_tokens as i32;
            if ui.add(egui::Slider::new(&mut mt, 1..=8192)).changed() {
                self.max_tokens = mt.max(1) as u32;
                self.cfg.max_tokens = self.max_tokens;
                self.save_cfg();
            }
            ui.label("Context (seq):");
            let mut sq = self.cfg.max_seq as i32;
            if ui.add(egui::Slider::new(&mut sq, 512..=8192).step_by(512.0)).changed() {
                self.cfg.max_seq = (sq.max(512) as u32 / 512) * 512;
                self.save_cfg();
            }
            ui.label("Rep penalty:");
            if ui.add(egui::Slider::new(&mut self.cfg.rep_penalty, 1.0..=1.5).step_by(0.02)).changed() {
                self.save_cfg();
            }
            ui.label("No-repeat n-gram:");
            let mut ng = self.cfg.no_repeat_ngram as i32;
            if ui.add(egui::Slider::new(&mut ng, 0..=8)).changed() {
                self.cfg.no_repeat_ngram = ng.max(0) as u32;
                self.save_cfg();
            }
            let max_thr = std::thread::available_parallelism()
                .map(|n| n.get() as i32)
                .unwrap_or(16);
            ui.label("CPU threads (0=auto):");
            let mut th = self.cfg.threads as i32;
            if ui.add(egui::Slider::new(&mut th, 0..=max_thr)).changed() {
                self.cfg.threads = th.max(0) as u32;
                self.save_cfg();
            }
            ui.label("Agent steps:");
            let mut st = self.agent_steps as i32;
            if ui.add(egui::Slider::new(&mut st, 1..=64)).changed() {
                self.agent_steps = st.max(1) as u32;
                self.cfg.max_agent_steps = self.agent_steps;
                self.save_cfg();
            }
        });
        ui.add_space(4.0);
        ui.label("System prompt:");
        if ui
            .add(
                egui::TextEdit::multiline(&mut self.cfg.system_prompt)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            )
            .changed()
        {
            self.save_cfg();
        }
        ui.add_space(4.0);
        ui.separator();
        ui.add_space(4.0);
        ui.label(egui::RichText::new("Background").strong());
        ui.horizontal(|ui| {
            ui.label("Preset:");
            let sel = if self.bg_preset.is_empty() { "none".to_string() } else { self.bg_preset.clone() };
            egui::ComboBox::from_id_salt("bg_preset")
                .selected_text(&sel)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(self.bg_preset.is_empty(), "none").clicked() {
                        self.set_background(String::new());
                    }
                    for p in ["aurora", "sunset", "ocean", "forest"] {
                        if ui.selectable_label(self.bg_preset == p, p).clicked() {
                            self.set_background(format!("grad:{p}"));
                        }
                    }
                });
            ui.label("or image:");
            ui.add(
                egui::TextEdit::singleline(&mut self.bg_path_input)
                    .hint_text("path to image")
                    .desired_width(220.0),
            );
            if ui.button("Browse…").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("Images", &["png", "jpg", "jpeg"])
                    .pick_file()
                {
                    self.bg_path_input = p.to_string_lossy().into_owned();
                }
            }
            if ui.button("Use").clicked() && !self.bg_path_input.trim().is_empty() {
                let p = self.bg_path_input.trim().to_string();
                let dst = self
                    .paths
                    .backgrounds
                    .join(PathBuf::from(&p).file_name().unwrap_or_default());
                if std::fs::copy(&p, &dst).is_ok() {
                    self.set_background(dst.to_string_lossy().into_owned());
                } else {
                    self.set_background(p);
                }
            }
            if ui.button("Clear").clicked() {
                self.set_background(String::new());
            }
        });
        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(format!(
                "engine: {}   master: {}   agent_dir: {}",
                if self.engine_ok { "kern-rust-cuda OK" } else { "kern-rust-cuda MISSING" },
                if self.master_ok { "fireweb-master OK" } else { "fireweb-master MISSING" },
                self.agent_dir_input,
            ))
            .small()
            .color(self.muted_color()),
        );
        if ui.button("Save settings").clicked() {
            self.save_cfg();
            self.status_msg = "saved".into();
        }
    }

    fn apply_theme_static(&self, ctx: &egui::Context) {
        let t = theme(&self.cfg.theme);
        let accent = self.accent_color().unwrap_or(t.accent);
        let mut style = (*ctx.style()).clone();
        style.visuals.dark_mode = t.dark;
        let v = &mut style.visuals;
        v.window_fill = t.bg;
        v.panel_fill = t.panel;
        v.extreme_bg_color = t.bg;
        v.faint_bg_color = t.sidebar;
        v.override_text_color = Some(t.fg);
        v.hyperlink_color = accent;
        v.window_stroke = egui::Stroke::new(1.0_f32, t.border);
        v.widgets.noninteractive.bg_fill = t.panel;
        v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, t.fg);
        v.widgets.inactive.bg_fill = t.panel;
        v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, t.fg);
        v.widgets.hovered.bg_fill = accent.gamma_multiply(0.28);
        v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, t.fg);
        v.widgets.active.bg_fill = accent;
        v.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, if t.dark { egui::Color32::WHITE } else { egui::Color32::BLACK });
        v.widgets.open.bg_fill = t.sidebar;
        v.selection.bg_fill = accent.gamma_multiply(0.45);
        v.selection.stroke = egui::Stroke::new(1.0_f32, accent);
        v.code_bg_color = t.code_bg;
        ctx.set_style(style);
    }

    fn set_background(&mut self, bg: String) {
        if let Some(name) = bg.strip_prefix("grad:") {
            self.bg_preset = name.to_string();
            self.bg_path_input.clear();
        } else {
            self.bg_preset.clear();
            self.bg_path_input = bg.clone();
        }
        self.cfg.background = bg;
        self.save_cfg();
        self.bg_key.clear();
    }

    // ---- status bar ----
    fn status_bar(&self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("statusbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if !self.vram.is_empty() {
                    ui.label(
                        egui::RichText::new(format!("VRAM {} MiB", self.vram))
                            .monospace()
                            .small()
                            .color(self.muted_color()),
                    );
                }
                if let Some(tps) = self.last_tok_s {
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!("{tps:.1} tok/s"))
                            .monospace()
                            .small()
                            .color(self.muted_color()),
                    );
                }
                if self.chat_busy_any() || self.agent_busy {
                    ui.separator();
                    ui.spinner();
                    ui.label(
                        egui::RichText::new(if self.agent_busy { "agent running" } else { "generating" })
                            .small()
                            .color(self.muted_color()),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let model_name = PathBuf::from(&self.cfg.model)
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "no model".into());
                    ui.label(
                        egui::RichText::new(model_name)
                            .monospace()
                            .small()
                            .color(self.muted_color()),
                    );
                });
            });
        });
    }

    // ---- approval modal ----
    fn approval_windows(&mut self, ctx: &egui::Context) {
        if self.pending_approvals.is_empty() {
            return;
        }
        let desc = self.pending_approvals[0].0.clone();
        let mut allow = false;
        let mut deny = false;
        let mut open = true;
        egui::Window::new("! Agent approval")
            .collapsible(false)
            .resizable(true)
            .open(&mut open)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label("Agent wants to run:");
                let mut d = desc.clone();
                ui.add(
                    egui::TextEdit::multiline(&mut d)
                        .font(egui::TextStyle::Monospace)
                        .desired_width(420.0)
                        .desired_rows(6)
                        .interactive(false),
                );
                ui.horizontal(|ui| {
                    allow = ui.button("Allow").clicked();
                    deny = ui.button("Deny").clicked();
                });
            });
        let answer = if allow {
            Some(true)
        } else if deny || !open {
            Some(false)
        } else {
            None
        };
        if let Some(b) = answer {
            let (_, respond) = self.pending_approvals.remove(0);
            let _ = respond.send(b);
        }
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 860.0])
            .with_min_inner_size([900.0, 600.0])
            .with_title("FireWeb"),
        ..Default::default()
    };
    eframe::run_native(
        "FireWeb",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}
