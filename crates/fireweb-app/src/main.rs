//! FireWeb App — native desktop GUI (eframe/egui) for the FireWeb CUDA engine.
//! Rust port of gui/fireweb_gui.py (NiceGUI): chat, agent+MCP, model manager,
//! settings/themes/backgrounds.

mod config;
mod engine;
mod gen;
mod models;
mod tokenizer;
mod tools;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use eframe::egui;
use serde_json::Value;

use config::{Config, Paths};
use engine::ModelInfo;
use tokenizer::{ChatMsg, FwbTokenizer, SharedTokenizer};
use tools::{is_dangerous, load_mcp_config, McpClient, McpServerCfg, McpToolEntry, SharedMcp};

// ---------------------------------------------------------------------------
// messages worker -> UI
// ---------------------------------------------------------------------------

enum Msg {
    Status(String),
    ChatDone(Result<(String, Option<f64>), String>),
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
        model: PathBuf,
        history: Vec<ChatMsg>,
        max_tokens: u32,
        ui: Sender<Msg>,
    },
    Agent {
        model: PathBuf,
        task: String,
        workdir: PathBuf,
        mode: String,
        max_steps: u32,
        mcp_tools: Vec<McpToolEntry>,
        ui: Sender<Msg>,
    },
}

struct Worker {
    toks: HashMap<String, SharedTokenizer>,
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
        };
        while let Ok(job) = rx.recv() {
            match job {
                Job::Chat {
                    model,
                    history,
                    max_tokens,
                    ui,
                } => {
                    let res = (|| -> Result<(String, Option<f64>), String> {
                        let tok = w.tok(&model)?;
                        let ids = tok.chat_template_ids(&history, true, false);
                        if ids.is_empty() {
                            return Err("empty prompt ids".into());
                        }
                        let out = gen::generate(&model, &ids, max_tokens)?;
                        let text = tok.decode(&out.gen_ids, true);
                        Ok((text, out.tok_per_s))
                    })();
                    let _ = ui.send(Msg::ChatDone(res));
                }
                Job::Agent {
                    model,
                    task,
                    workdir,
                    mode,
                    max_steps,
                    mcp_tools,
                    ui,
                } => {
                    run_agent(&mut w, &model, &task, &workdir, &mode, max_steps, &mcp_tools, &ui);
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

    for step in 0..max_steps {
        let res: Result<(), String> = (|| {
            let tok = w.tok(model)?;
            let ids = tok.chat_template_ids(&history, true, false);
            if ids.is_empty() {
                return Err("empty prompt ids".into());
            }
            let out = gen::generate(model, &ids, 700)?;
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
                .map(|(i, m)| format!("[{}] {}: {}", step * 0 + i, m.role, &m.content[..m.content.len().min(300)]))
                .collect();
            log(ui, format!("--- step {} ---\n{}", step + 1, tail.join("\n")));

            let Some(call) = tools::parse_tool_call(&text) else {
                history.push(ChatMsg {
                    role: "user".into(),
                    content: "No tool call found. Reply with a tool call or {\"tool\":\"done\"}.".into(),
                });
                return Ok(());
            };
            let tname = call.get("tool").and_then(|t| t.as_str()).unwrap_or("").to_string();
            let targs = call.get("args").cloned().unwrap_or(Value::Null);
            if tname == "done" {
                let summary = targs
                    .get("summary")
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                log(ui, format!("\nDONE: {summary}"));
                return Err("__done__".into()); // sentinel to break outer loop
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
                    return Ok(());
                }
            }
            let result = tools::exec_tool(&tname, &targs, workdir, mcp_tools);
            let result: String = result.chars().take(12000).collect();
            history.push(ChatMsg {
                role: "user".into(),
                content: format!("[tool {tname} result]\n{result}"),
            });
            Ok(())
        })();
        match res {
            Ok(()) => continue,
            Err(e) if e == "__done__" => break,
            Err(e) => {
                log(ui, format!("agent error: {e}"));
                break;
            }
        }
    }
    log(ui, "\n(step limit reached)".to_string());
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
    chat: Vec<(String, String)>, // (role, content)
    chat_input: String,
    chat_busy: bool,
    last_tok_s: Option<f64>,

    // agent
    agent_task: String,
    agent_log: String,
    agent_busy: bool,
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

fn theme_colors(name: &str) -> (egui::Color32, egui::Color32, egui::Color32, egui::Color32) {
    // (bg, panel, fg, muted)
    match name {
        "light" => (
            egui::Color32::from_rgb(0xf6, 0xf7, 0xfb),
            egui::Color32::from_rgb(0xff, 0xff, 0xff),
            egui::Color32::from_rgb(0x1c, 0x21, 0x30),
            egui::Color32::from_rgb(0x5b, 0x64, 0x78),
        ),
        "midnight" => (
            egui::Color32::from_rgb(0x0a, 0x0e, 0x1a),
            egui::Color32::from_rgb(0x10, 0x18, 0x30),
            egui::Color32::from_rgb(0xdb, 0xe4, 0xff),
            egui::Color32::from_rgb(0x7f, 0x8d, 0xb3),
        ),
        "forest" => (
            egui::Color32::from_rgb(0x0c, 0x15, 0x12),
            egui::Color32::from_rgb(0x13, 0x20, 0x19),
            egui::Color32::from_rgb(0xd8, 0xf0, 0xe4),
            egui::Color32::from_rgb(0x7b, 0xa3, 0x94),
        ),
        _ => (
            egui::Color32::from_rgb(0x0f, 0x11, 0x15),
            egui::Color32::from_rgb(0x17, 0x1a, 0x21),
            egui::Color32::from_rgb(0xe6, 0xe8, 0xee),
            egui::Color32::from_rgb(0x8b, 0x93, 0xa7),
        ),
    }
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
            chat: Vec::new(),
            chat_input: String::new(),
            chat_busy: false,
            last_tok_s: None,
            agent_task: String::new(),
            agent_log: "agent idle".into(),
            agent_busy: false,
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

    fn apply_theme(&mut self, cc: &eframe::CreationContext<'_>) {
        let (bg, panel, fg, muted) = theme_colors(&self.cfg.theme);
        let mut style = (*cc.egui_ctx.style()).clone();
        let mut v = style.visuals.clone();
        v.window_fill = bg;
        v.panel_fill = panel;
        v.extreme_bg_color = bg;
        v.faint_bg_color = panel;
        v.override_text_color = Some(fg);
        v.hyperlink_color = self.accent_color().unwrap_or(egui::Color32::from_rgb(0x7c, 0x5c, 0xff));
        v.widgets.noninteractive.bg_fill = panel;
        v.widgets.noninteractive.fg_stroke.color = fg;
        v.widgets.inactive.bg_fill = panel;
        v.widgets.inactive.fg_stroke.color = fg;
        v.widgets.hovered.bg_fill = self
            .accent_color()
            .unwrap_or(egui::Color32::from_rgb(0x7c, 0x5c, 0xff))
            .gamma_multiply(0.25);
        v.widgets.hovered.fg_stroke.color = fg;
        v.widgets.active.bg_fill = self
            .accent_color()
            .unwrap_or(egui::Color32::from_rgb(0x7c, 0x5c, 0xff));
        v.widgets.active.fg_stroke.color = egui::Color32::WHITE;
        v.selection.bg_fill = self
            .accent_color()
            .unwrap_or(egui::Color32::from_rgb(0x7c, 0x5c, 0xff));
        v.window_stroke = egui::Stroke::new(1.0, muted.gamma_multiply(0.4));
        style.visuals = v;
        cc.egui_ctx.set_style(style);
        cc.egui_ctx.set_pixels_per_point(1.15);
    }

    fn accent_color(&self) -> Option<egui::Color32> {
        let a = self.cfg.accent.trim();
        if a.is_empty() {
            let def = match self.cfg.theme.as_str() {
                "light" => "#5b5bd6",
                "midnight" => "#4da3ff",
                "forest" => "#3ecf8e",
                _ => "#7c5cff",
            };
            return parse_hex(def);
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
                Msg::ChatDone(res) => {
                    self.chat_busy = false;
                    match res {
                        Ok((text, tps)) => {
                            self.last_tok_s = tps;
                            self.chat.push(("assistant".into(), text));
                        }
                        Err(e) => {
                            self.chat.push(("error".into(), e));
                        }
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

    fn send_chat(&mut self) {
        let text = self.chat_input.trim().to_string();
        if text.is_empty() {
            return;
        }
        if self.cfg.model.is_empty() {
            self.status_msg = "pick a model first".into();
            return;
        }
        if self.chat_busy {
            return;
        }
        self.chat_input.clear();
        self.chat.push(("user".into(), text.clone()));
        self.chat_busy = true;

        // build history from last 19 msgs + new user msg
        let mut hist: Vec<ChatMsg> = self
            .chat
            .iter()
            .rev()
            .skip(1) // skip the user msg we just pushed (added below)
            .take(19)
            .rev()
            .filter(|(r, _)| r == "user" || r == "assistant")
            .map(|(r, c)| ChatMsg {
                role: r.clone(),
                content: c.clone(),
            })
            .collect();
        hist.push(ChatMsg {
            role: "user".into(),
            content: text,
        });
        let model = PathBuf::from(&self.cfg.model);
        let max_tokens = self.cfg.max_tokens;
        let ui = self.ui_tx.clone();
        let _ = self.worker.tx.send(Job::Chat {
            model,
            history: hist,
            max_tokens,
            ui,
        });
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

        self.top_bar(ctx);
        self.sidebar(ctx);

        egui::CentralPanel::default().show(ctx, |ui| {
            match self.tab {
                Tab::Chat => self.ui_chat(ctx, ui),
                Tab::Agent => self.ui_agent(ctx, ui),
                Tab::Mcp => self.ui_mcp(ctx, ui),
                Tab::Models => self.ui_models(ctx, ui),
                Tab::Settings => self.ui_settings(ctx, ui),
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
                ui.label(egui::RichText::new("🔥 FireWeb").size(18.0).strong());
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
                        ui.label(egui::RichText::new(&self.status_msg.clone()).small().color(self.muted_color()));
                    }
                });
            });
        });
    }

    fn muted_color(&self) -> egui::Color32 {
        let (_, _, _, m) = theme_colors(&self.cfg.theme);
        m
    }

    fn fg_color(&self) -> egui::Color32 {
        let (_, _, f, _) = theme_colors(&self.cfg.theme);
        f
    }

    fn sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("sidebar")
            .resizable(true)
            .default_width(240.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Model").small().color(self.muted_color()));
                let filter = self.model_filter.clone();
                let mut changed = false;
                let mut picked: Option<String> = None;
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
                if self.models.is_empty() {
                    ui.label(egui::RichText::new("no models — add in Models tab").small().color(self.muted_color()));
                }
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);

                let tabs = [
                    (Tab::Chat, "💬 Chat"),
                    (Tab::Agent, "🤖 Agent"),
                    (Tab::Mcp, "🔌 MCP"),
                    (Tab::Models, "📦 Models"),
                    (Tab::Settings, "⚙ Settings"),
                ];
                for (t, label) in tabs {
                    if ui.selectable_label(self.tab == t, label).clicked() {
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

    fn status_bar(&self, ctx: &eguf::Context) {}
}
