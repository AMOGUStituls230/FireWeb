//! Agent tools (local fs/shell/web) + stdio JSON-RPC MCP client.
//! Port of the tool layer in gui/fireweb_gui.py.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// local tools
// ---------------------------------------------------------------------------

pub fn resolve(workdir: &Path, p: &str) -> PathBuf {
    let q = Path::new(p);
    if q.is_absolute() {
        q.to_path_buf()
    } else {
        workdir.join(q)
    }
}

fn arg_str(args: &Value, key: &str) -> String {
    args.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string()
}

fn arg_usize(args: &Value, key: &str, default: usize) -> usize {
    args.get(key).and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(default)
}

fn tool_list_dir(workdir: &Path, args: &Value) -> String {
    let p = arg_str(args, "path");
    let d = resolve(workdir, if p.is_empty() { "." } else { &p });
    match std::fs::read_dir(&d) {
        Ok(rd) => {
            let mut names: Vec<String> = rd
                .flatten()
                .map(|e| {
                    let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                    format!("{}{}", e.file_name().to_string_lossy(), if is_dir { "/" } else { "" })
                })
                .collect();
            names.sort();
            names.truncate(500);
            names.join("\n")
        }
        Err(e) => format!("not a dir: {} ({e})", d.display()),
    }
}

fn tool_read_file(workdir: &Path, args: &Value) -> String {
    let p = arg_str(args, "path");
    let f = resolve(workdir, &p);
    let max = arg_usize(args, "max_bytes", 60000);
    match std::fs::read(&f) {
        Ok(data) => {
            let data = &data[..data.len().min(max)];
            String::from_utf8_lossy(data).into_owned()
        }
        Err(e) => format!("read error: {e}"),
    }
}

fn tool_write_file(workdir: &Path, args: &Value) -> String {
    let p = arg_str(args, "path");
    let content = arg_str(args, "content");
    let f = resolve(workdir, &p);
    if let Some(parent) = f.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(&f, &content) {
        Ok(()) => format!("wrote {} ({} chars)", f.display(), content.len()),
        Err(e) => format!("write error: {e}"),
    }
}

fn tool_append_file(workdir: &Path, args: &Value) -> String {
    use std::io::Write as _;
    let p = arg_str(args, "path");
    let content = arg_str(args, "content");
    let f = resolve(workdir, &p);
    if let Some(parent) = f.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::OpenOptions::new().create(true).append(true).open(&f) {
        Ok(mut fh) => match fh.write_all(content.as_bytes()) {
            Ok(()) => format!("appended to {}", f.display()),
            Err(e) => format!("append error: {e}"),
        },
        Err(e) => format!("append error: {e}"),
    }
}

fn tool_run_command(workdir: &Path, args: &Value) -> String {
    let cmd = arg_str(args, "cmd");
    if cmd.is_empty() {
        return "missing cmd".into();
    }
    let timeout = arg_usize(args, "timeout", 120).min(600);
    let mut command = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", &cmd]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", &cmd]);
        c
    };
    command
        .current_dir(workdir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return format!("spawn error: {e}"),
    };
    let deadline = Instant::now() + Duration::from_secs(timeout as u64);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() > deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return "command timed out".into();
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return format!("wait error: {e}"),
        }
    }
    let out = match child.wait_with_output() {
        Ok(o) => o,
        Err(e) => return format!("wait error: {e}"),
    };
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    if s.len() > 8000 {
        s = s[s.len() - 8000..].to_string();
    }
    s
}

fn tool_web_search(args: &Value) -> String {
    let query = arg_str(args, "query");
    if query.is_empty() {
        return "missing query".into();
    }
    let n = arg_usize(args, "n", 5).min(10);
    // DuckDuckGo instant answer API first
    let api = format!(
        "https://api.duckduckgo.com/?q={}&format=json&no_html=1&skip_disambig=1",
        urlencoding(&query)
    );
    let mut collected: Vec<String> = Vec::new();
    if let Ok(resp) = ureq::get(&api).timeout(Duration::from_secs(15)).call() {
        if let Ok(v) = serde_json::from_str::<Value>(&resp.into_string().unwrap_or_default()) {
            if let Some(a) = v.get("AbstractText").and_then(|x| x.as_str()) {
                if !a.is_empty() {
                    collected.push(format!("Abstract: {a}"));
                }
            }
        }
    }
    // Lite HTML results
    let lite = format!(
        "https://lite.duckduckgo.com/lite/?q={}",
        urlencoding(&query)
    );
    match ureq::get(&lite).timeout(Duration::from_secs(15)).call() {
        Ok(resp) => {
            let html = resp.into_string().unwrap_or_default();
            // crude extraction of result links: <a rel="nofollow" href="...">title</a>
            let re = regex::Regex::new(
                r#"<a[^>]+class='result-link'[^>]+href="([^"]+)"[^>]*>(.*?)</a>"#,
            )
            .or_else(|_| {
                regex::Regex::new(r#"<a[^>]+href="(https?://[^"]+)"[^>]*>([^<]{3,120})</a>"#)
            });
            if let Ok(re) = re {
                let mut count = 0;
                for cap in re.captures_iter(&html) {
                    if count >= n {
                        break;
                    }
                    let url = cap.get(1).map(|m| m.as_str()).unwrap_or("");
                    let title = strip_tags(cap.get(2).map(|m| m.as_str()).unwrap_or(""));
                    if url.contains("duckduckgo.com") || title.is_empty() {
                        continue;
                    }
                    collected.push(format!("{title}\n{url}"));
                    count += 1;
                }
            }
            if collected.is_empty() {
                // fallback: raw text-ish html
                let text = strip_tags(&html);
                let text: String = text.chars().take(8000).collect();
                if !text.trim().is_empty() {
                    return text;
                }
            }
        }
        Err(e) => {
            if collected.is_empty() {
                return format!("search failed: {e}");
            }
        }
    }
    collected.join("\n\n")
}

fn urlencoding(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn strip_tags(html: &str) -> String {
    let re = regex::Regex::new(r"<[^>]+>").unwrap();
    let s = re.replace_all(html, " ");
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub const LOCAL_TOOL_NAMES: &[&str] = &[
    "list_dir",
    "read_file",
    "write_file",
    "append_file",
    "run_command",
    "web_search",
];

pub fn local_tool_desc() -> String {
    "list_dir {path?}, read_file {path,max_bytes?}, write_file {path,content}, append_file {path,content}, run_command {cmd,timeout?}, web_search {query,n?}"
        .to_string()
}

pub fn is_dangerous(name: &str) -> bool {
    matches!(name, "write_file" | "append_file" | "run_command") || name.starts_with("mcp_")
}

// ---------------------------------------------------------------------------
// MCP stdio JSON-RPC client
// ---------------------------------------------------------------------------

pub struct McpClient {
    pub name: String,
    child: Child,
    stdin: ChildStdin,
    lines_rx: mpsc::Receiver<String>,
    next_id: u64,
}

impl McpClient {
    pub fn spawn(
        name: &str,
        command: &str,
        args: &[String],
        env: &HashMap<String, String>,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().map_err(|e| format!("spawn {command}: {e}"))?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = child.stdout.take().ok_or("no stdout")?;
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(l) => {
                        if tx.send(l).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        let mut c = Self {
            name: name.to_string(),
            child,
            stdin,
            lines_rx: rx,
            next_id: 0,
        };
        c.rpc(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "fireweb-app", "version": "0.1"}
            }),
            Duration::from_secs(30),
        )?;
        c.notify("notifications/initialized", json!({}))?;
        Ok(c)
    }

    fn send(&mut self, obj: &Value) -> Result<(), String> {
        let mut line = serde_json::to_string(obj).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        self.send(&json!({"jsonrpc": "2.0", "method": method, "params": params}))
    }

    pub fn rpc(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value, String> {
        self.next_id += 1;
        let rid = self.next_id;
        self.send(&json!({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}))?;
        let deadline = Instant::now() + timeout;
        loop {
            let remain = deadline.saturating_duration_since(Instant::now());
            if remain.is_zero() {
                return Err(format!("timeout in {method}"));
            }
            match self.lines_rx.recv_timeout(remain.min(Duration::from_secs(1))) {
                Ok(line) => {
                    let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    if msg.get("id").and_then(|v| v.as_u64()) == Some(rid) {
                        if let Some(err) = msg.get("error") {
                            return Err(format!("{err}"));
                        }
                        return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("mcp server closed".into());
                }
            }
        }
    }

    pub fn list_tools(&mut self) -> Result<Vec<Value>, String> {
        let res = self.rpc("tools/list", json!({}), Duration::from_secs(30))?;
        Ok(res
            .get("tools")
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default())
    }

    pub fn call_tool(&mut self, name: &str, arguments: Value) -> Result<String, String> {
        let res = self.rpc(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
            Duration::from_secs(120),
        )?;
        let parts = res.get("content").and_then(|c| c.as_array());
        let mut out = String::new();
        if let Some(parts) = parts {
            for p in parts {
                if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
        }
        if out.is_empty() {
            out = res.to_string();
        }
        Ok(out)
    }

    pub fn close(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

pub type SharedMcp = Arc<Mutex<McpClient>>;

#[derive(Clone)]
pub struct McpToolEntry {
    pub full_name: String, // mcp_<server>_<tool>
    pub server: String,
    pub tool_name: String,
    pub description: String,
    pub client: SharedMcp,
}

// ---------------------------------------------------------------------------
// mcp.json loading + tool dispatch
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct McpServerCfg {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
}

pub fn load_mcp_config(path: &Path) -> Vec<McpServerCfg> {
    let Ok(s) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<Value>(&s) else {
        return Vec::new();
    };
    let servers = if v.is_array() {
        v.as_array().unwrap().clone()
    } else {
        v.get("servers")
            .and_then(|s| s.as_array())
            .cloned()
            .unwrap_or_default()
    };
    servers
        .iter()
        .filter_map(|s| {
            let name = s.get("name").and_then(|x| x.as_str())?.to_string();
            let command = s.get("command").and_then(|x| x.as_str())?.to_string();
            let args = s
                .get("args")
                .and_then(|a| a.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let env = s
                .get("env")
                .and_then(|e| e.as_object())
                .map(|o| {
                    o.iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                        .collect()
                })
                .unwrap_or_default();
            Some(McpServerCfg {
                name,
                command,
                args,
                env,
            })
        })
        .collect()
}

pub fn exec_tool(
    name: &str,
    args: &Value,
    workdir: &Path,
    mcp_tools: &[McpToolEntry],
) -> String {
    match name {
        "list_dir" => tool_list_dir(workdir, args),
        "read_file" => tool_read_file(workdir, args),
        "write_file" => tool_write_file(workdir, args),
        "append_file" => tool_append_file(workdir, args),
        "run_command" => tool_run_command(workdir, args),
        "web_search" => tool_web_search(args),
        _ => {
            for t in mcp_tools {
                if t.full_name == name {
                    match t.client.lock() {
                        Ok(mut c) => {
                            return match c.call_tool(&t.tool_name, args.clone()) {
                                Ok(s) => s.chars().take(12000).collect(),
                                Err(e) => format!("mcp error: {e}"),
                            };
                        }
                        Err(_) => return "mcp client poisoned".into(),
                    }
                }
            }
            format!("unknown tool: {name}")
        }
    }
}

// ---------------------------------------------------------------------------
// agent loop helpers
// ---------------------------------------------------------------------------

pub const AGENT_SYSTEM: &str = "You are FireWeb Agent, an autonomous coding assistant running inside a desktop app.\nYou have tools. To use a tool, output EXACTLY one JSON object per line:\n{\"tool\": \"<name>\", \"args\": {...}}\nAfter the tool result is returned, continue. When finished, output:\n{\"tool\": \"done\", \"args\": {\"summary\": \"...\"}}\nAvailable tools: {tools}\nRules: work only inside the working directory unless a tool needs otherwise.\nNever invent file contents — read files before editing them.\n";

/// Extract the last {...} JSON tool call from model output (port of parse_tool_call).
pub fn parse_tool_call(text: &str) -> Option<Value> {
    // 1) reversed line scan
    for line in text.trim().lines().rev() {
        let line = line.trim();
        if line.starts_with('{') && line.contains("\"tool\"") {
            if let Ok(obj) = serde_json::from_str::<Value>(line) {
                if obj.get("tool").is_some() {
                    return Some(obj);
                }
            }
        }
    }
    // 2) fenced ```json blocks
    let mut blocks: Vec<&str> = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        let after = &rest[start + 3..];
        let after = after.trim_start_matches("json").trim_start();
        if let Some(end) = after.find("```") {
            blocks.push(&after[..end]);
            rest = &after[end + 3..];
        } else {
            break;
        }
    }
    for cand in blocks.iter().rev() {
        if let Ok(obj) = serde_json::from_str::<Value>(cand.trim()) {
            if obj.get("tool").is_some() {
                return Some(obj);
            }
        }
    }
    // 3) whole text / last {...} span fallback
    if let Ok(obj) = serde_json::from_str::<Value>(text.trim()) {
        if obj.get("tool").is_some() {
            return Some(obj);
        }
    }
    if let Some(start) = text.rfind('{') {
        if let Some(end) = text.rfind('}') {
            if end > start {
                if let Ok(obj) = serde_json::from_str::<Value>(&text[start..=end]) {
                    if obj.get("tool").is_some() {
                        return Some(obj);
                    }
                }
            }
        }
    }
    None
}
