"""FireWeb Chat — minimal desktop GUI for the FireWeb CUDA engine.

Chat mode, agent mode (tool use + MCP), model manager (.fwb/.gguf with
auto-conversion), DuckDuckGo web search, themes/backgrounds, strict vs
full-access agent permissions.

First run auto-installs missing pip deps. Data lives in ~/.FireWeb/.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# bootstrap: auto-install deps on first run
# ---------------------------------------------------------------------------
REQUIRED = ["nicegui>=2.0", "pywebview>=5.0", "duckduckgo-search>=6.0", "pillow>=10.0"]


def ensure_deps():
    if getattr(sys, "frozen", False):
        return  # deps are bundled into the exe
    missing = []
    for pkg in ("nicegui", "webview", "duckduckgo_search", "PIL"):
        try:
            __import__(pkg)
        except Exception:
            missing.append(pkg)
    if missing:
        print(f"[fireweb-gui] installing deps: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", *REQUIRED])


ensure_deps()

import asyncio  # noqa: E402

from nicegui import app, ui  # noqa: E402

# ---------------------------------------------------------------------------
# paths / config
# ---------------------------------------------------------------------------
HOME = Path.home()
DATA = HOME / ".FireWeb"
MODELS_DIR = DATA / "models"
BG_DIR = DATA / "backgrounds"
CONFIG_PATH = DATA / "config.json"
MCP_PATH = DATA / "mcp.json"
for d in (DATA, MODELS_DIR, BG_DIR):
    d.mkdir(parents=True, exist_ok=True)

if getattr(sys, "frozen", False):
    REPO = Path(sys._MEIPASS)
else:
    REPO = Path(__file__).resolve().parents[1]
PY_DIR = REPO / "python"
if PY_DIR.is_dir() and str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))


def find_exe(name: str) -> str | None:
    """Locate a bundled engine binary next to the app or in the repo."""
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else REPO / "target" / "release"
    cands = [
        exe_dir / name,
        exe_dir / f"{name}.exe",
        DATA / "bin" / name,
        DATA / "bin" / f"{name}.exe",
        REPO / "target" / "release" / name,
        REPO / "target" / "release" / f"{name}.exe",
    ]
    env = os.environ.get(f"FIREWEB_{name.upper().replace('-', '_')}")
    if env:
        cands.insert(0, Path(env))
    for c in cands:
        if c.exists():
            return str(c)
    return shutil.which(name)


KERN = find_exe("kern-rust-cuda")
MASTER = find_exe("fireweb-master")

DEFAULT_CONFIG = {
    "model": "",
    "max_tokens": 512,
    "temperature_note": "greedy (engine is deterministic)",
    "theme": "dark",
    "accent": "#7c5cff",
    "background": "",
    "agent_dir": str(HOME),
    "agent_mode": "strict",  # strict | full
    "max_agent_steps": 12,
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    try:
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    except Exception:
        pass
    return cfg


def save_config(cfg: dict):
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


CFG = load_config()
STATE = {
    "models": [],          # [{name, path}]
    "chat_history": [],    # [{role, content}]
    "agent_log": [],
    "agent_busy": False,
    "pending_approvals": [],  # queue of callables awaiting user OK
    "mcp_tools": {},       # server_name -> [tool dicts]
    "mcp_clients": {},
}


# ---------------------------------------------------------------------------
# model management
# ---------------------------------------------------------------------------
def scan_models():
    STATE["models"] = [
        {"name": p.stem, "path": str(p)}
        for p in sorted(MODELS_DIR.glob("*.fwb"))
    ]
    # also surface repo models for convenience
    repo_models = REPO / "models" if not getattr(sys,"frozen",False) else Path("NUL")
    if repo_models.is_dir():
        for p in sorted(repo_models.glob("*.fwb")):
            if not any(m["path"] == str(p) for m in STATE["models"]):
                STATE["models"].append({"name": p.stem + " (repo)", "path": str(p)})


def convert_gguf(gguf: Path) -> Path:
    out = MODELS_DIR / (gguf.stem + ".fwb")
    if MASTER:
        subprocess.check_call([MASTER, "convert", str(gguf), str(out)])
    else:
        from fireweb_cli.model_format import convert_gguf_to_fwb
        convert_gguf_to_fwb(str(gguf), str(out))
    return out


async def add_model_paths(paths: list[str]):
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            ui.notify(f"not found: {raw}", type="negative")
            continue
        if p.suffix.lower() == ".gguf":
            ui.notify(f"converting {p.name} -> .fwb (may take a while)…", type="ongoing")
            try:
                out = await asyncio.to_thread(convert_gguf, p)
            except Exception as e:
                ui.notify(f"convert failed: {e}", type="negative")
                continue
            target = out
        else:
            target = MODELS_DIR / p.name
            if p.resolve() != target.resolve():
                shutil.copy2(p, target)
        scan_models()
        CFG["model"] = str(target)
        save_config(CFG)
        ui.notify(f"model added: {target.name}", type="positive")
    refresh_model_select()


# ---------------------------------------------------------------------------
# generation backend
# ---------------------------------------------------------------------------
def gen_ids(model_path: str, ids: list[int], max_tokens: int):
    from fireweb.rust_backend import generate_rust
    return generate_rust(Path(model_path), ids, max_tokens)


def chat_template_ids(model_path: str, history: list[dict]) -> list[int]:
    from fireweb.tokenizer import FireWebTokenizer
    tok = FireWebTokenizer.from_pretrained(Path(model_path))
    try:
        return tok.apply_chat_template(
            history, tokenize=True, add_generation_prompt=True,
            enable_thinking=False)
    except Exception:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in history)
        return tok.encode(text)


# ---------------------------------------------------------------------------
# agent tools
# ---------------------------------------------------------------------------
WORKDIR = Path(CFG["agent_dir"])
APPROVALS = {"list_dir", "read_file"}
DANGEROUS = {"write_file", "append_file", "run_command"}


def _resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (WORKDIR / q)


def tool_list_dir(path: str = ".") -> str:
    d = _resolve(path)
    if not d.is_dir():
        return f"not a dir: {d}"
    return "\n".join(sorted(x.name + ("/" if x.is_dir() else "")
                          for x in d.iterdir())[:500])


def tool_read_file(path: str, max_bytes: int = 60000) -> str:
    f = _resolve(path)
    try:
        data = f.read_bytes()[:max_bytes]
        return data.decode("utf-8", errors="replace")
    except Exception as e:
        return f"read error: {e}"


def tool_write_file(path: str, content: str) -> str:
    f = _resolve(path)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(content, encoding="utf-8")
    return f"wrote {f} ({len(content)} chars)"


def tool_append_file(path: str, content: str) -> str:
    f = _resolve(path)
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a", encoding="utf-8") as fh:
        fh.write(content)
    return f"appended to {f}"


def tool_run_command(cmd: str, timeout: int = 120) -> str:
    try:
        p = subprocess.run(cmd, shell=True, cwd=str(WORKDIR),
                           capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr)[-8000:]
    except subprocess.TimeoutExpired:
        return "command timed out"


def tool_web_search(query: str, n: int = 5) -> str:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            rows = list(ddgs.text(query, max_results=n))
        return "\n\n".join(f"{r.get('title','')}\n{r.get('href','')}\n{r.get('body','')}"
                            for r in rows)
    except Exception as e:
        # fallback: DDG lite html
        try:
            url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query)
            html = urllib.request.urlopen(url, timeout=15).read().decode("utf-8", "replace")
            return html[:8000]
        except Exception as e2:
            return f"search failed: {e}; fallback: {e2}"


LOCAL_TOOLS = {
    "list_dir": (tool_list_dir, "List directory. args: {path}"),
    "read_file": (tool_read_file, "Read file. args: {path, max_bytes?}"),
    "write_file": (tool_write_file, "Write file. args: {path, content}"),
    "append_file": (tool_append_file, "Append to file. args: {path, content}"),
    "run_command": (tool_run_command, "Run shell command in workdir. args: {cmd, timeout?}"),
    "web_search": (tool_web_search, "Web search (DuckDuckGo). args: {query, n?}"),
}


# ---------------------------------------------------------------------------
# MCP (stdio JSON-RPC)
# ---------------------------------------------------------------------------
class McpClient:
    def __init__(self, name: str, command: str, args: list[str]):
        self.name = name
        self.proc = subprocess.Popen(
            [command, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._id = 0
        self._rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "fireweb-gui", "version": "0.1"}})
        self._notify("notifications/initialized", {})

    def _send(self, obj: dict):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _rpc(self, method: str, params: dict, timeout=30):
        self._id += 1
        rid = self._id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("mcp server closed")
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(str(msg["error"]))
                return msg.get("result", {})
        raise TimeoutError(method)

    def _notify(self, method: str, params: dict):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def list_tools(self):
        res = self._rpc("tools/list", {})
        return res.get("tools", [])

    def call_tool(self, name: str, arguments: dict):
        res = self._rpc("tools/call", {"name": name, "arguments": arguments}, timeout=120)
        parts = res.get("content", [])
        return "\n".join(p.get("text", "") for p in parts if isinstance(p, dict))

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass


def load_mcp_config() -> list[dict]:
    try:
        data = json.loads(MCP_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data.get("servers", [])
        return data if isinstance(data, list) else []
    except Exception:
        return []


def mcp_start_all():
    for srv in load_mcp_config():
        name = srv.get("name", "mcp")
        try:
            c = McpClient(name, srv["command"], srv.get("args", []))
            tools = c.list_tools()
            STATE["mcp_clients"][name] = c
            STATE["mcp_tools"][name] = tools
        except Exception as e:
            STATE["mcp_tools"][name] = []
            print(f"[mcp] {name} failed: {e}")


def mcp_tool_names() -> dict[str, str]:
    """tool_name -> server_name for all MCP tools."""
    out = {}
    for srv, tools in STATE["mcp_tools"].items():
        for t in tools:
            out[f"mcp_{srv}_{t.get('name','')}"] = srv
    return out


# ---------------------------------------------------------------------------
# agent loop
# ---------------------------------------------------------------------------
AGENT_SYSTEM = """You are FireWeb Agent, an autonomous coding assistant running inside a desktop app.
You have tools. To use a tool, output EXACTLY one JSON object per line:
{"tool": "<name>", "args": {...}}
After the tool result is returned, continue. When finished, output:
{"tool": "done", "args": {"summary": "..."}}
Available tools: {tools}
Rules: work only inside the working directory unless a tool needs otherwise.
Never invent file contents — read files before editing them.
"""


def parse_tool_call(text: str):
    """Extract last {...} JSON tool call from model output."""
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and '"tool"' in line:
            try:
                return json.loads(line)
            except Exception:
                continue
    # try fenced block
    import re
    m = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    for cand in reversed(m):
        try:
            obj = json.loads(cand)
            if "tool" in obj:
                return obj
        except Exception:
            pass
    return None


def exec_tool(name: str, args: dict) -> str:
    if name in LOCAL_TOOLS:
        fn, _ = LOCAL_TOOLS[name]
        try:
            return str(fn(**{k: v for k, v in args.items() if v is not None}))[:12000]
        except Exception as e:
            return f"tool error: {e}"
    for srv, tools in STATE["mcp_tools"].items():
        for t in tools:
            if f"mcp_{srv}_{t.get('name','')}" == name:
                c = STATE["mcp_clients"].get(srv)
                if not c:
                    return "mcp server not running"
                try:
                    return c.call_tool(t["name"], args)[:12000]
                except Exception as e:
                    return f"mcp error: {e}"
    return f"unknown tool: {name}"


async def agent_run(task: str):
    if STATE["agent_busy"]:
        ui.notify("agent already running", type="warning")
        return
    if not CFG.get("model"):
        ui.notify("pick a model first", type="warning")
        return
    STATE["agent_busy"] = True
    agent_log.clear()
    tools_desc = ", ".join(list(LOCAL_TOOLS) + list(mcp_tool_names()))
    sys_prompt = AGENT_SYSTEM.format(tools=tools_desc)
    history = [{"role": "system", "content": sys_prompt},
               {"role": "user", "content": task}]
    steps = int(CFG.get("max_agent_steps", 12))
    mode = CFG.get("agent_mode", "strict")
    try:
        for step in range(steps):
            ids = await asyncio.to_thread(chat_template_ids, CFG["model"], history)
            gen, raw = await asyncio.to_thread(
                gen_ids, CFG["model"], ids, 700)
            text = ""
            try:
                from fireweb.tokenizer import FireWebTokenizer
                text = FireWebTokenizer.from_pretrained(
                    Path(CFG["model"])).decode(gen, skip_special_tokens=True)
            except Exception:
                text = str(gen)
            history.append({"role": "assistant", "content": text})
            call = parse_tool_call(text)
            agent_log.value = ("\n".join(
                f"[{i}] {m['role']}: {m['content'][:300]}"
                for i, m in enumerate(history[-4:], start=max(0, len(history) - 4))))
            if not call:
                history.append({"role": "user", "content":
                                "No tool call found. Reply with a tool call or {\"tool\":\"done\"}."})
                continue
            tname, targs = call.get("tool", ""), call.get("args", {}) or {}
            if tname == "done":
                agent_log.value = agent_log.value + f"\n\nDONE: {targs.get('summary','')}"
                break
            # permission gate
            needs_approval = (mode == "strict" and
                              (tname in DANGEROUS or tname.startswith("mcp_")))
            if needs_approval:
                ok = await ask_approval(f"{tname} {json.dumps(targs)[:300]}")
                if not ok:
                    history.append({"role": "user", "content":
                                    f"User DENIED tool {tname}. Choose another approach or finish."})
                    continue
            result = await asyncio.to_thread(exec_tool, tname, targs)
            history.append({"role": "user", "content": f"[tool {tname} result]\n{result}"})
        else:
            agent_log.value = agent_log.value + "\n\n(step limit reached)"
    finally:
        STATE["agent_busy"] = False


async def ask_approval(desc: str) -> bool:
    loop = asyncio.get_event_loop()
    fut = loop.create_future()
    STATE["pending_approvals"].append((desc, fut))
    approve_dialog.content = desc
    approve_dialog.open()
    return await fut


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
THEMES = {
    "dark": {"bg": "#0f1115", "panel": "#171a21", "fg": "#e6e8ee", "muted": "#8b93a7", "accent": "#7c5cff"},
    "light": {"bg": "#f6f7fb", "panel": "#ffffff", "fg": "#1c2130", "muted": "#5b6478", "accent": "#5b5bd6"},
    "midnight": {"bg": "#0a0e1a", "panel": "#101830", "fg": "#dbe4ff", "muted": "#7f8db3", "accent": "#4da3ff"},
    "forest": {"bg": "#0c1512", "panel": "#132019", "fg": "#d8f0e4", "muted": "#7ba394", "accent": "#3ecf8e"},
}


def apply_theme():
    t = THEMES.get(CFG.get("theme", "dark"), THEMES["dark"])
    accent = CFG.get("accent") or t["accent"]
    ui.colors(primary=accent)
    bg_css = ""
    if CFG.get("background"):
        bg_css = f"body {{ background-image: url('file:///{CFG['background']}'); background-size: cover; }}"
    ui.add_head_html(f"""
    <style>
      body {{ background: {t['bg']}; color: {t['fg']}; }}
      .q-card, .nicegui-content {{ background: {t['panel']} !important; color: {t['fg']}; }}
      .text-muted {{ color: {t['muted']} !important; }}
      {bg_css}
    </style>""")


def refresh_model_select():
    if model_select:
        model_select.options = {m["name"]: m["path"] for m in STATE["models"]}
        if CFG.get("model") in {m["path"] for m in STATE["models"]}:
            model_select.value = CFG["model"]


chat_area = None
agent_log = None
model_select = None
approve_dialog = None
approve_result = {"ok": False}


def build_ui():
    global chat_area, agent_log, model_select, approve_dialog
    scan_models()
    threading.Thread(target=mcp_start_all, daemon=True).start()
    apply_theme()

    ui.page_title("FireWeb Chat")
    with ui.header().classes("items-center gap-3 px-4"):
        ui.label("FireWeb").classes("text-xl font-bold")
        ui.label("CUDA inference engine").classes("text-muted text-sm")
        ui.space()
        ui.button("+ Model", on_click=lambda: model_dialog.open()).props("dense outline")
        ui.button("Settings", on_click=lambda: settings_dialog.open()).props("dense outline")

    with ui.tabs().classes("w-full") as tabs:
        tab_chat = ui.tab("Chat")
        tab_agent = ui.tab("Agent")
        tab_mcp = ui.tab("MCP")
        tab_models = ui.tab("Models")

    def decode_ids(model_path, gen):
        try:
            from fireweb.tokenizer import FireWebTokenizer
            return FireWebTokenizer.from_pretrained(
                Path(model_path)).decode(gen, skip_special_tokens=True)
        except Exception:
            return " ".join(str(t) for t in gen)

    # ---- Chat ----
    with ui.tab_panels(tabs, value=tab_chat).classes("w-full flex-grow"):
        with ui.tab_panel(tab_chat):
            with ui.row().classes("w-full items-center gap-3 px-4 py-2"):
                model_select = ui.select(
                    {m["name"]: m["path"] for m in STATE["models"]},
                    value=CFG.get("model") or None,
                    label="Model").classes("w-96")
                model_select.on_value_change(
                    lambda e: (CFG.update(model=e.value), save_config(CFG)))
            chat_area = ui.column().classes(
                "w-full flex-grow overflow-auto px-4 pb-2 gap-2")
            with ui.row().classes("w-full items-end gap-2 px-4 pb-4"):
                chat_input = ui.textarea(label="Message").classes("flex-grow").props("autogrow")

                async def send():
                    text = (chat_input.value or "").strip()
                    if not text:
                        return
                    chat_input.value = ""
                    if not model_select.value:
                        ui.notify("pick a model first", type="warning")
                        return
                    history = STATE["chat_history"] + [{"role": "user", "content": text}]
                    with chat_area:
                        ui.markdown(f"**You:** {text}").classes("self-end")
                        bubble = ui.markdown("*…*")
                    try:
                        ids = await asyncio.to_thread(
                            chat_template_ids, model_select.value, history)
                        gen, raw = await asyncio.to_thread(
                            gen_ids, model_select.value, ids, int(CFG["max_tokens"]))
                        reply = decode_ids(model_select.value, gen)
                        rate = ""
                        import re as _re
                        m = _re.search(r"([0-9.]+) tok/s", raw or "")
                        if m:
                            rate = f" · {m.group(1)} tok/s"
                        bubble.delete()
                        ui.markdown(reply + (f"\n\n*{rate.strip(' ·')}*" if rate else ""))
                        STATE["chat_history"] = history + [{"role": "assistant", "content": reply}]
                        # keep last 20 turns to bound prompt size
                        STATE["chat_history"] = STATE["chat_history"][-20:]
                    except Exception as e:
                        bubble.delete()
                        ui.markdown(f"**error:** {e}")
                    chat_area.scroll_to(percent=1.0)

                ui.button("Send", on_click=send).props("color=primary")
                chat_input.on("keydown.enter", send)

        # ---- Agent ----
        with ui.tab_panel(tab_agent):
            with ui.row().classes("w-full items-center gap-3 px-4 py-2"):
                agent_dir_input = ui.input("Workdir", value=CFG["agent_dir"]).classes("w-96")
                agent_dir_input.on_value_change(
                    lambda e: (globals().update(WORKDIR=Path(e.value)),
                               CFG.update(agent_dir=e.value), save_config(CFG)))
                mode_sel = ui.select({"strict": "Strict (approve changes)",
                                      "full": "Full access"},
                                     value=CFG.get("agent_mode", "strict"),
                                     label="Agent mode").classes("w-64")
                mode_sel.on_value_change(
                    lambda e: (CFG.update(agent_mode=e.value), save_config(CFG)))
            with ui.row().classes("w-full gap-2 px-4"):
                agent_task = ui.input("Task for agent").classes("flex-grow")

                async def run_agent():
                    task = (agent_task.value or "").strip()
                    if task:
                        agent_task.value = ""
                        await agent_run(task)

                ui.button("Run agent", on_click=run_agent).props("color=primary")
            agent_log = ui.textarea(label="Agent log").classes("w-full h-96 font-mono")
            agent_log.value = "agent idle"

        # ---- MCP ----
        with ui.tab_panel(tab_mcp):
            ui.label("MCP servers (stdio, JSON-RPC). Config: ~/.FireWeb/mcp.json").classes("px-4 py-2 text-muted")
            mcp_list = ui.column().classes("w-full px-4 gap-1")

            def render_mcp():
                try:
                    mcp_list.clear()
                    with mcp_list:
                        for srv, tools in STATE["mcp_tools"].items():
                            with ui.row().classes("items-center gap-2"):
                                ui.label(f"[ok] {srv}").classes("font-bold")
                                ui.label(f"{len(tools)} tools").classes("text-muted text-sm")
                        if not STATE["mcp_tools"]:
                            ui.label("no MCP servers configured").classes("text-muted")
                            ui.label('{"servers":[{"name":"x","command":"npx","args":["-y","pkg"]}]} '
                                     "-> ~/.FireWeb/mcp.json, restart app").classes("text-muted text-xs")
                except Exception as e:
                    ui.notify(f"MCP render error: {e}", type="negative")
            render_mcp()
            ui.button("Refresh", on_click=render_mcp).props("dense outline").classes("mx-4")

        # ---- Models ----
        with ui.tab_panel(tab_models):
            ui.label("Models in ~/.FireWeb/models + repo").classes("px-4 py-2 text-muted")
            models_col = ui.column().classes("w-full px-4 gap-1")

            def render_models():
                models_col.clear()
                with models_col:
                    for m in STATE["models"]:
                        with ui.row().classes("items-center gap-3"):
                            ui.label(m["name"]).classes("font-mono")
                            ui.label(m["path"]).classes("text-muted text-xs flex-grow")
                            if Path(m["path"]).exists():
                                sz = Path(m["path"]).stat().st_size / 1e9
                                ui.label(f"{sz:.2f} GB").classes("text-muted text-sm")
            render_models()

    # ---- dialogs ----
    global model_dialog, settings_dialog
    model_dialog = ui.dialog()
    with model_dialog, ui.card().classes("w-[42rem]"):
        ui.label("Add model (.fwb or .gguf — gguf auto-converts)").classes("text-lg font-bold")
        path_input = ui.input("Path to .fwb / .gguf").classes("w-full")

        async def pick_and_add():
            try:
                import webview
                paths = webview.windows[0].create_file_dialog(
                    webview.OPEN_DIALOG, allow_multiple=True,
                    file_types=("Models (*.fwb;*.gguf)",))
                if paths:
                    path_input.value = paths[0] if isinstance(paths, (tuple, list)) else paths
            except Exception:
                pass

        ui.button("Browse…", on_click=pick_and_add).props("outline dense")

        async def do_add():
            v = (path_input.value or "").strip()
            if v:
                model_dialog.close()
                await add_model_paths([v])
                render_models()

        ui.button("Add", on_click=do_add).props("color=primary")

    settings_dialog = ui.dialog()
    with settings_dialog, ui.card().classes("w-[36rem]"):
        ui.label("Settings").classes("text-lg font-bold")
        theme_sel = ui.select(list(THEMES), value=CFG.get("theme", "dark"), label="Theme")
        accent_in = ui.input("Accent color (#rrggbb)", value=CFG.get("accent", ""))
        max_tok = ui.number("Max tokens", value=int(CFG["max_tokens"]), min=1, max=8192)
        steps = ui.number("Max agent steps", value=int(CFG.get("max_agent_steps", 12)), min=1, max=64)

        async def pick_bg():
            try:
                import webview
                paths = webview.windows[0].create_file_dialog(
                    webview.OPEN_DIALOG, file_types=("Images (*.png;*.jpg;*.jpeg;*.webp)",))
                if paths:
                    src = Path(paths[0] if isinstance(paths, (tuple, list)) else paths)
                    dst = BG_DIR / src.name
                    shutil.copy2(src, dst)
                    CFG["background"] = str(dst)
                    save_config(CFG)
                    apply_theme()
                    ui.notify(f"background: {src.name}")
            except Exception as e:
                ui.notify(f"bg picker unavailable: {e}", type="warning")

        ui.button("Choose background image…", on_click=pick_bg).props("outline dense")
        ui.button("Clear background", on_click=lambda: (
            CFG.update(background=""), save_config(CFG), apply_theme())).props("outline dense")

        def save_settings():
            CFG.update(theme=theme_sel.value, accent=accent_in.value or "",
                       max_tokens=int(max_tok.value),
                       max_agent_steps=int(steps.value))
            save_config(CFG)
            apply_theme()
            settings_dialog.close()
            ui.notify("saved", type="positive")

        ui.button("Save", on_click=save_settings).props("color=primary")

    # ---- approval dialog (agent strict mode) ----
    approve_dialog = ui.dialog()
    with approve_dialog, ui.card().classes("w-[36rem]"):
        ui.label("Agent wants to run:").classes("font-bold")
        approve_body = ui.label("").classes("font-mono text-xs whitespace-pre-wrap")
        with ui.row().classes("gap-2 justify-end"):
            async def approve_yes():
                approve_dialog.close()
                if STATE["pending_approvals"]:
                    _, fut = STATE["pending_approvals"].pop(0)
                    fut.set_result(True)
            async def approve_no():
                approve_dialog.close()
                if STATE["pending_approvals"]:
                    _, fut = STATE["pending_approvals"].pop(0)
                    fut.set_result(False)
            ui.button("Allow", on_click=approve_yes).props("color=positive")
            ui.button("Deny", on_click=approve_no).props("color=negative outline")

    # patch ask_approval to fill the body label
    _orig_ask = ask_approval
    def _ask(desc):
        approve_body.set_text(desc)
        return _orig_ask(desc)

    globals()["ask_approval"] = _ask
    refresh_model_select()


def main():
    if not KERN:
        print("WARN: kern-rust-cuda.exe not found — chat/agent won't generate")
    build_ui()
    ui.run(title="FireWeb Chat", dark=CFG.get("theme") == "dark",
           native=not bool(os.environ.get("FIREWEB_GUI_BROWSER")),
           window_size=(1280, 860), reload=False,
           port=int(os.environ.get("FIREWEB_GUI_PORT", "8090")))


if __name__ == "__main__":
    main()

