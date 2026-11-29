#!/usr/bin/env python3
"""Quality/regression baseline runner for the FireWeb CUDA LLM engine.

Runs a fixed prompt set through `fireweb run <model> -p <q> --engine rust`
(greedy decode, native kern-rust-cuda) and/or Ollama references, then saves
raw outputs + tok/s to timestamped JSON and Markdown under
`bench/quality_baseline/results/`.

Purpose: capture a coherence/token-identity baseline BEFORE kernel
optimizations land. After a change, re-run with a new --tag and diff the
outputs (see README.md for the diff recipe).

Usage (from repo root):
  python bench/quality_baseline/run_baseline.py                      # both engines, both models, all prompts
  python bench/quality_baseline/run_baseline.py --engine rust        # rust engine only
  python bench/quality_baseline/run_baseline.py --model qwen         # one model only
  python bench/quality_baseline/run_baseline.py --prompts 0-4        # subset (0-based indices)
  python bench/quality_baseline/run_baseline.py --tag after-opt      # custom output tag

Notes:
- `fireweb run --engine rust` reloads weights per invocation; Ling-3.0-tiny
  is slow (~0.6 tok/s decode on this box) so a full Ling pass takes a while.
- Ollama VRAM hygiene: `ollama stop <model>` before/after each Ollama call so
  resident weights don't OOM the 8 GiB card during rust runs (mirrors
  bench_realchat.py).
- Missing Ollama models are skipped (never pulled).
"""
import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPO = BASE_DIR.parent.parent  # bench/quality_baseline -> repo root
QUESTIONS_FILE = BASE_DIR / "questions.txt"
RESULTS_DIR = BASE_DIR / "results"

# Rust-engine models under test (compact .fwb variants, greedy).
MODELS = {
    "qwen": "models/Qwen3-4B-Q4_K_M.compact.fwb",
    "ling": "models/Ling-3.0-tiny-Q4_K_M.compact.fwb",
}
# Reference models in Ollama (verified installed via `ollama list`).
OLLAMA_MODEL = {"qwen": "qwen3:4b", "ling": "ling3-tiny"}

MAX_TOKENS_DEFAULT = 150
FIREWEB_TIMEOUT_S = 900
OLLAMA_TIMEOUT_S = 600


def load_questions() -> list[str]:
    """Non-empty, non-comment lines from questions.txt, in order."""
    out = []
    for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def ollama_unload(name: str) -> None:
    subprocess.run(["ollama", "stop", name], capture_output=True, timeout=30)
    time.sleep(1.0)


def ollama_available(name: str) -> bool:
    try:
        out = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=30
        ).stdout
        # `ollama list` rows: "<name>:<tag>   <id>   <size>   <modified>"
        # Accept bare "name" as matching "name:latest" too.
        want = {name, name + ":latest"}
        return any(
            line.split() and line.split()[0] in want
            for line in out.splitlines() if line.strip()
        )
    except Exception:
        return False


def run_rust(model_path: str, prompt: str, max_tokens: int) -> dict:
    """`fireweb run <model> -p <prompt> --engine rust --max-tokens N`."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "fireweb", "run", model_path, "-p", prompt,
            "--engine", "rust", "--max-tokens", str(max_tokens),
        ],
        capture_output=True, text=True, timeout=FIREWEB_TIMEOUT_S, cwd=REPO,
    )
    wall = time.perf_counter() - t0
    out = proc.stdout + proc.stderr
    m = re.search(r"Rust decode:\s*(\d+)\s*tok\s*@\s*([0-9.]+)\s*tok/s", out)
    gen_ids = int(m.group(1)) if m else 0
    tok_s = float(m.group(2)) if m else 0.0
    # Generated text sits between the "Rust engine:" dim line and the
    # "Rust decode:" summary line. Strip ANSI just in case.
    text = ""
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in out.splitlines()]
    for i, ln in enumerate(lines):
        if "Rust engine:" in ln:
            text = "\n".join(lines[i + 1:])
            text = text.split("Rust decode:")[0].strip()
            break
    return {
        "wall_s": round(wall, 3),
        "tok_s": tok_s,
        "gen_tokens": gen_ids,
        "max_tokens": max_tokens,
        "text": text,
        "returncode": proc.returncode,
        "raw_tail": out[-1500:],
    }


def run_ollama(model: str, prompt: str, max_tokens: int) -> dict:
    """Ollama /api/chat (greedy: temperature=0) — exact eval_count/duration."""
    t0 = time.perf_counter()
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0},
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/chat", data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT_S) as resp:
            data = json.loads(resp.read())
    except Exception as e:
        return {"wall_s": round(time.perf_counter() - t0, 3), "tok_s": 0.0,
                "gen_tokens": 0, "text": f"__ollama_error__ {e}", "error": str(e)}
    wall = time.perf_counter() - t0
    tokens = int(data.get("eval_count", 0))
    eval_s = float(data.get("eval_duration", 0)) / 1e9
    tok_s = tokens / eval_s if eval_s > 0 else 0.0
    return {
        "wall_s": round(wall, 3),
        "tok_s": round(tok_s, 2),
        "gen_tokens": tokens,
        "max_tokens": max_tokens,
        "text": data.get("message", {}).get("content", "") or data.get("response", ""),
    }


def quality(text: str) -> dict:
    """Degeneracy check (same heuristic as bench_realchat.py)."""
    t = (text or "").strip()
    words = t.split()
    uniq = len(set(words)) / max(len(words), 1)
    maxrun, cur, prev = 1, 1, None
    for w in words:
        if w == prev:
            cur += 1
            maxrun = max(maxrun, cur)
        else:
            cur, prev = 1, w
    return {
        "chars": len(t),
        "words": len(words),
        "uniq_ratio": round(uniq, 3),
        "max_repeat_run": maxrun,
        "degenerate": bool(words and (uniq < 0.15 or maxrun > 12)),
        "empty": not words,
    }


def select_prompts(all_prompts: list[str], spec: str) -> list[tuple[int, str]]:
    """'all' or 'a-b' / 'a,b,c' index specs -> [(idx, prompt)]."""
    if spec == "all":
        return list(enumerate(all_prompts))
    idxs = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            idxs.update(range(int(a), int(b) + 1))
        elif part:
            idxs.add(int(part))
    return [(i, all_prompts[i]) for i in sorted(idxs) if 0 <= i < len(all_prompts)]


def to_markdown(payload: dict) -> str:
    lines = [
        f"# Quality baseline — {payload['tag']}",
        "",
        f"- Date (UTC): {payload['timestamp_utc']}",
        f"- Engine(s): {', '.join(payload['engines'])}  | Models: {', '.join(payload['models'])}",
        f"- Max tokens: {payload['max_tokens']} | Prompts: {len(payload['prompts'])}",
        f"- Command: `{payload['command']}`",
        "",
        "| # | Prompt | Model | Engine | tok/s | tok | wall_s | degenerate | Output (first 200 chars) |",
        "|---|--------|-------|--------|-------|-----|--------|------------|--------------------------|",
    ]
    for p in payload["prompts"]:
        for model, engines in p["results"].items():
            for eng, r in engines.items():
                q = r.get("quality", {})
                sample = (r.get("text") or "").replace("\n", " ")[:200]
                sample = sample.replace("|", "\\|")
                lines.append(
                    f"| {p['index']} | {p['prompt'][:60]} | {model} | {eng} | "
                    f"{r.get('tok_s', 0):.2f} | {r.get('gen_tokens', 0)} | "
                    f"{r.get('wall_s', 0):.1f} | {q.get('degenerate', '?')} | {sample} |"
                )
    lines.append("")
    lines.append("Full raw outputs are in the companion `.json` file.")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["rust", "ollama", "both"], default="both")
    ap.add_argument("--model", choices=["qwen", "ling", "both"], default="both")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS_DEFAULT)
    ap.add_argument("--prompts", default="all", help="'all' or index spec like '0-4' or '0,3,7'")
    ap.add_argument("--tag", default=None, help="Output tag (default: UTC timestamp)")
    args = ap.parse_args()

    models = ["qwen", "ling"] if args.model == "both" else [args.model]
    engines = ["rust", "ollama"] if args.engine == "both" else [args.engine]
    all_prompts = load_questions()
    selected = select_prompts(all_prompts, args.prompts)
    if not selected:
        print("No prompts selected.", file=sys.stderr)
        return 1

    tag = args.tag or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-flight: which Ollama refs actually exist (never pull).
    ollama_ok = {}
    if "ollama" in engines:
        for m in models:
            name = OLLAMA_MODEL[m]
            ok = ollama_available(name)
            ollama_ok[m] = ok
            print(f"[setup] ollama ref for {m}: {name} -> {'OK' if ok else 'MISSING (skipped)'}")

    payload = {
        "tag": tag,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "engines": engines,
        "models": models,
        "max_tokens": args.max_tokens,
        "model_paths": {m: MODELS[m] for m in models},
        "ollama_models": {m: OLLAMA_MODEL[m] for m in models},
        "prompts": [],
    }

    t_start = time.perf_counter()
    for idx, prompt in selected:
        entry = {"index": idx, "prompt": prompt, "results": {}}
        print(f"\n=== [{idx}] {prompt[:70]}")
        for model in models:
            model_res = {}
            if "rust" in engines:
                path = str(REPO / MODELS[model])
                try:
                    r = run_rust(path, prompt, args.max_tokens)
                    r["quality"] = quality(r["text"])
                    model_res["rust"] = r
                    print(f"  [rust/{model}] {r['tok_s']:.2f} tok/s, {r['gen_tokens']} tok, {r['wall_s']:.1f}s wall")
                except Exception as e:
                    model_res["rust"] = {"error": str(e)}
                    print(f"  [rust/{model}] ERROR: {e}")
            if "ollama" in engines and ollama_ok.get(model):
                ollama_unload(OLLAMA_MODEL[model])
                try:
                    o = run_ollama(OLLAMA_MODEL[model], prompt, args.max_tokens)
                    o["quality"] = quality(o.get("text", ""))
                    model_res["ollama"] = o
                    print(f"  [ollama/{model}] {o['tok_s']:.2f} tok/s, {o['gen_tokens']} tok, {o['wall_s']:.1f}s wall")
                except Exception as e:
                    model_res["ollama"] = {"error": str(e)}
                    print(f"  [ollama/{model}] ERROR: {e}")
                ollama_unload(OLLAMA_MODEL[model])
            elif "ollama" in engines:
                model_res["ollama"] = {"skipped": "ollama model not installed"}
            entry["results"][model] = model_res
        payload["prompts"].append(entry)

    payload["elapsed_s"] = round(time.perf_counter() - t_start, 1)

    json_path = RESULTS_DIR / f"baseline_{tag}.json"
    md_path = RESULTS_DIR / f"baseline_{tag}.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(to_markdown(payload), encoding="utf-8")

    print(f"\nSaved -> {json_path}")
    print(f"Saved -> {md_path}")
    print(f"Total elapsed: {payload['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
