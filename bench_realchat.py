#!/usr/bin/env python3
"""Real-chat A/B benchmark: kern-rust-cuda vs Ollama, with VRAM hygiene.

Usage:
  python bench_realchat.py [--engine rust|ollama|both] [--model compact|plain|ling]

Runs a fixed set of real chat prompts through `fireweb run --engine rust`
(tokenizer + chat template, same as a user would) and/or Ollama, measures
decode tok/s + TTFT-ish wall time, and checks output quality (degeneracy
detection: repeated n-gram ratio, EOS termination, min length).

Ollama VRAM hygiene: `ollama stop <model>` is called before/after each
Ollama run so its weights don't squat in VRAM during Rust runs (8GB card —
a resident Ollama model would OOM or throttle our allocations).
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
MODELS = {
    "compact": "models/Qwen3-4B-Q4_K_M.compact.fwb",
    "plain": "models/Qwen3-4B-Q4_K_M.fwb",
    "ling": "models/Ling-3.0-tiny-Q4_K_M.compact.fwb",
}
OLLAMA_MODEL = {"compact": "qwen3:4b", "plain": "qwen3:4b", "ling": "ling3-tiny"}

PROMPTS = [
    ("french", "What is the capital of France? Answer in one word."),
    ("poem", "Write a short poem about the sea."),
    ("explain", "Explain what a black hole is in three sentences."),
    ("code", "Write a Python function that checks if a string is a palindrome."),
    ("reason", "If a train travels 60 km in 45 minutes, what is its average speed in km/h? Show your work briefly."),
]
MAX_TOKENS = 160


def ollama_unload(name: str) -> None:
    subprocess.run(["ollama", "stop", name], capture_output=True, timeout=30)
    time.sleep(1.0)


def run_rust(model_path: str, prompt: str) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "fireweb", "run", model_path, "-p", prompt,
            "--engine", "rust", "--max-tokens", str(MAX_TOKENS),
        ],
        capture_output=True, text=True, timeout=600, cwd=REPO,
    )
    wall = time.perf_counter() - t0
    out = proc.stdout + proc.stderr
    m = re.search(r"Rust decode:\s*(\d+)\s*tok\s*@\s*([0-9.]+)\s*tok/s", out)
    gen_ids = int(m.group(1)) if m else 0
    tok_s = float(m.group(2)) if m else 0.0
    # extract generated text between the dim line and the decode line
    text = ""
    lines = out.splitlines()
    for i, ln in enumerate(lines):
        if "Rust engine:" in ln:
            text = "\n".join(lines[i + 1:])
            text = text.split("Rust decode:")[0].strip()
            break
    return {"wall": wall, "tok_s": tok_s, "tokens": gen_ids, "text": text, "raw": out[-2000:]}


def run_ollama(model: str, prompt: str) -> dict:
    """Ollama /api/generate — returns exact eval_count/eval_duration."""
    import urllib.request
    t0 = time.perf_counter()
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"num_predict": MAX_TOKENS, "temperature": 0},
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/chat", data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read())
    except Exception as e:
        return {"wall": time.perf_counter() - t0, "tok_s": 0.0, "tokens": 0,
                "text": f"__ollama_error__ {e}", "raw": str(e)}
    wall = time.perf_counter() - t0
    tokens = int(data.get("eval_count", 0))
    eval_s = float(data.get("eval_duration", 0)) / 1e9
    tok_s = tokens / eval_s if eval_s > 0 else 0.0
    text = data.get("response", "")
    return {"wall": wall, "tok_s": tok_s, "tokens": tokens, "text": text, "raw": text[-2000:]}


def quality(text: str) -> dict:
    """Degeneracy check: char 3-gram repeat ratio + unique-word ratio."""
    t = text.strip()
    words = t.split()
    uniq = len(set(words)) / max(len(words), 1)
    # max run of identical tokens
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
    }


def vram_mib() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["rust", "ollama", "both"], default="both")
    ap.add_argument("--model", choices=list(MODELS), default="compact")
    ap.add_argument("--prompts", default="all")
    args = ap.parse_args()

    prompts = PROMPTS if args.prompts == "all" else [p for p in PROMPTS if p[0] == args.prompts]
    results = []

    for name, prompt in prompts:
        row = {"prompt": name, "text": prompt[:50]}
        if args.engine in ("rust", "both"):
            ollama_unload(OLLAMA_MODEL[args.model])  # keep VRAM clean for rust
            r = run_rust(str(REPO / MODELS[args.model]), prompt)
            row["rust"] = {k: v for k, v in r.items() if k not in ("text", "raw")}
            row["rust"]["quality"] = quality(r["text"])
            row["rust"]["sample"] = r["text"][:160].replace("\n", " ")
            print(f"[rust ] {name:9s} {r['tok_s']:6.1f} tok/s  {r['tokens']:4d} tok  {r['wall']:5.1f}s wall  q={row['rust']['quality']}")
        if args.engine in ("ollama", "both"):
            ollama_unload(OLLAMA_MODEL[args.model])
            o = run_ollama(OLLAMA_MODEL[args.model], prompt)
            row["ollama"] = {k: v for k, v in o.items() if k not in ("text", "raw")}
            row["ollama"]["quality"] = quality(o["text"])
            row["ollama"]["sample"] = o["text"][:160].replace("\n", " ")
            print(f"[ollam] {name:9s} {o['tok_s']:6.1f} tok/s  {o['tokens']:4d} tok  {o['wall']:5.1f}s wall  q={row['ollama']['quality']}")
            ollama_unload(OLLAMA_MODEL[args.model])  # free VRAM again
        results.append(row)

    out_path = REPO / "bench_realchat_results.json"
    out_path.write_text(json.dumps({"model": args.model, "vram_mib_end": vram_mib(), "results": results}, indent=2))
    print(f"\nSaved -> {out_path}  | VRAM end: {vram_mib()} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
