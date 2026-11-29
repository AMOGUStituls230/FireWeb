#!/usr/bin/env python3
"""Head-to-head decode benchmark: FireWeb Rust CUDA engine vs Ollama.

Same prompt, same greedy decoding, same token budget. Reports decode tok/s
(excluding weight load / prompt eval where possible).

Usage:
    python bench_compare.py                        # defaults: qwen3:4b vs Qwen3-4B compact, 256 tok, 2 runs
    python bench_compare.py --tokens 512 --runs 3
    python bench_compare.py --ollama-model qwen3:4b --prompt "..."
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "python"))

OLLAMA_URL = "http://localhost:11434"
DEFAULT_FW_MODEL = REPO / "models" / "Qwen3-4B-Q4_K_M.compact.fwb"
DEFAULT_PROMPT = (
    "Explain how a transformer neural network works, step by step, "
    "covering attention, feed-forward layers, and training."
)


def ollama_up() -> bool:
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2)
        return True
    except Exception:
        return False


def ensure_ollama() -> subprocess.Popen | None:
    if ollama_up():
        return None
    exe = subprocess.run(["where", "ollama"], capture_output=True, text=True)
    if exe.returncode != 0:
        print("ollama not found on PATH", file=sys.stderr)
        sys.exit(1)
    ollama = exe.stdout.strip().splitlines()[0]
    print("[setup] starting `ollama serve` ...")
    proc = subprocess.Popen([ollama, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if ollama_up():
            return proc
        time.sleep(1)
    print("ollama serve failed to start", file=sys.stderr)
    sys.exit(1)


def ollama_generate(model: str, prompt: str, num_predict: int, think: bool = False) -> dict:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": think,
        "options": {
            "num_predict": num_predict,
            "temperature": 0.0,
            "top_k": 1,
            "num_ctx": 4096,   # default 32k KV cache forces CPU offload on 8GB cards
        },
    }).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate", data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def ollama_tok_s(resp: dict) -> tuple[float, int, float]:
    eval_count = resp.get("eval_count", 0)
    eval_ns = resp.get("eval_duration", 0)
    prompt_ns = resp.get("prompt_eval_duration", 0)
    rate = eval_count / (eval_ns / 1e9) if eval_ns else 0.0
    prompt_rate = (
        resp.get("prompt_eval_count", 0) / (prompt_ns / 1e9) if prompt_ns else 0.0
    )
    return rate, eval_count, prompt_rate


def fireweb_ids_and_generate(model_path: Path, prompt: str, max_tokens: int):
    from fireweb.rust_backend import generate_rust
    from fireweb.tokenizer import FireWebTokenizer

    tokenizer = FireWebTokenizer.from_pretrained(model_path)
    try:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
    except Exception:
        ids = tokenizer.encode(prompt)

    gen_ids, raw = generate_rust(model_path, ids, max_tokens)
    m = re.search(r"Generated (\d+) tokens in [\d.]+s -> ([\d.]+) tok/s", raw)
    n_gen = int(m.group(1)) if m else len(gen_ids)
    rate = float(m.group(2)) if m else 0.0
    return n_gen, rate


def main() -> None:
    global OLLAMA_URL
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ollama-model", default="qwen3:4b")
    ap.add_argument("--fireweb-model", type=Path, default=DEFAULT_FW_MODEL)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--ollama-url", default=OLLAMA_URL)
    args = ap.parse_args()
    OLLAMA_URL = args.ollama_url

    server = ensure_ollama()
    try:
        # Warmup (loads weights into VRAM, JIT, caches)
        print(f"[warmup] ollama {args.ollama_model} ...")
        ollama_generate(args.ollama_model, args.prompt, 16)
        print(f"[warmup] fireweb {args.fireweb_model.name} ...")
        fireweb_ids_and_generate(args.fireweb_model, args.prompt, 8)

        rows = []
        for i in range(args.runs):
            t0 = time.perf_counter()
            o_resp = ollama_generate(args.ollama_model, args.prompt, args.tokens)
            o_wall = time.perf_counter() - t0
            o_rate, o_n, o_prompt_rate = ollama_tok_s(o_resp)
            rows.append(("ollama", o_rate, o_n, o_wall, o_prompt_rate))
            print(f"  run {i+1}: ollama {o_rate:.1f} tok/s ({o_n} tok, wall {o_wall:.1f}s, "
                  f"prompt {o_prompt_rate:.0f} tok/s)")

            t0 = time.perf_counter()
            f_n, f_rate = fireweb_ids_and_generate(args.fireweb_model, args.prompt, args.tokens)
            f_wall = time.perf_counter() - t0
            rows.append(("fireweb", f_rate, f_n, f_wall, 0.0))
            print(f"  run {i+1}: fireweb {f_rate:.1f} tok/s ({f_n} tok, wall {f_wall:.1f}s incl. load)")

        print("\n=== Summary (decode tok/s) ===")
        print(f"{'engine':<10} {'tok/s':>8} {'tokens':>8} {'wall s':>8}")
        for name, rate, n, wall, _ in rows:
            print(f"{name:<10} {rate:>8.1f} {n:>8} {wall:>8.1f}")

        o_rates = [r for n, r, *_ in rows if n == "ollama"]
        f_rates = [r for n, r, *_ in rows if n == "fireweb"]
        if o_rates and f_rates:
            om, fm = sum(o_rates) / len(o_rates), sum(f_rates) / len(f_rates)
            print(f"\nollama avg: {om:.1f} tok/s | fireweb avg: {fm:.1f} tok/s "
                  f"| ratio: {fm/om:.2f}x")
    finally:
        if server is not None:
            server.terminate()


if __name__ == "__main__":
    main()
