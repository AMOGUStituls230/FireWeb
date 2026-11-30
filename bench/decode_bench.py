#!/usr/bin/env python3
"""Honest decode benchmark + quality harness for the FireWeb CUDA engine.

Drives `target/release/kern-rust-cuda.exe run <model> --ids <csv> --tokens N
--seq S` directly (no `fireweb` wrapper), samples VRAM via nvidia-smi during
each run, repeats every config N times and keeps the BEST tok/s (least-noise
metric for optimization A/B work), decodes outputs with the model's own
FireWebTokenizer, and flags degeneration.

Modes:
  bench    (default) run preset prompt-id sets x models, reps x, report best tok/s
  quality  decode-check outputs (repeated n-gram, single-token loop, empty)
           and verify token-id identity across reps
  compare  same prompt through kern-rust-cuda AND `ollama run` (skipped if
           ollama/model unavailable); prints a side-by-side table
  sweep    grid search over FIREWEB_* env-var overrides (decode flags)

Usage (from repo root or anywhere — paths are resolved from this file):
  python bench/decode_bench.py bench --model qwen --preset short --reps 3
  python bench/decode_bench.py bench --model both --preset all --tokens 256
  python bench/decode_bench.py quality --model qwen --preset short --reps 2
  python bench/decode_bench.py compare --model qwen --prompt "What is 2+2?"
  python bench/decode_bench.py sweep --model qwen --grid graphs --reps 1
  python bench/decode_bench.py sweep --model qwen --env FIREWEB_NO_GRAPH=1 --env FIREWEB_GRAPH_BATCH=8

Requires: PYTHONPATH not needed — this script prepends <repo>/python itself.
GPU busy is fine: numbers just get noisier; reps+best-of mitigates.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPO = BASE_DIR.parent
KERN = REPO / "target" / "release" / "kern-rust-cuda.exe"
PY_DIR = REPO / "python"
PROMPTS_JSON = BASE_DIR / "quality_prompts.json"
RESULTS_DIR = BASE_DIR / "results"

# Make `import fireweb.tokenizer` work regardless of caller's PYTHONPATH.
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

MODELS = {
    "qwen": "models/Qwen3-4B-Q4_K_M.compact.fwb",
    "ling": "models/Ling-3.0-tiny-Q4_K_M.compact.fwb",
}
# Ollama reference tags (verified via `ollama list`; skipped when absent).
OLLAMA_MODEL = {"qwen": "qwen3:4b", "ling": "ling3-tiny"}

DEFAULT_TOKENS = 128
DEFAULT_SEQ = 4096
LONG_SEQ = 4096          # long-ctx preset fills up to this
LONG_FILL_TARGET = 3900  # prompt ids target so prompt+tokens fits in seq
RUN_TIMEOUT_S = 1800

# Every FIREWEB_* var the engine reads (crates/fireweb-cuda). Presence = ON for
# boolean flags, so sweep must explicitly REMOVE vars it doesn't want set.
FIREWEB_VARS = [
    "FIREWEB_ATTN_SPLITS", "FIREWEB_DP4A", "FIREWEB_GRAPH_BATCH",
    "FIREWEB_KV_Q8", "FIREWEB_MLA_NOSPLIT", "FIREWEB_MLA_SPLITS",
    "FIREWEB_MLA_WARP", "FIREWEB_MOE_FUSED", "FIREWEB_MOE_SPLIT",
    "FIREWEB_NO_CACHE", "FIREWEB_NO_GROUP_ATTN", "FIREWEB_NO_GRAPH",
    "FIREWEB_NO_PREFILL_GRAPH", "FIREWEB_PREFILL_GRAPH_BATCH",
    "FIREWEB_PROFILE", "FIREWEB_SPLITK", "FIREWEB_DEBUG_ARGMAX",
]

# Sweep grids: name -> list of env-delta dicts. A value of None means "ensure
# unset"; a string means "set to this". Base env is always sanitized of all
# FIREWEB_* vars first so cells are independent.
SWEEP_GRIDS = {
    "graphs": [
        {},
        {"FIREWEB_NO_GRAPH": "1"},
        {"FIREWEB_GRAPH_BATCH": "4"},
        {"FIREWEB_GRAPH_BATCH": "8"},
        {"FIREWEB_NO_PREFILL_GRAPH": "1"},
        {"FIREWEB_PREFILL_GRAPH_BATCH": "8"},
        {"FIREWEB_PREFILL_GRAPH_BATCH": "32"},
    ],
    "kv_dp4a": [
        {},
        {"FIREWEB_KV_Q8": "1"},
        {"FIREWEB_DP4A": "1"},
        {"FIREWEB_SPLITK": "1"},
        {"FIREWEB_ATTN_SPLITS": "4"},
        {"FIREWEB_MLA_SPLITS": "4"},
        {"FIREWEB_NO_GROUP_ATTN": "1"},
        {"FIREWEB_MLA_NOSPLIT": "1"},
        {"FIREWEB_MLA_WARP": "0"},
    ],
    "moe": [
        {},
        {"FIREWEB_MOE_FUSED": "1"},
        {"FIREWEB_MOE_SPLIT": "1"},
        {"FIREWEB_MOE_FUSED": "1", "FIREWEB_MOE_SPLIT": "1"},
    ],
    "all": "__COMBINED__",  # expanded in build_sweep_cells
}

# Short ChatML prompts — each encodes to roughly 25-60 prompt ids.
SHORT_PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "Write a Python function that checks if a string is a palindrome.",
    "Explain what a black hole is in three sentences.",
    "If a train travels 60 km in 45 minutes, what is its average speed in km/h?",
    "Write a short poem about the sea.",
    "What is 17 * 23? Just the number.",
    "Translate to Russian: 'The weather is nice today.'",
    "Name three primary colors.",
]

LONG_FILLER = (
    "The history of computing stretches from ancient mechanical calculators "
    "through vacuum tubes and transistors to modern GPUs. Each era brought "
    "new abstractions: instruction sets, compilers, operating systems, and "
    "eventually large-scale parallel accelerators. Understanding this arc "
    "helps explain why today's inference engines are shaped the way they are, "
    "from memory bandwidth walls to quantization trade-offs. "
)


# --------------------------------------------------------------------------
# Tokenizer (lazy, cached per model)
# --------------------------------------------------------------------------

_tok_cache: dict[str, object] = {}


def get_tokenizer(model_key: str):
    if model_key in _tok_cache:
        return _tok_cache[model_key]
    from fireweb.tokenizer import FireWebTokenizer  # noqa: E402  (PY_DIR on sys.path)

    path = str(REPO / MODELS[model_key])
    tok = FireWebTokenizer.from_pretrained(path)
    _tok_cache[model_key] = tok
    return tok


def chat_ids(model_key: str, text: str, system: str | None = None) -> list[int]:
    """ChatML-wrap `text` via the model's own FireWebTokenizer."""
    tok = get_tokenizer(model_key)
    conv = []
    if system:
        conv.append({"role": "system", "content": system})
    conv.append({"role": "user", "content": text})
    ids = tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True)
    return [int(i) for i in ids]


def decode_ids(model_key: str, ids: list[int]) -> str:
    return get_tokenizer(model_key).decode(ids, skip_special_tokens=True)


# --------------------------------------------------------------------------
# Preset prompt-id sets
# --------------------------------------------------------------------------

def preset_ids(model_key: str, preset: str, seq: int) -> list[tuple[str, list[int]]]:
    """Return [(label, prompt_ids)] for a preset."""
    if preset == "short":
        return [(f"short[{i}]", chat_ids(model_key, p)) for i, p in enumerate(SHORT_PROMPTS)]
    if preset == "long":
        # Long-context: filler text as the user message, truncated (by chars,
        # verified by encoded length) so prompt+tokens fits inside --seq.
        filler = LONG_FILLER * 400
        tail = "\n\nQuestion: what is the main topic of the text above? One sentence."
        budget = max(64, min(LONG_FILL_TARGET, seq - DEFAULT_TOKENS - 64))
        target_ids = int(budget * 0.9)
        # This BPE runs ~4-5 chars/token on English filler; start high and
        # adjust up/down until encoded length lands near `budget`.
        chars = int(budget * 4.5)
        ids: list[int] = []
        for _ in range(8):
            ids = chat_ids(model_key, filler[:chars] + tail)
            if len(ids) > seq - DEFAULT_TOKENS - 32:
                chars = int(chars * 0.8)          # too big: shrink
            elif len(ids) < target_ids and chars < len(filler):
                chars = int(chars * 1.25)         # too small: grow
            else:
                break
        return [("long-ctx", ids)]
    if preset == "ids":
        return [("raw-ids", [])]  # filled by caller via --raw-ids
    if preset == "quality":
        prompts = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
        return [(f"q[{p['id']}]", chat_ids(model_key, p["prompt"])) for p in prompts]
    raise ValueError(f"unknown preset {preset!r} (short|long|quality|ids)")


# --------------------------------------------------------------------------
# Subprocess + VRAM sampling
# --------------------------------------------------------------------------

def _vram_mib() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        return int(out[0]) if out else -1
    except Exception:
        return -1


class VramSampler(threading.Thread):
    """Poll nvidia-smi while a subprocess runs; records peak MiB."""

    def __init__(self, interval: float = 0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = -1
        self.samples: list[int] = []
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            v = _vram_mib()
            if v >= 0:
                self.samples.append(v)
                self.peak = max(self.peak, v)
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


def parse_kern_output(stdout: str) -> dict:
    text = stdout
    m = re.search(r"Generated\s+(\d+)\s+tokens\s+in\s+([0-9.]+)s\s+->\s+([0-9.]+)\s*tok/s", text)
    gen_ids: list[int] = []
    # `ids: [...]` is printed once at the end; take the LAST match.
    for m2 in re.finditer(r"^\s*ids:\s*\[([^\]]*)\]", text, re.M):
        body = m2.group(1).strip()
        if body:
            gen_ids = [int(x) for x in body.split(",")]
    return {
        "gen_tokens": int(m.group(1)) if m else (len(gen_ids) or 0),
        "wall_s": float(m.group(2)) if m else 0.0,
        "tok_s": float(m.group(3)) if m else 0.0,
        "ids": gen_ids,
    }


def run_kern(model_path: str, ids: list[int], tokens: int, seq: int,
             env_extra: dict[str, str | None] | None = None,
             extra_args: list[str] | None = None,
             timeout: int = RUN_TIMEOUT_S) -> dict:
    """One `kern-rust-cuda run` invocation. Returns metrics + generated ids."""
    if not KERN.exists():
        raise FileNotFoundError(f"kern binary missing: {KERN} (build first: cargo build --release -p fireweb-cuda)")
    cmd = [str(KERN), "run", model_path,
           "--ids", ",".join(str(i) for i in ids),
           "--tokens", str(tokens), "--seq", str(seq)]
    if extra_args:
        cmd += extra_args

    env = dict(os.environ)
    # Sanitize all known FIREWEB_* so cells/parents don't leak.
    for v in FIREWEB_VARS:
        env.pop(v, None)
    for v in list(env):
        if v.startswith("FIREWEB_"):
            env.pop(v, None)
    if env_extra:
        for k, val in env_extra.items():
            if val is None:
                env.pop(k, None)
            else:
                env[k] = str(val)

    sampler = VramSampler()
    t0 = time.perf_counter()
    sampler.start()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=env, cwd=str(REPO))
        out = proc.stdout + proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        sampler.stop()
        return {"error": f"timeout after {timeout}s", "tok_s": 0.0, "ids": []}
    finally:
        sampler.stop()
        sampler.join(timeout=2)
    wall = time.perf_counter() - t0

    res = parse_kern_output(out)
    res.update({
        "wall_s": round(wall, 3),
        "returncode": rc,
        "prompt_ids": len(ids),
        "vram_peak_mib": sampler.peak,
        "vram_baseline_mib": sampler.samples[0] if sampler.samples else -1,
        "raw_tail": out[-800:],
    })
    if rc != 0 and not res["tok_s"]:
        res["error"] = f"exit {rc}: {out[-300:]}"
    return res


def bench_config(model_key: str, label: str, ids: list[int], tokens: int,
                 seq: int, reps: int, env_extra=None, extra_args=None,
                 quiet: bool = False) -> dict:
    """Run one config `reps` times; keep BEST tok/s run (and all runs)."""
    path = str(REPO / MODELS[model_key])
    runs = []
    for r in range(reps):
        res = run_kern(path, ids, tokens, seq, env_extra=env_extra, extra_args=extra_args)
        runs.append(res)
        if not quiet:
            tag = f"{res.get('tok_s', 0):7.2f} tok/s" if res.get("tok_s") else f"ERR {res.get('error','?')[:60]}"
            print(f"    rep{r+1}/{reps} {label:34s} {tag}  vram_peak={res.get('vram_peak_mib')}MiB  wall={res.get('wall_s',0):.1f}s")
        if res.get("error") and not res.get("tok_s"):
            break  # don't burn reps on a hard failure
    good = [r for r in runs if r.get("tok_s")]
    best = max(good, key=lambda r: r["tok_s"]) if good else (runs[-1] if runs else {})
    # Identity check: did greedy decode produce identical ids across reps?
    id_lists = [tuple(r.get("ids", [])) for r in good]
    identical = len(set(id_lists)) <= 1 if id_lists else None
    return {
        "model": model_key, "label": label, "prompt_ids": len(ids),
        "tokens": tokens, "seq": seq, "reps": len(runs),
        "best": {k: best.get(k) for k in ("tok_s", "gen_tokens", "wall_s", "vram_peak_mib", "vram_baseline_mib")},
        "all_tok_s": [r.get("tok_s") for r in runs],
        "ids_identical_across_reps": identical,
        "best_ids": best.get("ids", []),
        "runs": [{k: r.get(k) for k in ("tok_s", "gen_tokens", "wall_s", "vram_peak_mib", "error")} for r in runs],
    }


# --------------------------------------------------------------------------
# Quality / degeneration checks
# --------------------------------------------------------------------------

def analyze_output(model_key: str, gen_ids: list[int]) -> dict:
    """Decode ids and flag degeneration."""
    text = decode_ids(model_key, gen_ids) if gen_ids else ""
    n = len(gen_ids)
    flags: list[str] = []

    # 1. empty
    if not text.strip():
        flags.append("empty_output")

    if n >= 8:
        # 2. single-token loop: one id dominates or a long identical run exists
        counts: dict[int, int] = {}
        for i in gen_ids:
            counts[i] = counts.get(i, 0) + 1
        top_id, top_n = max(counts.items(), key=lambda kv: kv[1])
        top_frac = top_n / n
        # longest consecutive run of the same id
        max_run, cur, prev = 1, 1, gen_ids[0]
        for i in gen_ids[1:]:
            if i == prev:
                cur += 1
                max_run = max(max_run, cur)
            else:
                cur, prev = 1, i
        if top_frac > 0.6 or max_run >= max(8, n // 4):
            flags.append(f"single_token_loop(top_id={top_id} frac={top_frac:.2f} run={max_run})")

        # 3. repeated n-gram covering >40% of output windows
        for ngram in (2, 3, 4):
            if n < ngram + 1:
                continue
            grams = [tuple(gen_ids[i:i + ngram]) for i in range(n - ngram + 1)]
            total = len(grams)
            gc: dict[tuple, int] = {}
            for g in grams:
                gc[g] = gc.get(g, 0) + 1
            top_g, top_c = max(gc.items(), key=lambda kv: kv[1])
            # coverage estimate: windows overlapping the dominant gram's positions
            if top_c / total > 0.4:
                flags.append(f"repeated_{ngram}gram(frac={top_c/total:.2f} gram={list(top_g)})")
                break

        # 4. low diversity on words (text-level sanity)
        words = text.split()
        if len(words) > 10:
            uniq = len(set(words)) / len(words)
            if uniq < 0.10:
                flags.append(f"low_word_diversity({uniq:.2f})")

    return {
        "chars": len(text),
        "gen_tokens": n,
        "flags": flags,
        "ok": not flags,
        "sample": text[:200].replace("\n", " "),
    }


# --------------------------------------------------------------------------
# Ollama (optional reference)
# --------------------------------------------------------------------------

def ollama_available(model: str) -> bool:
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=30).stdout
        want = {model, model + ":latest"}
        return any(ln.split() and ln.split()[0] in want for ln in out.splitlines() if ln.strip())
    except Exception:
        return False


def ollama_stop(model: str) -> None:
    subprocess.run(["ollama", "stop", model], capture_output=True, timeout=30)
    time.sleep(0.5)


def run_ollama_cli(model: str, prompt: str, timeout: int = 600) -> dict:
    """`ollama run <model> "<prompt>"` — non-interactive one-shot."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(["ollama", "run", model, prompt],
                              capture_output=True, text=True, timeout=timeout)
        wall = time.perf_counter() - t0
        text = (proc.stdout or "").strip()
        return {"wall_s": round(wall, 2), "text": text, "returncode": proc.returncode,
                "tok_s": None, "error": None if proc.returncode == 0 else proc.stderr[-300:]}
    except subprocess.TimeoutExpired:
        return {"wall_s": round(time.perf_counter() - t0, 2), "text": "", "tok_s": None,
                "error": f"timeout {timeout}s"}
    except FileNotFoundError:
        return {"wall_s": 0, "text": "", "tok_s": None, "error": "ollama CLI not found"}


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------

def cmd_bench(args) -> int:
    models = list(MODELS) if args.model == "both" else [args.model]
    presets = ["short", "long"] if args.preset == "all" else [args.preset]
    results = []
    print(f"[bench] kern={KERN}")
    print(f"[bench] models={models} presets={presets} reps={args.reps} tokens={args.tokens} seq={args.seq}")
    for mk in models:
        for ps in presets:
            seq = LONG_SEQ if ps == "long" else args.seq
            toks = args.tokens if ps != "long" else min(args.tokens, 256)
            items = preset_ids(mk, ps, seq)
            if ps == "ids":
                items = [("raw", [int(x) for x in args.raw_ids.split(",")])]
            for label, ids in items:
                if not ids:
                    print(f"  [skip] {mk}/{label}: empty ids")
                    continue
                print(f"\n=== {mk} / {label}  prompt_ids={len(ids)} tokens={toks} seq={seq}")
                res = bench_config(mk, f"{ps}:{label}", ids, toks, seq,
                                   reps=args.reps, quiet=False)
                results.append(res)
    # Summary table (best-of-N tok/s)
    print("\n================ SUMMARY (best of N) ================")
    print(f"{'model':6s} {'preset':16s} {'ids':>5s} {'tok/s':>8s} {'gen':>5s} {'wall':>7s} {'vramPk':>8s} {'ident':>6s}")
    for r in results:
        b = r["best"]
        ident = "yes" if r["ids_identical_across_reps"] else ("?" if r["ids_identical_across_reps"] is None else "NO")
        print(f"{r['model']:6s} {r['label'][:16]:16s} {r['prompt_ids']:5d} "
              f"{b.get('tok_s', 0):8.2f} {b.get('gen_tokens', 0):5d} "
              f"{b.get('wall_s', 0):7.1f} {b.get('vram_peak_mib', -1):8d} {ident:>6s}")
    out = RESULTS_DIR / f"bench_{time.strftime('%Y%m%dT%H%M%S')}.json"
    RESULTS_DIR.mkdir(exist_ok=True)
    arg_dump = {k: v for k, v in vars(args).items() if k != "fn"}
    out.write_text(json.dumps({"args": arg_dump, "results": results}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nSaved -> {out}")
    return 0


def cmd_quality(args) -> int:
    models = list(MODELS) if args.model == "both" else [args.model]
    presets = ["short", "long"] if args.preset == "all" else [args.preset]
    rows = []
    for mk in models:
        for ps in presets:
            seq = LONG_SEQ if ps == "long" else args.seq
            items = preset_ids(mk, ps, seq)
            if ps == "ids":
                items = [("raw", [int(x) for x in args.raw_ids.split(",")])]
            for label, ids in items:
                if not ids:
                    continue
                toks = min(args.tokens, seq - len(ids) - 8)
                if toks < 8:
                    print(f"[skip] {mk}/{label}: prompt {len(ids)} leaves no room in seq {seq}")
                    continue
                print(f"\n=== quality {mk}/{label} ids={len(ids)} gen={toks}")
                res = bench_config(mk, f"{ps}:{label}", ids, toks, seq,
                                   reps=args.reps, quiet=True)
                q = analyze_output(mk, res["best_ids"])
                row = {"model": mk, "preset": ps, "label": label,
                       "prompt_ids": len(ids), "tok_s": res["best"].get("tok_s"),
                       "ids_identical": res["ids_identical_across_reps"], "quality": q}
                rows.append(row)
                status = "OK " if q["ok"] else "BAD"
                print(f"  [{status}] tok/s={row['tok_s']:.2f} gen={q['gen_tokens']} "
                      f"flags={q['flags']} identical={res['ids_identical_across_reps']}")
                print(f"        sample: {q['sample'][:140]}")
    n_bad = sum(1 for r in rows if not r["quality"]["ok"])
    n_diff = sum(1 for r in rows if r["ids_identical"] is False)
    print(f"\nQuality: {len(rows)-n_bad}/{len(rows)} clean, {n_bad} flagged, "
          f"{n_diff} configs with non-identical decode across reps")
    out = RESULTS_DIR / f"quality_{time.strftime('%Y%m%dT%H%M%S')}.json"
    RESULTS_DIR.mkdir(exist_ok=True)
    out.write_text(json.dumps({"args": {k: v for k, v in vars(args).items() if k != "fn"},
                               "rows": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"Saved -> {out}")
    return 1 if n_bad else 0


def cmd_compare(args) -> int:
    mk = args.model if args.model != "both" else "qwen"
    prompt = args.prompt or "What is the capital of France? Answer in one word."
    ids = chat_ids(mk, prompt)
    print(f"[compare] model={mk} prompt_ids={len(ids)} prompt={prompt[:80]!r}")

    # --- kern ---
    kern_res = bench_config(mk, "kern", ids, args.tokens, args.seq, reps=args.reps, quiet=False)
    kq = analyze_output(mk, kern_res["best_ids"])

    # --- ollama ---
    ollama_res = {"skipped": True}
    om = OLLAMA_MODEL.get(mk)
    if om and ollama_available(om):
        print(f"[compare] ollama ref: {om}")
        ollama_stop(om)  # free VRAM before/after
        ollama_res = run_ollama_cli(om, prompt, timeout=args.timeout)
        ollama_res["quality"] = analyze_output(mk, [])  # placeholder; text analyzed below
        oq = {"chars": len(ollama_res["text"]), "flags": [], "ok": bool(ollama_res["text"].strip()),
              "sample": ollama_res["text"][:200].replace("\n", " ")}
        ollama_res["quality"] = oq
        ollama_stop(om)
    else:
        print(f"[compare] ollama ref {om}: unavailable -> skipped")

    # --- table ---
    print("\n================ COMPARE ================")
    print(f"{'engine':8s} {'tok/s':>8s} {'wall_s':>8s} {'chars':>6s} {'ok':>4s}  sample")
    b = kern_res["best"]
    print(f"{'kern':8s} {b.get('tok_s',0):8.2f} {b.get('wall_s',0):8.1f} {kq['chars']:6d} "
          f"{str(kq['ok']):>4s}  {kq['sample'][:90]}")
    if not ollama_res.get("skipped"):
        oq = ollama_res.get("quality", {})
        print(f"{'ollama':8s} {'n/a':>8s} {ollama_res.get('wall_s',0):8.1f} {oq.get('chars',0):6d} "
              f"{str(oq.get('ok')):>4s}  {oq.get('sample','')[:90]}")
    else:
        print(f"{'ollama':8s} {'n/a':>8s} {'n/a':>8s} {'n/a':>6s} {'n/a':>4s}  (skipped)")

    out = RESULTS_DIR / f"compare_{mk}_{time.strftime('%Y%m%dT%H%M%S')}.json"
    RESULTS_DIR.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": mk, "prompt": prompt,
                               "kern": {k: v for k, v in kern_res.items() if k != "runs"},
                               "ollama": ollama_res}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"Saved -> {out}")
    return 0


def build_sweep_cells(grid: str, env_overrides: dict[str, str | None]) -> list[dict[str, str | None]]:
    if grid == "all":
        cells = []
        seen = set()
        for g in ("graphs", "kv_dp4a", "moe"):
            for c in SWEEP_GRIDS[g]:
                key = tuple(sorted(c.items()))
                if key not in seen:
                    seen.add(key)
                    cells.append(c)
        return cells
    if grid == "custom":
        # env_overrides themselves are the single cell
        return [dict(env_overrides)]
    cells = list(SWEEP_GRIDS.get(grid, [{}]))
    # user --env overrides apply on top of every cell
    if env_overrides:
        merged = []
        for c in cells:
            m = dict(c)
            m.update(env_overrides)
            merged.append(m)
        return merged
    return cells


def cmd_sweep(args) -> int:
    mk = args.model if args.model != "both" else "qwen"
    preset = "short"
    items = preset_ids(mk, preset, args.seq)
    # pick a representative subset for sweep speed
    if args.sweep_prompts < len(items):
        idxs = [round(i * (len(items) - 1) / max(args.sweep_prompts - 1, 1))
                for i in range(args.sweep_prompts)] if args.sweep_prompts > 1 else [0]
        items = [items[i] for i in sorted(set(idxs))]

    env_overrides: dict[str, str | None] = {}
    for e in args.env or []:
        if "=" in e:
            k, v = e.split("=", 1)
            env_overrides[k] = v
        else:
            env_overrides[e] = "1"

    cells = build_sweep_cells(args.grid, env_overrides)
    print(f"[sweep] model={mk} grid={args.grid} cells={len(cells)} prompts={len(items)} reps={args.reps}")

    results = []
    for ci, cell in enumerate(cells):
        cell_desc = ",".join(f"{k}={v}" for k, v in sorted(cell.items())) or "(baseline)"
        # Aggregate tok/s = mean of per-prompt best-of-reps
        per_prompt_best = []
        for label, ids in items:
            res = bench_config(mk, label, ids, args.tokens, args.seq,
                               reps=args.reps, env_extra=cell, quiet=True)
            per_prompt_best.append(res["best"].get("tok_s", 0.0))
        mean_tps = sum(per_prompt_best) / len(per_prompt_best) if per_prompt_best else 0.0
        results.append({"cell": cell, "env": cell_desc, "mean_tok_s": round(mean_tps, 3),
                        "per_prompt_tok_s": per_prompt_best})
        print(f"  cell {ci+1}/{len(cells)} {cell_desc:60s} -> mean {mean_tps:7.2f} tok/s  {per_prompt_best}")

    results.sort(key=lambda r: -r["mean_tok_s"])
    print("\n================ SWEEP RESULTS (sorted by mean best-of-N tok/s) ================")
    print(f"{'#':>2s} {'mean tok/s':>11s}  env")
    for i, r in enumerate(results):
        print(f"{i+1:2d} {r['mean_tok_s']:11.2f}  {r['env']}")
    out = RESULTS_DIR / f"sweep_{mk}_{args.grid}_{time.strftime('%Y%m%dT%H%M%S')}.json"
    RESULTS_DIR.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": mk, "grid": args.grid, "tokens": args.tokens,
                               "seq": args.seq, "reps": args.reps, "results": results},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out}")
    return 0


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def add_common(p):
        p.add_argument("--model", choices=["qwen", "ling", "both"], default="qwen")
        p.add_argument("--tokens", type=int, default=DEFAULT_TOKENS,
                       help="decode tokens per run (default 128)")
        p.add_argument("--seq", type=int, default=DEFAULT_SEQ,
                       help="--seq/ctx passed to kern (default 4096)")
        p.add_argument("--reps", type=int, default=3,
                       help="repetitions per config; BEST tok/s is reported (default 3)")

    p = sub.add_parser("bench", help="preset benchmark, best-of-N tok/s")
    add_common(p)
    p.add_argument("--preset", choices=["short", "long", "quality", "all", "ids"], default="short")
    p.add_argument("--raw-ids", default="", help="csv ids for --preset ids")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("quality", help="decode outputs, flag degeneration, check identity")
    add_common(p)
    p.add_argument("--preset", choices=["short", "long", "quality", "all", "ids"], default="short")
    p.add_argument("--raw-ids", default="")
    p.set_defaults(fn=cmd_quality)

    p = sub.add_parser("compare", help="kern vs `ollama run` on one prompt")
    p.add_argument("--model", choices=["qwen", "ling", "both"], default="qwen")
    p.add_argument("--prompt", default=None)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--seq", type=int, default=DEFAULT_SEQ)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--timeout", type=int, default=600)
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("sweep", help="FIREWEB_* env grid search")
    add_common(p)
    p.add_argument("--grid", choices=["graphs", "kv_dp4a", "moe", "all", "custom"], default="graphs")
    p.add_argument("--env", action="append", default=[],
                   help="KEY=VAL (or bare KEY=1) override; repeatable")
    p.add_argument("--sweep-prompts", type=int, default=4,
                   help="how many short prompts to use per cell (default 4)")
    p.set_defaults(fn=cmd_sweep)

    args = ap.parse_args()
    if getattr(args, "preset", None) == "ids" and not getattr(args, "raw_ids", ""):
        print("error: --preset ids requires --raw-ids <csv>", file=sys.stderr)
        return 2
    if not KERN.exists():
        print(f"error: {KERN} not found — build with: cargo build --release -p fireweb-cuda",
              file=sys.stderr)
        return 2
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
