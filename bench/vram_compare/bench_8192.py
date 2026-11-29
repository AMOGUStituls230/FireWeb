"""Long-generation benchmark: max_tokens=8192, ctx=4096 for all engines.

ctx=4096 < 8192 tokens, so each engine generates until its context fills
(~4k tokens). FireWeb's pos<max_seq guard stops it cleanly; tok/s is measured
over tokens actually produced. Raw logs -> logs8192/.
"""
import json
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "logs8192"
LLAMA_CLI = ROOT / "arena/api-bench/.bin/llama-cli.exe"
QWEN_GGUF = ROOT / "arena/api-bench/models/Qwen3-4B-Q4_K_M.gguf"
LING_GGUF = Path(r"C:\Users\SRV_N297\.lmstudio\models\inclusionAI\Ling-3.0-tiny-GGUF\Ling-3.0-tiny-Q4_K_M.gguf")
QWEN_FWB = ROOT / "models/Qwen3-4B-Q4_K_M.compact.fwb"
LING_FWB = ROOT / "models/Ling-3.0-tiny-Q4_K_M.compact.fwb"
KERN = ROOT / "target/release/kern-rust-cuda.exe"

PROMPT = ("Write a very long, detailed essay about the complete history of "
          "computing from mechanical calculators to modern GPUs. Do not stop early.")
N_TOK = 8192
CTX = 4096
OLLAMA_URL = "http://localhost:11434/api/generate"


def vram_sample(stop_evt, samples):
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=5)
            samples.append(int(out.strip().split()[0]))
        except Exception:
            pass
        time.sleep(0.3)


def peak_vram():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True)
    return int(out.strip().split()[0])


def run_logged(name, cmd, timeout=1800):
    log_path = OUT / f"{name}.log"
    samples = []
    stop = threading.Event()
    t = threading.Thread(target=vram_sample, args=(stop, samples), daemon=True)
    t.start()
    t0 = time.time()
    base = peak_vram()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        rc = -9
        stdout = e.stdout if isinstance(e.stdout, str) else ""
        stderr = (e.stderr if isinstance(e.stderr, str) else "") + "\nTIMEOUT"
    dt = time.time() - t0
    time.sleep(0.5)
    stop.set()
    t.join(timeout=3)
    peak = max(samples) if samples else base
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"# cmd: {' '.join(str(c) for c in cmd)}\n# wall_s: {dt:.2f}\n"
                f"# vram_base_mib: {base}\n# vram_peak_mib: {peak}\n"
                f"# vram_samples_mib: {samples}\n# rc: {rc}\n"
                f"=== STDOUT ===\n{stdout}\n=== STDERR ===\n{stderr}")
    return {"name": name, "rc": rc, "wall_s": round(dt, 2),
            "vram_peak": peak, "log": str(log_path)}


def ollama_unload_all():
    for m in ("qwen3:4b", "ling3-tiny"):
        subprocess.run(["ollama", "stop", m], capture_output=True, timeout=30)
    time.sleep(2)


def run_ollama(model_tag, log_name):
    ollama_unload_all()
    base = peak_vram()
    samples = []
    stop = threading.Event()
    th = threading.Thread(target=vram_sample, args=(stop, samples), daemon=True)
    th.start()
    t0 = time.time()
    body = json.dumps({
        "model": model_tag, "prompt": PROMPT, "stream": False,
        "options": {"num_predict": N_TOK, "temperature": 0, "num_ctx": CTX},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    err = ""
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            resp = json.loads(r.read())
    except Exception as e:
        resp, err = {}, repr(e)
    dt = time.time() - t0
    time.sleep(0.5)
    ollama_unload_all()
    stop.set()
    th.join(timeout=3)
    peak = max(samples) if samples else base
    eval_count = resp.get("eval_count", 0)
    eval_ns = resp.get("eval_duration", 0)
    tps = eval_count / (eval_ns / 1e9) if eval_ns else 0.0
    log_path = OUT / f"{log_name}.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"# model: {model_tag}\n# wall_s: {dt:.2f}\n# eval_count: {eval_count}\n"
                f"# eval_duration_ns: {eval_ns}\n# tok_per_s: {tps:.2f}\n"
                f"# vram_base_mib: {base}\n# vram_peak_mib: {peak}\n"
                f"# vram_samples_mib: {samples}\n# err: {err}\n"
                f"=== RESPONSE JSON ===\n" + json.dumps(resp, indent=2)[:200000])
    return {"name": log_name, "tok_s": round(tps, 2), "eval_count": eval_count,
            "vram_peak": peak, "log": str(log_path)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []

    ollama_unload_all()
    results.append(run_logged("llamacpp_qwen3-4b_ctx4096",
        [str(LLAMA_CLI), "-m", str(QWEN_GGUF), "-ngl", "99",
         "--ctx-size", str(CTX), "-p", PROMPT, "-n", str(N_TOK), "--temp", "0"]))

    ollama_unload_all()
    results.append(run_logged("llamacpp_ling3-tiny_ctx4096",
        [str(LLAMA_CLI), "-m", str(LING_GGUF), "-ngl", "99",
         "--ctx-size", str(CTX), "-p", PROMPT, "-n", str(N_TOK), "--temp", "0"]))

    results.append(run_ollama("qwen3:4b", "ollama_qwen3-4b_ctx4096"))
    results.append(run_ollama("ling3-tiny", "ollama_ling3-tiny_ctx4096"))

    ollama_unload_all()
    # Tokenize the essay prompt once; feed raw ids to kern with --seq 4096
    # (its ctx) and --tokens 8192 (it stops at the ctx boundary).
    from fireweb.tokenizer import FireWebTokenizer
    tok = FireWebTokenizer.from_pretrained(QWEN_FWB)
    ids = ",".join(str(t) for t in tok.encode(PROMPT))
    ids_arg = ["--ids", ids]

    results.append(run_logged("fireweb_qwen3-4b_ctx4096",
        [str(KERN), "run", str(QWEN_FWB), *ids_arg,
         "--tokens", str(N_TOK), "--seq", str(CTX)]))

    results.append(run_logged("fireweb_ling3-tiny_ctx4096",
        [str(KERN), "run", str(LING_FWB), *ids_arg,
         "--tokens", str(N_TOK), "--seq", str(CTX)]))

    ollama_unload_all()
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
