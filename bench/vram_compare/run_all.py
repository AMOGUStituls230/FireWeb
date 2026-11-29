"""Raw VRAM + tok/s comparison: llama.cpp vs Ollama vs FireWeb CUDA.

Sequential runs, GPU state cleaned between engines (ollama stop / process
exit frees VRAM). nvidia-smi polled every ~150 ms during each run; peak
VRAM and engine-reported tok/s are written to per-run raw logs.
"""
import json
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "logs"
LLAMA_CLI = ROOT / "arena/api-bench/.bin/llama-cli.exe"
QWEN_GGUF = ROOT / "arena/api-bench/models/Qwen3-4B-Q4_K_M.gguf"
LING_GGUF = Path(r"C:\Users\SRV_N297\.lmstudio\models\inclusionAI\Ling-3.0-tiny-GGUF\Ling-3.0-tiny-Q4_K_M.gguf")
QWEN_FWB = ROOT / "models/Qwen3-4B-Q4_K_M.compact.fwb"
LING_FWB = ROOT / "models/Ling-3.0-tiny-Q4_K_M.compact.fwb"
KERN = ROOT / "target/release/kern-rust-cuda.exe"

PROMPT = "Explain the difference between TCP and UDP in two sentences."
N_TOK = 256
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
        time.sleep(0.15)


def peak_vram():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True)
    return int(out.strip().split()[0])


def run_logged(name, cmd, cwd=None, env=None, timeout=600, stdin_text=None):
    """Run cmd, sample VRAM, save raw stdout+stderr to logs/<name>.log."""
    log_path = OUT / f"{name}.log"
    samples = []
    stop = threading.Event()
    t = threading.Thread(target=vram_sample, args=(stop, samples), daemon=True)
    t.start()
    t0 = time.time()
    base = peak_vram()
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, env=env, input=stdin_text,
            capture_output=True, text=True, timeout=timeout)
        rc = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        rc = -9
        stdout = (e.stdout or "") if isinstance(e.stdout, str) else ""
        stderr = (e.stderr or "") if isinstance(e.stderr, str) else "" + "\nTIMEOUT"
    dt = time.time() - t0
    time.sleep(0.4)  # let teardown settle
    stop.set()
    t.join(timeout=3)
    peak = max(samples) if samples else base
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"# cmd: {' '.join(str(c) for c in cmd)}\n")
        f.write(f"# wall_s: {dt:.2f}\n")
        f.write(f"# vram_base_mib: {base}\n")
        f.write(f"# vram_peak_mib: {peak}\n")
        f.write(f"# vram_samples_mib: {samples}\n")
        f.write(f"# rc: {rc}\n")
        f.write("=== STDOUT ===\n" + stdout + "\n=== STDERR ===\n" + stderr)
    return {"name": name, "rc": rc, "wall_s": dt, "vram_base": base,
            "vram_peak": peak, "log": str(log_path)}


def ollama_unload_all():
    subprocess.run(["ollama", "stop", "qwen3:4b"], capture_output=True, timeout=30)
    subprocess.run(["ollama", "stop", "ling3-tiny"], capture_output=True, timeout=30)
    time.sleep(2)


def ollama_generate(model):
    body = json.dumps({
        "model": model, "prompt": PROMPT, "stream": False,
        "options": {"num_predict": N_TOK, "temperature": 0},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    eval_count = resp.get("eval_count", 0)
    eval_ns = resp.get("eval_duration", 0)
    tps = eval_count / (eval_ns / 1e9) if eval_ns else 0.0
    return resp, dt, tps


def run_ollama(model_tag, log_name):
    ollama_unload_all()
    base = peak_vram()
    samples = []
    stop = threading.Event()
    th = threading.Thread(target=vram_sample, args=(stop, samples), daemon=True)
    th.start()
    t0 = time.time()
    try:
        resp, dt, tps = ollama_generate(model_tag)
        err = ""
    except Exception as e:
        resp, dt, tps, err = {}, time.time() - t0, 0.0, repr(e)
    time.sleep(0.5)
    ollama_unload_all()
    stop.set()
    th.join(timeout=3)
    peak = max(samples) if samples else base
    log_path = OUT / f"{log_name}.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"# model: {model_tag}\n# wall_s: {dt:.2f}\n# eval_count: "
                f"{resp.get('eval_count')}\n# eval_duration_ns: {resp.get('eval_duration')}\n"
                f"# tok_per_s: {tps:.2f}\n# vram_base_mib: {base}\n"
                f"# vram_peak_mib: {peak}\n# vram_samples_mib: {samples}\n"
                f"# err: {err}\n")
        f.write("=== RESPONSE JSON ===\n" + json.dumps(resp, indent=2)[:200000])
    return {"name": log_name, "tok_s": tps, "vram_peak": peak,
            "eval_count": resp.get("eval_count"), "log": str(log_path)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []

    # 1. llama.cpp (llama-cli) — Qwen
    ollama_unload_all()
    results.append(run_logged(
        "llamacpp_qwen3-4b",
        [str(LLAMA_CLI), "-m", str(QWEN_GGUF), "-ngl", "99",
         "-p", PROMPT, "-n", str(N_TOK), "--temp", "0"],
        timeout=600))

    # 2. llama.cpp — Ling
    ollama_unload_all()
    results.append(run_logged(
        "llamacpp_ling3-tiny",
        [str(LLAMA_CLI), "-m", str(LING_GGUF), "-ngl", "99",
         "-p", PROMPT, "-n", str(N_TOK), "--temp", "0"],
        timeout=600))

    # 3. Ollama — Qwen
    results.append(run_ollama("qwen3:4b", "ollama_qwen3-4b"))

    # 4. Ollama — Ling
    results.append(run_ollama("ling3-tiny", "ollama_ling3-tiny"))

    # 5. FireWeb — Qwen
    ollama_unload_all()
    results.append(run_logged(
        "fireweb_qwen3-4b",
        [str(KERN), "run", str(QWEN_FWB), "--ids",
         "151744,1985,374,279", "--tokens", str(N_TOK), "--seq", "2048"],
        timeout=600))

    # 6. FireWeb — Ling
    ollama_unload_all()
    results.append(run_logged(
        "fireweb_ling3-tiny",
        [str(KERN), "run", str(LING_FWB), "--ids",
         "151744,1985,374,279", "--tokens", str(N_TOK), "--seq", "2048"],
        timeout=600))

    ollama_unload_all()
    summary = OUT / "summary.json"
    summary.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
