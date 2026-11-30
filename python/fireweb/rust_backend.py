"""Bridge to the native `kern-rust-cuda` FireWeb runtime (`.fwb` -> GPU decode).

The Rust binary (`crates/fireweb-cuda`) loads a `.fwb` file, requantizes weights
to the coalesced Q4_FWB layout, and runs the full dense transformer decode loop
(RMSNorm / QKV GEMV / qk-norm / RoPE / GQA attention / SwiGLU / tied LM head)
with greedy sampling. This module locates the binary and marshals token ids.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

_IDS_RE = re.compile(r"^ids:\s*\[([0-9,\s]*)\]", re.MULTILINE)


def find_rust_cuda_exe() -> Path | None:
    """Locate `kern-rust-cuda` binary: env override, repo target dir, or PATH."""
    env = os.environ.get("FIREWEB_RUST_CUDA")
    if env:
        p = Path(env)
        if p.exists():
            return p
    # Walk up from this file looking for <repo>/target/release/kern-rust-cuda
    here = Path(__file__).resolve()
    for parent in here.parents:
        for name in ("kern-rust-cuda.exe", "kern-rust-cuda"):
            cand = parent / "target" / "release" / name
            if cand.exists():
                return cand
    return shutil.which("kern-rust-cuda") or shutil.which("kern-rust-cuda.exe")


def generate_rust(
    model_path: str | Path,
    prompt_ids: list[int],
    max_tokens: int,
    *,
    max_seq: int | None = None,
    threads: int | None = None,
    rep_penalty: float = 1.0,
    no_repeat_ngram: int = 0,
    exe: Path | None = None,
    timeout_s: float | None = None,
) -> tuple[list[int], str]:
    """Run greedy decode in the Rust runtime.

    Returns `(generated_ids, raw_stdout)`. Raises RuntimeError on failure.
    """
    exe = exe or find_rust_cuda_exe()
    if exe is None:
        raise RuntimeError(
            "kern-rust-cuda binary not found. Build it with `cargo build --release -p kern-rust-cuda` "
            "or set FIREWEB_RUST_CUDA=/path/to/kern-rust-cuda(.exe)."
        )
    if max_seq is None:
        max_seq = max(512, len(prompt_ids) + max_tokens + 64)
    if threads is None:
        threads = os.cpu_count() or 8
    ids_arg = ",".join(str(int(t)) for t in prompt_ids)
    cmd = [
        str(exe),
        "run",
        str(model_path),
        "--ids",
        ids_arg,
        "--tokens",
        str(max_tokens),
        "--seq",
        str(max_seq),
        "--threads",
        str(threads),
        "--rep-penalty",
        str(rep_penalty),
        "--no-repeat-ngram",
        str(no_repeat_ngram),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        encoding="utf-8",
        errors="replace",
    )
    out = proc.stdout or ""
    if proc.returncode != 0:
        raise RuntimeError(
            f"kern-rust-cuda failed (rc={proc.returncode}):\n{out}\n{proc.stderr}"
        )
    m = _IDS_RE.search(out)
    if not m:
        raise RuntimeError(f"kern-rust-cuda produced no `ids:` line:\n{out}")
    gen = [int(x) for x in m.group(1).split(",") if x.strip()]
    return gen, out


class RustEngineSession:
    """Persistent `kern-rust-cuda serve` session.

    Spawns the Rust runtime once (CUDA context + PTX JIT + model load) and then
    serves `REQ <max_new> <rep_penalty> <ngram> <ids>` requests over a line
    protocol, avoiding the ~1-3s reload cost per prompt. Each REQ is an
    independent prompt->decode call (per-request state is reset engine-side).
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        max_seq: int | None = None,
        threads: int | None = None,
        exe: Path | None = None,
        startup_timeout_s: float = 600.0,
    ) -> None:
        exe = exe or find_rust_cuda_exe()
        if exe is None:
            raise RuntimeError(
                "kern-rust-cuda binary not found. Build it with `cargo build --release -p kern-rust-cuda` "
                "or set FIREWEB_RUST_CUDA=/path/to/kern-rust-cuda(.exe)."
            )
        self.model_path = Path(model_path)
        if max_seq is None:
            max_seq = 4096
        if threads is None:
            threads = os.cpu_count() or 8
        cmd = [
            str(exe),
            "serve",
            str(self.model_path),
            "--seq",
            str(max_seq),
            "--threads",
            str(threads),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._stdin = self._proc.stdin
        self._stdout = self._proc.stdout
        self._wait_ready(startup_timeout_s)

    def _wait_ready(self, timeout_s: float) -> None:
        """Read stdout lines until READY. Load diagnostics precede it."""
        import time as _time

        deadline = _time.monotonic() + timeout_s
        while True:
            remaining = deadline - _time.monotonic()
            if remaining <= 0:
                self.close()
                raise RuntimeError(f"kern-rust-cuda serve startup timed out after {timeout_s:.0f}s")
            line = self._stdout.readline()
            if not line:
                err = ""
                try:
                    err = self._proc.stderr.read() if self._proc.stderr else ""
                except Exception:
                    pass
                self.close()
                raise RuntimeError(
                    f"kern-rust-cuda serve exited during startup (rc={self._proc.poll()}):\n{err}"
                )
            line = line.strip()
            if line == "READY":
                return
            if line.startswith("ERR"):
                self.close()
                raise RuntimeError(f"kern-rust-cuda serve init error: {line}")
            # else: diagnostic line from load_model etc.; keep waiting.

    def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        *,
        rep_penalty: float = 1.0,
        no_repeat_ngram: int = 0,
        timeout_s: float | None = None,
    ) -> list[int]:
        """Send one REQ and return generated token ids (excludes prompt)."""
        if not prompt_ids:
            raise ValueError("empty prompt_ids")
        ids_arg = ",".join(str(int(t)) for t in prompt_ids)
        req = f"REQ {int(max_tokens)} {float(rep_penalty)} {int(no_repeat_ngram)} {ids_arg}\n"
        try:
            self._stdin.write(req)
            self._stdin.flush()
            line = self._stdout.readline()
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"kern-rust-cuda serve pipe broken: {e}") from e
        if not line:
            err = ""
            try:
                err = self._proc.stderr.read() if self._proc.stderr else ""
            except Exception:
                pass
            raise RuntimeError(
                f"kern-rust-cuda serve exited (rc={self._proc.poll()}):\n{err}"
            )
        line = line.strip()
        if line.startswith("OK "):
            parts = line.split()
            n = int(parts[1]) if len(parts) > 1 else 0
            # Protocol is `OK <n> <tps> <id0>...` (len >= 3 + n); also tolerate
            # legacy `OK <n> <id0>...` if a third-party/test stub omits <tps>.
            if len(parts) >= 3 + n:
                try:
                    self.last_tok_per_s = float(parts[2])
                except ValueError:
                    self.last_tok_per_s = None
                id_start = 3
            else:
                self.last_tok_per_s = None
                id_start = 2
            ids = [int(x) for x in parts[id_start : id_start + n]]
            return ids
        if line.startswith("ERR"):
            raise RuntimeError(f"kern-rust-cuda serve error: {line[4:].strip()}")
        raise RuntimeError(f"kern-rust-cuda serve: unexpected reply: {line[:200]!r}")

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        on_token: Any = None,
        *,
        rep_penalty: float = 1.0,
        no_repeat_ngram: int = 0,
    ) -> list[int]:
        """Streaming SREQ variant: invokes `on_token(tid)` as tokens arrive, then returns ids."""
        if not prompt_ids:
            raise ValueError("empty prompt_ids")
        ids_arg = ",".join(str(int(t)) for t in prompt_ids)
        req = f"SREQ {int(max_tokens)} {float(rep_penalty)} {int(no_repeat_ngram)} {ids_arg}\n"
        try:
            self._stdin.write(req)
            self._stdin.flush()
            while True:
                line = self._stdout.readline()
                if not line:
                    err = ""
                    try:
                        err = self._proc.stderr.read() if self._proc.stderr else ""
                    except Exception:
                        pass
                    raise RuntimeError(
                        f"kern-rust-cuda serve exited (rc={self._proc.poll()}):\n{err}"
                    )
                line = line.strip()
                if line.startswith("TOK "):
                    if on_token is not None:
                        on_token(int(line[4:].strip()))
                    continue
                if line.startswith("OK "):
                    parts = line.split()
                    n = int(parts[1]) if len(parts) > 1 else 0
                    if len(parts) >= 3 + n:
                        try:
                            self.last_tok_per_s = float(parts[2])
                        except ValueError:
                            self.last_tok_per_s = None
                        id_start = 3
                    else:
                        self.last_tok_per_s = None
                        id_start = 2
                    return [int(x) for x in parts[id_start : id_start + n]]
                if line.startswith("ERR"):
                    raise RuntimeError(f"kern-rust-cuda serve error: {line[4:].strip()}")
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"kern-rust-cuda serve pipe broken: {e}") from e

    def ping(self) -> bool:
        try:
            self._stdin.write("PING\n")
            self._stdin.flush()
            return self._stdout.readline().strip() == "PONG"
        except Exception:
            return False

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._stdin.write("QUIT\n")
                self._stdin.flush()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        for stream in (self._stdin, self._stdout, self._proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass

    def __enter__(self) -> "RustEngineSession":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
