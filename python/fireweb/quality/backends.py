"""Inference backend adapters for GGUF (llama.cpp), OpenAI-compatible servers, FireWeb (.fwb), and Mocks."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import requests

from prompts import EvalPrompt


@dataclass
class InferenceResult:
    text: str
    tokens_generated: int = 0
    elapsed_s: float = 0.0
    tok_per_s: float = 0.0
    top_logprobs: list[dict[str, float]] = field(default_factory=list)
    error: str | None = None


class InferenceBackend(Protocol):
    name: str

    def generate(self, prompt: EvalPrompt, collect_logprobs: bool = False) -> InferenceResult:
        ...


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def find_llama_server(bin_dir: str | Path | None = None) -> Path | None:
    """Locate llama-server.exe inside arena/api-quality/.bin or PATH."""
    if bin_dir is None:
        bin_dir = Path(__file__).resolve().parent / ".bin"
    else:
        bin_dir = Path(bin_dir)
    if bin_dir.exists():
        for p in bin_dir.rglob("llama-server.exe"):
            return p
        for p in bin_dir.rglob("llama-server"):
            if p.is_file():
                return p
    return None


class LlamaServerManager:
    """Context manager that starts llama-server.exe for a GGUF file and tears it down cleanly."""

    def __init__(
        self,
        model_path: str | Path,
        n_gpu_layers: int = 99,
        ctx_size: int = 2048,
        bin_dir: str | Path | None = None,
        startup_timeout: float = 90.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.n_gpu_layers = n_gpu_layers
        self.ctx_size = ctx_size
        self.bin_dir = bin_dir
        self.startup_timeout = startup_timeout
        self.port = _find_free_port()
        self.proc: subprocess.Popen[str] | None = None
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.log_path = self.model_path.parent / f"llama_server_{self.port}.log"

    def __enter__(self) -> "LlamaServerManager":
        exe = find_llama_server(self.bin_dir)
        if exe is None:
            raise FileNotFoundError("llama-server.exe not found in arena/api-quality/.bin")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")

        cmd = [
            str(exe),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-ngl",
            str(self.n_gpu_layers),
            "-c",
            str(self.ctx_size),
            "--seed",
            "42",
        ]
        env = os.environ.copy()
        env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")

        self._log_file = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )

        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log_file.flush()
                tail = Path(self.log_path).read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}):\n{tail}")
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2)
                if r.status_code == 200:
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.5)

        raise TimeoutError(f"llama-server did not become healthy within {self.startup_timeout}s")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if hasattr(self, "_log_file") and not self._log_file.closed:
            self._log_file.close()
        Path(self.log_path).unlink(missing_ok=True)


class OpenAICompatBackend:
    """Calls any OpenAI-compatible /v1/chat/completions endpoint (llama-server, fireweb serve, vLLM)."""

    def __init__(
        self,
        base_url: str,
        model_name: str = "local-model",
        timeout: float = 120.0,
        disable_thinking: bool = False,
        min_max_tokens: int = 0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.name = model_name
        self.timeout = timeout
        self.disable_thinking = disable_thinking
        self.min_max_tokens = min_max_tokens

    def generate(self, prompt: EvalPrompt, collect_logprobs: bool = False) -> InferenceResult:
        payload: dict[str, Any] = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.prompt},
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "max_tokens": max(prompt.max_tokens, self.min_max_tokens),
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if collect_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5

        t0 = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout,
            )
            elapsed = time.perf_counter() - t0
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return InferenceResult(text="", elapsed_s=time.perf_counter() - t0, error=str(exc))

        choice = data["choices"][0]
        msg = choice.get("message", {})
        text = msg.get("content") or ""
        # Some reasoning models put reasoning in reasoning_content
        if not text and msg.get("reasoning_content"):
            text = msg["reasoning_content"]

        usage = data.get("usage", {})
        comp_tokens = int(usage.get("completion_tokens") or max(len(text.split()), 1))
        timings = data.get("timings", {})
        tps = float(timings.get("predicted_per_second") or (comp_tokens / max(elapsed, 1e-6)))

        top_lps: list[dict[str, float]] = []
        lp_info = choice.get("logprobs")
        if isinstance(lp_info, dict) and isinstance(lp_info.get("content"), list):
            for tok_item in lp_info["content"]:
                dist = {
                    t["token"]: float(t["logprob"])
                    for t in tok_item.get("top_logprobs", [])
                    if "token" in t and "logprob" in t
                }
                if dist:
                    top_lps.append(dist)

        return InferenceResult(
            text=text,
            tokens_generated=comp_tokens,
            elapsed_s=elapsed,
            tok_per_s=tps,
            top_logprobs=top_lps,
        )


class FireWebBackend:
    """Direct adapter for FireWeb Python API (`FireWebModel.from_pretrained`) on `.fwb` files."""

    def __init__(self, model_path: str | Path, **load_kwargs: Any) -> None:
        self.model_path = str(model_path)
        self.name = f"fireweb:{Path(self.model_path).name}"
        try:
            from fireweb import AutoTokenizer, FireWebModel  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "FireWeb package is not installed/importable yet. "
                "Use OpenAICompatBackend against `fireweb serve` or install FireWeb."
            ) from exc
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = FireWebModel.from_pretrained(self.model_path, **load_kwargs)

    def generate(self, prompt: EvalPrompt, collect_logprobs: bool = False) -> InferenceResult:
        messages = [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text_in = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text_in = f"{prompt.system}\n\nUser: {prompt.prompt}\nAssistant:"

        t0 = time.perf_counter()
        out = self.model.generate(
            text_in,
            max_new_tokens=prompt.max_tokens,
            temperature=0.0,
            do_sample=False,
        )
        elapsed = time.perf_counter() - t0
        out_str = out if isinstance(out, str) else str(out)
        toks = max(len(out_str.split()), 1)
        return InferenceResult(
            text=out_str,
            tokens_generated=toks,
            elapsed_s=elapsed,
            tok_per_s=toks / max(elapsed, 1e-6),
        )


class MockBackend:
    """Deterministic mock backend for unit testing the quality suite & FWB parity checker."""

    def __init__(self, mode: str = "perfect") -> None:
        self.mode = mode
        self.name = f"mock-{mode}"

    def generate(self, prompt: EvalPrompt, collect_logprobs: bool = False) -> InferenceResult:
        perfect_map: dict[str, str] = {
            "ru_grammar_cases": "Из-за сильного дождя мы не смогли пойти в парк и остались дома пить горячий кофе с круассанами.",
            "ru_explain_concept": (
                "Оперативная память (RAM) используется системой и процессором для хранения данных. "
                "Видеопамять (VRAM) находится на видеокарте GPU и обеспечивает быстрый доступ к слоям модели. "
                "Если модель не помещается в VRAM, часть слоёв выгружается в RAM."
            ),
            "ru_translate_en_to_ru": "Отображаемые в память файлы позволяют движку инференса загружать веса модели прямо с диска без копирования в RAM.",
            "ru_idiom_meaning": "Это означает обманывать кого-либо или вводить в заблуждение.",
            "en_technical_summary": (
                "4-bit quantization preserves enough dynamic range and precision to represent weight distributions accurately. "
                "In contrast, 1-bit or 2-bit quantization causes severe information loss and quality degradation."
            ),
            "en_translate_ru_to_en": "If a model produces incoherent text, it cannot be used in production.",
            "en_analogy_reasoning": "Ingredients, because a compiler transforms source code into a program just as a kitchen transforms raw ingredients into a meal.",
            "en_cause_effect": "No. The 16 GB requirement exceeds the 8 GB VRAM capacity, so it must offload to RAM.",
            "inst_json_only": '{"language": "Python", "year": 1991, "typed": false}',
            "inst_ru_bullet_list": (
                "1. Проверка сохранения точности и связности речи.\n"
                "2. Выявление ошибок квантования или упаковки тензоров.\n"
                "3. Гарантия отсутствия деградации на целевых задачах."
            ),
            "inst_exact_word": "Paris",
            "inst_negative_constraint": "A bright star warms our world daily with solar rays.",
            "code_palindrome": (
                "def is_palindrome_clean(s: str) -> bool:\n"
                "    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n"
                "    return cleaned == cleaned[::-1]\n"
            ),
            "code_binary_search_first": (
                "def first_occurrence(nums: list[int], target: int) -> int:\n"
                "    lo, hi, ans = 0, len(nums) - 1, -1\n"
                "    while lo <= hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] == target:\n"
                "            ans = mid\n"
                "            hi = mid - 1\n"
                "        elif nums[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid - 1\n"
                "    return ans\n"
            ),
            "code_merge_intervals": (
                "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                "    if not intervals:\n"
                "        return []\n"
                "    intervals = sorted(intervals, key=lambda x: x[0])\n"
                "    merged = [intervals[0][:]]\n"
                "    for s, e in intervals[1:]:\n"
                "        if s <= merged[-1][1]:\n"
                "            merged[-1][1] = max(merged[-1][1], e)\n"
                "        else:\n"
                "            merged.append([s, e])\n"
                "    return merged\n"
            ),
            "code_ru_prime_sum": (
                "def sum_primes(n: int) -> int:\n"
                "    if n <= 2:\n"
                "        return 0\n"
                "    sieve = [True] * n\n"
                "    sieve[0] = sieve[1] = False\n"
                "    for i in range(2, int(n**0.5) + 1):\n"
                "        if sieve[i]:\n"
                "            for j in range(i * i, n, i):\n"
                "                sieve[j] = False\n"
                "    return sum(i for i, ok in enumerate(sieve) if ok)\n"
            ),
            "math_word_problem": "80 * 2.5 = 200 km, plus 120 km = 320 km.\nAnswer: 320",
            "math_ru_algebra": "Пусть тетрадь стоит x, тогда ручка x+20. 3x + 2(x+20) = 190 -> 5x = 150 -> x = 30.\nОтвет: 30",
            "math_probability": "Pairs summing to 7: (1,6),(2,5),(3,4),(4,3),(5,2),(6,1).\nAnswer: 6",
            "logic_knights_knaves": "Alice cannot be a Knight because a Knight would not call herself a Knave. Therefore Alice is a Knave, her statement is false, and Bob is a Knight.",
            "edge_needle_recall": "FIREWEB-9472",
            "edge_ru_no_cjk_leak": (
                "Новый ноутбук работает очень тихо и быстро запускает все рабочие проекты. "
                "Клавиатура удобная, а экран радует чётким изображением при долгой работе. "
                "Батарея спокойно держит заряд весь рабочий день."
            ),
            "edge_anti_loop": "January, February, March, April, May, June, July, August, September, October, November, December",
            "edge_mixed_ru_code": "Этот генератор списка создаёт квадраты всех чётных чисел от 0 до 8. Условие отбирает только числа, которые делятся на 2 без остатка.",
        }

        if self.mode == "perfect":
            txt = perfect_map.get(prompt.id, "OK")
            lps = [{"OK": -0.01, "No": -5.0}] if collect_logprobs else []
            return InferenceResult(text=txt, tokens_generated=len(txt.split()), elapsed_s=0.05, tok_per_s=200.0, top_logprobs=lps)

        if self.mode == "degraded":
            # Simulates broken quantization / repacking: CJK leakage + wrong math + broken code
            txt = "错误数据 gibberish " + ("repeat token " * 8)
            lps = [{"错误": -0.2, "OK": -4.5}] if collect_logprobs else []
            return InferenceResult(text=txt, tokens_generated=25, elapsed_s=0.05, tok_per_s=200.0, top_logprobs=lps)

        return InferenceResult(text="", tokens_generated=0, elapsed_s=0.01, tok_per_s=0.0)
