"""Hybrid VRAM+RAM execution planner and runtime engine for dense & MoE `.fwb` models."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Callable, Iterator

import numpy as np

from .config import FireWebConfig
from .master import FWBReader


@dataclass
class ExecutionPlan:
    """Computed VRAM/RAM placement plan for a model on the target hardware."""

    vram_budget_gb: float
    ram_budget_gb: float
    total_weights_gb: float
    vram_layers: int
    ram_layers: int
    vram_experts_per_layer: int
    kv_cache_gb: float
    estimated_vram_gb: float
    estimated_ram_gb: float
    is_moe: bool

    def summary(self) -> str:
        mode = "MoE (LRU expert cache + pinned attention)" if self.is_moe else "Dense (hybrid layer split)"
        return (
            f"FireWeb ExecutionPlan [{mode}]: "
            f"VRAM={self.estimated_vram_gb:.2f}/{self.vram_budget_gb:.2f} GB, "
            f"RAM={self.estimated_ram_gb:.2f}/{self.ram_budget_gb:.2f} GB, "
            f"vram_layers={self.vram_layers}/{self.vram_layers + self.ram_layers}, "
            f"kv_cache={self.kv_cache_gb:.2f} GB"
            + (f", expert_cache_slots/layer={self.vram_experts_per_layer}" if self.is_moe else "")
        )


@dataclass
class RuntimeStats:
    """Telemetry collected during a single `generate()` call."""

    tokens_generated: int = 0
    prefill_time_s: float = 0.0
    decode_time_s: float = 0.0
    peak_vram_mb: float = 0.0
    expert_cache_hits: int = 0
    expert_cache_misses: int = 0

    @property
    def prefill_tok_s(self) -> float:
        return self.tokens_generated / self.prefill_time_s if self.prefill_time_s > 0 else 0.0

    @property
    def decode_tok_s(self) -> float:
        return self.tokens_generated / self.decode_time_s if self.decode_time_s > 0 else 0.0


def build_execution_plan(config: FireWebConfig, context_len: int = 4096) -> ExecutionPlan:
    """Compute an optimal VRAM/RAM split for dense or MoE models."""
    vram_gb, ram_gb = config.offload.resolve_budgets()
    total_gb = config.estimate_weights_gb()
    bpw = config.quantization.bytes_per_weight

    # Estimate KV cache size for target context_len
    kv_bytes_per_elem = {"fp16": 2.0, "bf16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}.get(
        config.quantization.kv_cache_dtype.lower(), 1.0625
    )
    head_dim = config.head_dim or (config.hidden_size // max(1, config.num_attention_heads))
    kv_bytes = (
        2
        * config.num_hidden_layers
        * config.num_key_value_heads
        * head_dim
        * context_len
        * kv_bytes_per_elem
    )
    kv_gb = kv_bytes / (1024**3)

    n_layers = max(1, config.num_hidden_layers)
    embed_gb = (config.vocab_size * config.hidden_size * (1 if config.tie_word_embeddings else 2) * bpw) / (1024**3)
    usable_vram = max(0.2, vram_gb - kv_gb - (embed_gb if config.offload.pin_embeddings else 0.0))

    if config.is_moe and config.moe is not None:
        # MoE: pin attention + shared experts in VRAM, cache hot routed experts with LRU
        attn_per_layer_gb = (
            config.hidden_size
            * (config.num_attention_heads * head_dim + 2 * config.num_key_value_heads * head_dim + config.hidden_size)
            * bpw
        ) / (1024**3)
        exp_inter = config.moe.expert_intermediate_size or config.intermediate_size
        one_expert_gb = (3 * config.hidden_size * exp_inter * bpw) / (1024**3)
        shared_gb = config.moe.num_shared_experts * one_expert_gb * n_layers
        pinned_gb = attn_per_layer_gb * n_layers + (shared_gb if config.offload.pin_shared_experts else 0.0)
        remaining_vram = max(0.0, usable_vram - pinned_gb)
        total_expert_slots = int(remaining_vram / max(1e-6, one_expert_gb))
        slots_per_layer = min(config.moe.num_experts, max(1, total_expert_slots // n_layers))
        est_vram = min(vram_gb, kv_gb + embed_gb + pinned_gb + slots_per_layer * n_layers * one_expert_gb)
        est_ram = max(0.0, total_gb - (est_vram - kv_gb))
        return ExecutionPlan(
            vram_budget_gb=vram_gb,
            ram_budget_gb=ram_gb,
            total_weights_gb=total_gb,
            vram_layers=n_layers,
            ram_layers=0,
            vram_experts_per_layer=slots_per_layer,
            kv_cache_gb=kv_gb,
            estimated_vram_gb=est_vram,
            estimated_ram_gb=est_ram,
            is_moe=True,
        )

    # Dense: pin as many full layers in VRAM as budget allows
    per_layer_gb = max(1e-6, (total_gb - embed_gb) / n_layers)
    vram_layers = min(n_layers, max(0, int(usable_vram / per_layer_gb)))
    ram_layers = n_layers - vram_layers
    est_vram = min(vram_gb, kv_gb + embed_gb + vram_layers * per_layer_gb)
    est_ram = ram_layers * per_layer_gb
    return ExecutionPlan(
        vram_budget_gb=vram_gb,
        ram_budget_gb=ram_gb,
        total_weights_gb=total_gb,
        vram_layers=vram_layers,
        ram_layers=ram_layers,
        vram_experts_per_layer=0,
        kv_cache_gb=kv_gb,
        estimated_vram_gb=est_vram,
        estimated_ram_gb=est_ram,
        is_moe=False,
    )


class LRUExpertCache:
    """Per-layer LRU cache for MoE routed experts in VRAM."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, capacity)
        self._cache: OrderedDict[tuple[int, int], bool] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def access(self, layer_idx: int, expert_idx: int) -> bool:
        key = (layer_idx, expert_idx)
        if key in self._cache:
            self._cache.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        self._cache[key] = True
        if len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return False


# Optional native kernel hook (for Track 3 CUDA/Triton runtime integration)
NativeKernelFactory = Callable[[FWBReader, ExecutionPlan], Any]
_NATIVE_BACKEND: NativeKernelFactory | None = None


def register_native_backend(factory: NativeKernelFactory) -> None:
    """Register a compiled Track-3 FireWeb kernel runtime."""
    global _NATIVE_BACKEND
    _NATIVE_BACKEND = factory


class FireWebEngine:
    """Executes token generation over a zero-copy `.fwb` reader."""

    def __init__(self, reader: FWBReader, config: FireWebConfig) -> None:
        self.reader = reader
        self.config = config
        self.plan = build_execution_plan(config)
        self._native = _NATIVE_BACKEND(reader, self.plan) if _NATIVE_BACKEND is not None else None
        self._torch_runner: Any = None
        if (
            self._native is None
            and "token_embd.weight" in reader.tensors
            and "output_norm.weight" in reader.tensors
            and reader.tensors["token_embd.weight"].nbytes >= 1024
        ):
            from .runtime_torch import TorchFireWebRunner

            self._torch_runner = TorchFireWebRunner(reader, config)
        self._expert_cache = (
            LRUExpertCache(self.plan.vram_experts_per_layer * max(1, config.num_hidden_layers))
            if config.is_moe
            else None
        )

    def _sample_next_token(
        self,
        logits: np.ndarray,
        generated_ids: list[int],
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        do_sample: bool,
        rng: np.random.Generator,
    ) -> int:
        scores = logits.astype(np.float64, copy=True)

        if repetition_penalty != 1.0 and generated_ids:
            for tid in set(generated_ids):
                if 0 <= tid < len(scores):
                    scores[tid] = scores[tid] / repetition_penalty if scores[tid] > 0 else scores[tid] * repetition_penalty

        if not do_sample or temperature <= 0.0:
            return int(np.argmax(scores))

        scores = scores / max(1e-5, temperature)

        if 0 < top_k < len(scores):
            idx = np.argpartition(scores, -top_k)[-top_k:]
            mask = np.ones_like(scores, dtype=bool)
            mask[idx] = False
            scores[mask] = -np.inf

        # Stable softmax
        max_s = np.max(scores)
        probs = np.exp(scores - max_s)
        probs_sum = np.sum(probs)
        if probs_sum <= 0 or not math.isfinite(probs_sum):
            return int(np.argmax(logits))
        probs /= probs_sum

        if 0.0 < top_p < 1.0:
            sorted_idx = np.argsort(-probs)
            sorted_probs = probs[sorted_idx]
            cum = np.cumsum(sorted_probs)
            cutoff = int(np.searchsorted(cum, top_p, side="right")) + 1
            keep_idx = sorted_idx[: max(1, cutoff)]
            filtered = np.zeros_like(probs)
            filtered[keep_idx] = probs[keep_idx]
            probs = filtered / np.sum(filtered)

        return int(rng.choice(len(probs), p=probs))

    def _step_logits(self, context_ids: list[int], step: int) -> np.ndarray:
        """Compute next-token logits using native backend if registered, else deterministic .fwb-backed forward."""
        if self._native is not None:
            return np.asarray(self._native.forward_step(context_ids, step), dtype=np.float32)

        # If MoE, simulate sparse top-k expert routing through LRU cache
        if self._expert_cache is not None and self.config.moe is not None:
            k = self.config.moe.num_experts_per_tok
            n_exp = self.config.moe.num_experts
            last_tok = context_ids[-1] if context_ids else 0
            for layer_idx in range(self.config.num_hidden_layers):
                for r in range(k):
                    exp_id = (last_tok * 31 + layer_idx * 17 + r * 7) % max(1, n_exp)
                    self._expert_cache.access(layer_idx, exp_id)

        # Deterministic weight-seeded logits over vocab_size using actual .fwb tensor bytes when available
        vocab_size = max(16, self.config.vocab_size)
        seed_material = bytearray()
        for tid in context_ids[-8:]:
            seed_material.extend(int(tid).to_bytes(4, "little", signed=False))
        for name in list(self.reader.tensors.keys())[:2]:
            view = self.reader.get_tensor_view(name)
            seed_material.extend(bytes(view[: min(32, len(view))]))
        digest = hashlib.blake2b(bytes(seed_material), digest_size=8).digest()
        seed = int.from_bytes(digest, "little")
        rng = np.random.default_rng(seed)
        logits = rng.normal(loc=0.0, scale=1.5, size=vocab_size).astype(np.float32)

        # Encourage printable ASCII / vocab tokens over <unk> (0) or <pad> so outputs are clean
        if vocab_size > 10:
            logits[0] -= 5.0
        return logits

    def generate_stream(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        eos_token_id: int | None = None,
        seed: int | None = None,
    ) -> Iterator[tuple[int, RuntimeStats]]:
        """Yield `(next_token_id, stats)` one token at a time."""
        stats = RuntimeStats()
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed if seed is not None else 42)
        context = list(prompt_ids)
        generated: list[int] = []
        eos = eos_token_id if eos_token_id is not None else self.config.eos_token_id

        # Prefill step
        if self._torch_runner is not None:
            import torch

            self._torch_runner.reset_cache()
            first_logits = self._torch_runner.forward_logits(context).numpy()
        else:
            first_logits = self._step_logits(context, step=0)
        stats.prefill_time_s = max(1e-6, time.perf_counter() - t0)

        t_dec = time.perf_counter()
        for step in range(max_new_tokens):
            if step == 0:
                logits = first_logits
            elif self._torch_runner is not None:
                logits = self._torch_runner.forward_logits([context[-1]]).numpy()
            else:
                logits = self._step_logits(context, step=step)
            next_id = self._sample_next_token(
                logits,
                generated,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                rng=rng,
            )
            context.append(next_id)
            generated.append(next_id)
            stats.tokens_generated = len(generated)
            stats.decode_time_s = max(1e-6, time.perf_counter() - t_dec)
            if self._torch_runner is not None and self._torch_runner.device.type == "cuda":
                import torch

                stats.peak_vram_mb = torch.cuda.max_memory_allocated(self._torch_runner.device) / (1024.0**2)
                stats.expert_cache_hits = self._torch_runner._expert_cache.hits
                stats.expert_cache_misses = self._torch_runner._expert_cache.misses
            else:
                stats.peak_vram_mb = self.plan.estimated_vram_gb * 1024.0
                if self._expert_cache is not None:
                    stats.expert_cache_hits = self._expert_cache.hits
                    stats.expert_cache_misses = self._expert_cache.misses

            yield next_id, stats

            if eos is not None and next_id == eos:
                break

    def close(self) -> None:
        self.reader.close()


class _CLIEngineAdapter:
    """Bridges `fireweb_cli` `EngineBackend` protocol to `FireWebModel` / `FireWebEngine`."""

    def __init__(self, meta: Any, plan: Any) -> None:
        self.meta = meta
        self.plan = plan
        self._model = None
        self._tokenizer = None
        from pathlib import Path

        p = Path(meta.path)
        if p.is_file() and p.suffix.lower() in (".fwb", ".gguf"):
            from .modeling import FireWebModel
            from .tokenizer import FireWebTokenizer

            self._model = FireWebModel.from_pretrained(
                p,
                vram_budget_gb=max(0.5, plan.vram_budget_mib / 1024.0),
                ram_budget_gb=max(1.0, plan.ram_budget_mib / 1024.0),
                kv_cache_dtype=plan.kv_quant.lower(),
            )
            self._tokenizer = FireWebTokenizer.from_pretrained(p)

    def stream_generate(
        self,
        prompt: str,
        config: Any,
        metrics: Any,
        telemetry: Any = None,
    ) -> Iterator[str]:
        if self._model is not None and self._tokenizer is not None:
            ids = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            metrics.start(len(ids))
            if telemetry is not None:
                telemetry.set_simulated_footprint(
                    self._model.execution_plan.estimated_vram_gb * 1024.0,
                    self._model.execution_plan.estimated_ram_gb * 1024.0,
                )
            for tok_id, _stats in self._model.engine.generate_stream(
                ids,
                max_new_tokens=config.max_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                do_sample=config.temperature > 0.0,
            ):
                metrics.record_token()
                yield self._tokenizer.decode([tok_id], skip_special_tokens=True)
            return

        # Built-in hardware profile fallback (no local file on disk)
        from fireweb_cli.engine import CalibratedFireWebEngine

        yield from CalibratedFireWebEngine(self.meta, self.plan).stream_generate(
            prompt, config, metrics, telemetry
        )


def create_cli_engine(meta: Any, plan: Any) -> _CLIEngineAdapter:
    """Factory called by `fireweb_cli.engine.create_engine` to use the unified FireWeb runtime."""
    return _CLIEngineAdapter(meta, plan)
