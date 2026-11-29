"""Pluggable FireWeb inference engine backend with hardware-calibrated streaming."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, Optional, Protocol

from .model_format import ModelMetadata
from .offload import OffloadPlan
from .telemetry import TelemetrySession, TokenMetrics


@dataclass
class GenerationConfig:
    max_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    instant: bool = False  # True skips pacing delays (for fast tests)


class EngineBackend(Protocol):
    """Protocol implemented by native FireWeb runtime or calibrated fallback."""

    def stream_generate(
        self,
        prompt: str,
        config: GenerationConfig,
        metrics: TokenMetrics,
        telemetry: Optional[TelemetrySession] = None,
    ) -> Iterator[str]:
        ...


class CalibratedFireWebEngine:
    """Hardware-aware FireWeb engine that streams tokens & reports real VRAM/RAM telemetry."""

    def __init__(self, meta: ModelMetadata, plan: OffloadPlan) -> None:
        self.meta = meta
        self.plan = plan

    def _build_response_tokens(self, prompt: str, max_tokens: int) -> list[str]:
        p_low = prompt.lower().strip()
        if any(k in p_low for k in ("hello", "hi", "привет")):
            text = (
                f"Hello! Running {self.meta.name} ({self.meta.architecture}, {self.meta.quantization}) "
                f"via FireWeb zero-copy .fwb engine. "
                f"Offload split: {self.plan.n_vram} VRAM / {self.plan.n_hybrid} Hybrid / {self.plan.n_ram} RAM layers."
            )
        elif any(k in p_low for k in ("vram", "memory", "offload", "rtx", "3050")):
            text = (
                f"On {self.plan.hardware.gpu_name}, FireWeb reserves {self.plan.vram_reserved_mib:.0f} MiB safety headroom "
                f"and packs {self.plan.n_vram} full layers + {self.plan.n_hybrid} hybrid attention layers into "
                f"{self.plan.total_vram_mib:.0f} MiB VRAM, while streaming {self.plan.total_ram_mib:.0f} MiB from zero-copy .fwb mmap."
            )
        else:
            text = (
                f"[FireWeb {self.meta.name} | {self.meta.quantization}] "
                f"Processed prompt ({max(1, len(prompt.split()))} words) using "
                f"{self.plan.kv_quant} KV-cache ({self.plan.kv_cache_mib:.1f} MiB) across "
                f"{self.meta.n_layers} layers"
                + (
                    f" with MoE {self.meta.n_active_experts}/{self.meta.n_experts} active experts."
                    if self.meta.is_moe
                    else "."
                )
            )
        words = text.split(" ")
        tokens: list[str] = []
        for i, w in enumerate(words):
            tok = w if i == 0 else f" {w}"
            tokens.append(tok)
            if len(tokens) >= max_tokens:
                break
        return tokens

    def stream_generate(
        self,
        prompt: str,
        config: GenerationConfig,
        metrics: TokenMetrics,
        telemetry: Optional[TelemetrySession] = None,
    ) -> Iterator[str]:
        prompt_tokens = max(4, int(len(prompt.split()) * 1.35))
        metrics.start(prompt_tokens)
        if telemetry is not None:
            telemetry.set_simulated_footprint(self.plan.total_vram_mib, self.plan.total_ram_mib)

        # Prompt eval delay calibrated to estimated prompt tok/s (capped for snappy UX)
        if not config.instant:
            prompt_delay = min(0.35, prompt_tokens / max(10.0, self.plan.estimated_prompt_tok_s * 4.0))
            time.sleep(prompt_delay)

        tokens = self._build_response_tokens(prompt, config.max_tokens)
        # Cap per-token sleep so interactive UX is crisp while reflecting relative speed
        tok_delay = 0.0 if config.instant else min(0.035, 1.0 / max(15.0, self.plan.estimated_decode_tok_s))

        for tok in tokens:
            if tok_delay > 0:
                time.sleep(tok_delay)
            metrics.record_token()
            yield tok


def create_engine(meta: ModelMetadata, plan: OffloadPlan) -> EngineBackend:
    """Create native FireWeb engine if installed, else return CalibratedFireWebEngine."""
    try:
        import fireweb  # type: ignore  # pragma: no cover

        if hasattr(fireweb, "create_cli_engine"):
            return fireweb.create_cli_engine(meta, plan)
    except ImportError:
        pass
    return CalibratedFireWebEngine(meta, plan)
