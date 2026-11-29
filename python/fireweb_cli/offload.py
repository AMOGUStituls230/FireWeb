"""Smart weak-hardware VRAM/RAM offload planner and Rich/ASCII visualizer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .model_format import ModelMetadata
from .telemetry import HardwareSnapshot


class Residency(str, Enum):
    VRAM = "VRAM"       # Full layer in GPU VRAM
    HYBRID = "HYBRID"   # Attention/KV in VRAM, FFN/MoE experts streamed from RAM
    RAM = "RAM"         # Full layer in system RAM (zero-copy mmap + CPU SIMD)


@dataclass
class LayerAssignment:
    index: int
    residency: Residency
    vram_mib: float
    ram_mib: float


@dataclass
class OffloadPlan:
    model: ModelMetadata
    hardware: HardwareSnapshot
    context_length: int
    kv_quant: str
    vram_budget_mib: float
    vram_reserved_mib: float
    pinned_vram_mib: float
    kv_cache_mib: float
    weights_vram_mib: float
    weights_ram_mib: float
    layers: list[LayerAssignment]
    estimated_decode_tok_s: float
    estimated_prompt_tok_s: float
    warnings: list[str]

    @property
    def n_vram(self) -> int:
        return sum(1 for l in self.layers if l.residency == Residency.VRAM)

    @property
    def n_hybrid(self) -> int:
        return sum(1 for l in self.layers if l.residency == Residency.HYBRID)

    @property
    def n_ram(self) -> int:
        return sum(1 for l in self.layers if l.residency == Residency.RAM)

    @property
    def total_vram_mib(self) -> float:
        return self.pinned_vram_mib + self.kv_cache_mib + self.weights_vram_mib

    @property
    def total_ram_mib(self) -> float:
        return self.weights_ram_mib


def estimate_kv_cache_mib(meta: ModelMetadata, context_length: int, kv_quant: str = "Q8_0") -> float:
    """Compute exact KV-cache size in MiB for GQA/MHA models."""
    bytes_per_elem = {"F16": 2.0, "BF16": 2.0, "Q8_0": 1.0625, "Q4_0": 0.5625}.get(kv_quant.upper(), 1.0625)
    # 2 (K and V) * n_layers * n_kv_heads * head_dim * context_length * bytes_per_elem
    total_bytes = 2 * meta.n_layers * meta.n_kv_heads * meta.head_dim * context_length * bytes_per_elem
    return total_bytes / (1024 * 1024)


def plan_offload(
    meta: ModelMetadata,
    hw: HardwareSnapshot,
    context_length: int = 4096,
    kv_quant: str = "Q8_0",
    vram_limit_mib: Optional[float] = None,
    safety_headroom_mib: float = 384.0,
) -> OffloadPlan:
    """Compute an optimal VRAM/RAM split plan for weak hardware (e.g. 8GB RTX 3050 + 16GB RAM)."""
    warnings: list[str] = []
    if not hw.has_gpu or hw.vram_total_mib <= 0:
        usable_vram = 0.0
    else:
        available = vram_limit_mib if vram_limit_mib is not None else hw.vram_free_mib
        usable_vram = max(0.0, available - safety_headroom_mib)

    total_model_mib = meta.file_size_mib
    # Pinned embeddings + lm_head + CUDA/compute scratchpad (~12% of small models, capped at 550 MiB)
    pinned_vram = min(550.0, total_model_mib * 0.12) if usable_vram > 600 else 0.0
    kv_mib = estimate_kv_cache_mib(meta, context_length, kv_quant)

    if kv_mib > usable_vram * 0.45 and kv_quant.upper() == "F16":
        warnings.append("FP16 KV-cache is large for free VRAM; FireWeb recommends --kv-quant Q8_0 (saves ~47% VRAM).")

    # Reserve space for pinned + KV cache in VRAM first
    remaining_vram = max(0.0, usable_vram - pinned_vram - kv_mib)
    per_layer_mib = max(1.0, (total_model_mib - pinned_vram) / max(1, meta.n_layers))

    # For MoE models, attention + shared expert is ~22% of a layer; routed experts are ~78%
    hot_fraction = 0.24 if meta.is_moe else 0.35

    assignments: list[LayerAssignment] = []
    weights_vram = 0.0
    weights_ram = 0.0

    for idx in range(meta.n_layers):
        if remaining_vram >= per_layer_mib:
            assignments.append(LayerAssignment(idx, Residency.VRAM, per_layer_mib, 0.0))
            remaining_vram -= per_layer_mib
            weights_vram += per_layer_mib
        elif remaining_vram >= per_layer_mib * hot_fraction:
            hot = per_layer_mib * hot_fraction
            cold = per_layer_mib - hot
            assignments.append(LayerAssignment(idx, Residency.HYBRID, hot, cold))
            remaining_vram -= hot
            weights_vram += hot
            weights_ram += cold
        else:
            assignments.append(LayerAssignment(idx, Residency.RAM, 0.0, per_layer_mib))
            weights_ram += per_layer_mib

    # Bandwidth-based throughput estimate (RTX 3050 ~224 GB/s VRAM, DDR4/5 ~45 GB/s RAM, PCIe 4.0 x8 ~12 GB/s)
    active_ratio = (meta.n_active_experts / max(1, meta.n_experts)) if meta.is_moe else 1.0
    effective_vram_gb = (weights_vram * (0.35 + 0.65 * active_ratio)) / 1024.0
    effective_ram_gb = (weights_ram * (0.20 + 0.80 * active_ratio)) / 1024.0

    vram_time_s = effective_vram_gb / 180.0  # effective GPU mem bw
    ram_time_s = effective_ram_gb / 38.0    # effective CPU SIMD + mmap bw
    step_time_s = max(0.004, vram_time_s + ram_time_s + 0.002)
    est_decode = 1.0 / step_time_s
    est_prompt = est_decode * (6.5 if weights_vram > weights_ram else 3.2)

    if weights_ram > hw.ram_free_mib:
        warnings.append(
            f"Offloaded weights ({weights_ram:.0f} MiB) exceed currently free RAM ({hw.ram_free_mib:.0f} MiB); "
            "FireWeb will stream cold pages via zero-copy .fwb mmap."
        )

    return OffloadPlan(
        model=meta,
        hardware=hw,
        context_length=context_length,
        kv_quant=kv_quant,
        vram_budget_mib=usable_vram,
        vram_reserved_mib=safety_headroom_mib,
        pinned_vram_mib=pinned_vram,
        kv_cache_mib=kv_mib,
        weights_vram_mib=weights_vram,
        weights_ram_mib=weights_ram,
        layers=assignments,
        estimated_decode_tok_s=est_decode,
        estimated_prompt_tok_s=est_prompt,
        warnings=warnings,
    )


def render_offload_map(plan: OffloadPlan, console: Console) -> None:
    """Render a crisp visual layer-offload map and VRAM/RAM budget breakdown."""
    grid = Text()
    for i, layer in enumerate(plan.layers):
        if i > 0 and i % 32 == 0:
            grid.append("\n")
        if layer.residency == Residency.VRAM:
            grid.append("█", style="bold green")
        elif layer.residency == Residency.HYBRID:
            grid.append("▓", style="bold yellow")
        else:
            grid.append("░", style="bold cyan")

    legend = Text()
    legend.append("█ VRAM ", style="bold green")
    legend.append(f"({plan.n_vram})  ")
    legend.append("▓ HYBRID ", style="bold yellow")
    legend.append(f"({plan.n_hybrid})  ")
    legend.append("░ RAM/mmap ", style="bold cyan")
    legend.append(f"({plan.n_ram})")

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Metric", style="dim")
    table.add_column("Value", style="bold")
    table.add_row("GPU / Free VRAM", f"{plan.hardware.gpu_name} ({plan.hardware.vram_free_mib:.0f} / {plan.hardware.vram_total_mib:.0f} MiB free)")
    table.add_row("VRAM Allocation", f"{plan.total_vram_mib:.0f} MiB (Weights {plan.weights_vram_mib:.0f} + KV {plan.kv_cache_mib:.0f} + Pinned {plan.pinned_vram_mib:.0f})")
    table.add_row("RAM / mmap Offload", f"{plan.total_ram_mib:.0f} MiB ({plan.total_ram_mib / 1024:.2f} GiB)")
    table.add_row("KV Cache", f"{plan.kv_cache_mib:.1f} MiB @ {plan.kv_quant} (ctx={plan.context_length})")
    table.add_row("Est. Throughput", f"~{plan.estimated_decode_tok_s:.1f} tok/s decode | ~{plan.estimated_prompt_tok_s:.1f} tok/s prompt")

    body = Text()
    body.append_text(grid)
    body.append("\n\n")
    body.append_text(legend)

    console.print(Panel(body, title="[bold orange1]Layer Offload Map[/bold orange1]", border_style="orange1"))
    console.print(table)
    for w in plan.warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")
