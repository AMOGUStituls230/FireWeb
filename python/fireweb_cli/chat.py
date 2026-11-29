"""Interactive FireWeb chat REPL with live tok/s, VRAM/RAM telemetry, and slash commands."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .engine import EngineBackend, GenerationConfig
from .model_format import ModelMetadata
from .offload import OffloadPlan, render_offload_map
from .telemetry import TelemetrySession, TokenMetrics


@dataclass
class ChatTurn:
    role: str
    content: str
    tokens: int = 0
    tok_s: float = 0.0


@dataclass
class ChatSessionState:
    meta: ModelMetadata
    plan: OffloadPlan
    turns: list[ChatTurn] = field(default_factory=list)
    total_generated_tokens: int = 0
    last_metrics: Optional[TokenMetrics] = None

    @property
    def context_used_tokens(self) -> int:
        return sum(max(1, len(t.content.split()) + t.tokens) for t in self.turns)


def handle_slash_command(
    raw: str,
    state: ChatSessionState,
    telemetry: TelemetrySession,
    console: Console,
) -> tuple[bool, bool]:
    """Handle REPL slash commands. Returns (handled, should_exit)."""
    parts = raw.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit", "/q"):
        return True, True

    if cmd == "/help":
        table = Table(title="FireWeb Chat Commands", box=None)
        table.add_column("Command", style="bold orange1")
        table.add_column("Description")
        table.add_row("/stats", "Show live & peak VRAM/RAM, tok/s, and session tokens")
        table.add_row("/layers", "Render the VRAM / Hybrid / RAM layer-offload map")
        table.add_row("/kv", "Show KV-cache footprint, quantization, and context usage")
        table.add_row("/clear", "Clear chat history and reset KV cache")
        table.add_row("/export <file>", "Export chat transcript + telemetry to JSON or Markdown")
        table.add_row("/exit", "Exit interactive chat")
        console.print(table)
        return True, False

    if cmd == "/layers":
        render_offload_map(state.plan, console)
        return True, False

    if cmd == "/kv":
        used = state.context_used_tokens
        pct = (used / max(1, state.plan.context_length)) * 100.0
        console.print(
            Panel(
                f"KV Quant: [bold]{state.plan.kv_quant}[/bold]\n"
                f"KV Footprint: [bold]{state.plan.kv_cache_mib:.1f} MiB[/bold]\n"
                f"Context Used: [bold]{used} / {state.plan.context_length}[/bold] ({pct:.1f}%)",
                title="KV Cache Status",
                border_style="cyan",
            )
        )
        return True, False

    if cmd == "/stats":
        snap, peak_vram, peak_ram = telemetry.snapshot()
        last_tps = state.last_metrics.decode_tok_s if state.last_metrics else 0.0
        last_ttft = state.last_metrics.ttft_ms if state.last_metrics else 0.0
        console.print(
            Panel(
                f"Model: [bold]{state.meta.name}[/bold] ({state.meta.quantization})\n"
                f"Last Decode: [bold green]{last_tps:.1f} tok/s[/bold green] | TTFT: [bold]{last_ttft:.1f} ms[/bold]\n"
                f"Total Generated: [bold]{state.total_generated_tokens}[/bold] tokens\n"
                f"Peak VRAM: [bold]{peak_vram:.0f} / {snap.vram_total_mib:.0f} MiB[/bold]\n"
                f"Peak RAM: [bold]{peak_ram / 1024:.2f} / {snap.ram_total_mib / 1024:.2f} GiB[/bold]",
                title="Session Telemetry",
                border_style="green",
            )
        )
        return True, False

    if cmd == "/clear":
        state.turns.clear()
        state.total_generated_tokens = 0
        console.print("[green]✓ Conversation history and KV cache cleared.[/green]")
        return True, False

    if cmd == "/export":
        out_path = Path(arg) if arg else Path("fireweb_chat_export.json")
        payload = {
            "model": state.meta.name,
            "architecture": state.meta.architecture,
            "quantization": state.meta.quantization,
            "turns": [
                {"role": t.role, "content": t.content, "tokens": t.tokens, "tok_s": round(t.tok_s, 2)}
                for t in state.turns
            ],
        }
        if out_path.suffix.lower() == ".md":
            lines = [f"# FireWeb Chat Export ({state.meta.name})\n"]
            for t in state.turns:
                lines.append(f"## {t.role.capitalize()}\n{t.content}\n")
            out_path.write_text("\n".join(lines), encoding="utf-8")
        else:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[green]✓ Exported chat to {out_path}[/green]")
        return True, False

    console.print(f"[red]Unknown command: {cmd}. Type /help for available commands.[/red]")
    return True, False


def run_interactive_chat(
    engine: EngineBackend,
    meta: ModelMetadata,
    plan: OffloadPlan,
    config: GenerationConfig,
    console: Console,
    input_fn: Callable[[str], str] = input,
) -> None:
    """Run an interactive chat loop with live tok/s + VRAM/RAM telemetry."""
    state = ChatSessionState(meta=meta, plan=plan)
    console.print(
        Panel(
            f"[bold orange1]FireWeb Interactive Chat[/bold orange1] — [bold]{meta.name}[/bold]\n"
            f"Split: [green]{plan.n_vram} VRAM[/green] | [yellow]{plan.n_hybrid} Hybrid[/yellow] | [cyan]{plan.n_ram} RAM[/cyan]  "
            f"| KV: [bold]{plan.kv_quant}[/bold] ({plan.kv_cache_mib:.0f} MiB)\n"
            f"Type [bold]/help[/bold] for commands, [bold]/layers[/bold] for offload map, [bold]/exit[/bold] to quit.",
            border_style="orange1",
        )
    )

    with TelemetrySession(sample_interval_s=0.2) as telemetry:
        while True:
            try:
                user_text = input_fn("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Exiting FireWeb chat.[/dim]")
                break

            if not user_text:
                continue

            if user_text.startswith("/"):
                _, should_exit = handle_slash_command(user_text, state, telemetry, console)
                if should_exit:
                    break
                continue

            state.turns.append(ChatTurn(role="user", content=user_text))
            metrics = TokenMetrics()
            chunks: list[str] = []

            with Live(Text("Thinking...", style="dim"), console=console, refresh_per_second=15, transient=True) as live:
                for tok in engine.stream_generate(user_text, config, metrics, telemetry):
                    chunks.append(tok)
                    snap, peak_vram, peak_ram = telemetry.snapshot()
                    status = (
                        f"[bold orange1]FireWeb[/bold orange1] | "
                        f"[green]{metrics.live_tok_s:.1f} tok/s[/green] | "
                        f"VRAM peak {peak_vram:.0f}/{snap.vram_total_mib:.0f} MiB | "
                        f"RAM peak {peak_ram / 1024:.1f}/{snap.ram_total_mib / 1024:.1f} GiB"
                    )
                    live.update(Panel(Text("".join(chunks)), subtitle=status, border_style="dim"))

            reply = "".join(chunks).strip()
            console.print(f"[bold orange1]Assistant >[/bold orange1] {reply}")
            snap, peak_vram, peak_ram = telemetry.snapshot()
            console.print(
                f"[dim]↳ {metrics.generated_tokens} tok @ {metrics.decode_tok_s:.1f} tok/s "
                f"(TTFT {metrics.ttft_ms:.0f} ms) | Peak VRAM {peak_vram:.0f} MiB | Peak RAM {peak_ram / 1024:.2f} GiB[/dim]"
            )
            state.turns.append(
                ChatTurn(role="assistant", content=reply, tokens=metrics.generated_tokens, tok_s=metrics.decode_tok_s)
            )
            state.total_generated_tokens += metrics.generated_tokens
            state.last_metrics = metrics
