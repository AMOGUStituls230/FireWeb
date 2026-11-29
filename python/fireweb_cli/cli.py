"""FireWeb CLI: `fireweb convert`, `fireweb run`, `fireweb bench`, `fireweb info`."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn
from rich.table import Table
from rich.text import Text

from .chat import run_interactive_chat
from .engine import GenerationConfig, create_engine
from .model_format import ModelMetadata, convert_gguf_to_fwb, inspect_model
from .offload import plan_offload, render_offload_map
from .telemetry import TelemetrySession, TokenMetrics, capture_hardware_snapshot

app = typer.Typer(
    name="fireweb",
    help="FireWeb CLI — Effortless 4/6/8/16-bit LLM inference & telemetry on weak hardware.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def _resolve_model_with_optional_convert(model: str, auto_convert: bool) -> ModelMetadata:
    meta = inspect_model(model)
    if meta.format == "gguf" and auto_convert:
        fwb_path = Path(meta.path).with_suffix(".fwb")
        if not fwb_path.exists():
            console.print(f"[cyan]Auto-converting {meta.path} -> {fwb_path} via FireWebMaster...[/cyan]")
            convert_gguf_to_fwb(meta.path, str(fwb_path))
        return inspect_model(str(fwb_path))
    return meta


def _run_rust_engine(
    meta: ModelMetadata,
    prompt: Optional[str],
    max_tokens: int,
    console: Console,
    rep_penalty: float = 1.0,
    no_repeat_ngram: int = 0,
    ctx: int = 4096,
) -> None:
    """Greedy decode via the native `kern-rust-cuda` runtime.

    Single-shot for `-p/--prompt`; otherwise a persistent `serve` session
    backs an interactive chat REPL (model loaded once, per-turn REQ lines).
    """
    from fireweb.rust_backend import RustEngineSession, find_rust_cuda_exe, generate_rust
    from fireweb.tokenizer import FireWebTokenizer

    if find_rust_cuda_exe() is None:
        console.print(
            "[red]kern-rust-cuda binary not found.[/red] Build it with "
            "`cargo build --release -p kern-rust-cuda` or set FIREWEB_RUST_CUDA."
        )
        raise typer.Exit(code=1)
    model_path = Path(meta.path)
    if model_path.suffix.lower() != ".fwb":
        console.print(f"[red]--engine rust requires a .fwb model, got {model_path}[/red]")
        raise typer.Exit(code=1)

    tokenizer = FireWebTokenizer.from_pretrained(model_path)

    def _render_ids(history: list[dict[str, str]]) -> list[int]:
        try:
            return tokenizer.apply_chat_template(
                history,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in history)
            return tokenizer.encode(text)

    if prompt is not None:
        ids = _render_ids([{"role": "user", "content": prompt}])
        console.print(
            f"[dim]Rust engine: {len(ids)} prompt tokens, greedy, max {max_tokens}"
            + (f", rep_penalty={rep_penalty}" if rep_penalty != 1.0 else "")
            + (f", no_repeat_ngram={no_repeat_ngram}" if no_repeat_ngram else "")
            + "[/dim]"
        )
        t0 = time.perf_counter()
        gen_ids, raw = generate_rust(
            model_path, ids, max_tokens,
            rep_penalty=rep_penalty, no_repeat_ngram=no_repeat_ngram,
        )
        dt = time.perf_counter() - t0
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        console.print(text)
        m = re.search(r"([0-9.]+) tok/s", raw)
        rate = m.group(1) if m else f"{len(gen_ids) / max(dt, 1e-6):.1f}"
        console.print(f"\n[dim]Rust decode: {len(gen_ids)} tok @ {rate} tok/s ({dt:.2f}s wall incl. weight load)[/dim]")
        return

    # Interactive chat over a persistent serve session (no per-turn reload).
    max_seq = max(int(ctx), max_tokens + 1024)
    console.print(
        f"[dim]Starting Rust serve session for {meta.name} (greedy, ctx {max_seq}, "
        f"max {max_tokens}/turn)...[/dim]"
    )
    try:
        with RustEngineSession(model_path, max_seq=max_seq) as session:
            console.print(
                Panel(
                    f"[bold orange1]FireWeb Interactive Chat (Rust engine)[/bold orange1] — [bold]{meta.name}[/bold]\n"
                    "Persistent CUDA session: model loaded once, each turn is a REQ.\n"
                    "Type [bold]/help[/bold] for commands, [bold]/exit[/bold] to quit.",
                    border_style="orange1",
                )
            )
            history: list[dict[str, str]] = []
            while True:
                try:
                    user_text = input("\nYou > ").strip()
                except (EOFError, KeyboardInterrupt):
                    console.print("\n[dim]Exiting FireWeb chat.[/dim]")
                    break
                if not user_text:
                    continue
                if user_text.startswith("/"):
                    cmd = user_text.split(maxsplit=1)[0].lower()
                    if cmd in ("/exit", "/quit", "/q"):
                        break
                    if cmd == "/help":
                        console.print(
                            "[bold]/exit[/bold] quit | [bold]/clear[/bold] reset history | "
                            "[bold]/stats[/bold] session tokens | [bold]/ping[/bold] check session"
                        )
                    elif cmd == "/clear":
                        history.clear()
                        console.print("[green]✓ Conversation history cleared.[/green]")
                    elif cmd == "/ping":
                        console.print(
                            "[green]session alive[/green]" if session.ping() else "[red]session dead[/red]"
                        )
                    elif cmd == "/stats":
                        console.print(f"[dim]Turns: {len(history) // 2} | generated so far this session[/dim]")
                    else:
                        console.print(f"[red]Unknown command: {cmd}. Type /help.[/red]")
                    continue

                history.append({"role": "user", "content": user_text})
                ids = _render_ids(history)
                console.print(f"[dim]Rust engine: {len(ids)} prompt tokens, greedy, max {max_tokens}[/dim]")
                t0 = time.perf_counter()
                try:
                    gen_ids = session.generate(
                        ids, max_tokens,
                        rep_penalty=rep_penalty, no_repeat_ngram=no_repeat_ngram,
                    )
                except RuntimeError as e:
                    console.print(f"[red]Rust engine error: {e}[/red]")
                    history.pop()
                    continue
                dt = time.perf_counter() - t0
                reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                console.print(f"[bold orange1]Assistant >[/bold orange1] {reply}")
                rate = len(gen_ids) / max(dt, 1e-6)
                console.print(f"[dim]-> {len(gen_ids)} tok @ {rate:.1f} tok/s ({dt:.2f}s)[/dim]")
                history.append({"role": "assistant", "content": reply})
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)


@app.command()
def info(
    model: str = typer.Argument(..., help="Path to .fwb/.gguf file or built-in profile (e.g. ling-3.0-tiny, qwen3-4b, qwen3-27b)"),
    ctx: int = typer.Option(4096, "--ctx", help="Target context length for KV-cache planning"),
    kv_quant: str = typer.Option("Q8_0", "--kv-quant", help="KV-cache quantization: F16, Q8_0, Q4_0"),
    vram_limit: Optional[float] = typer.Option(None, "--vram-limit", help="Override free VRAM budget (MiB)"),
    json_out: bool = typer.Option(False, "--json", help="Output machine-readable JSON"),
) -> None:
    """Inspect a .fwb/.gguf model and plan optimal VRAM/RAM layer offload for this machine."""
    meta = inspect_model(model)
    hw = capture_hardware_snapshot()
    plan = plan_offload(meta, hw, context_length=ctx, kv_quant=kv_quant, vram_limit_mib=vram_limit)

    if json_out:
        payload = {
            "model": {
                "name": meta.name,
                "format": meta.format,
                "architecture": meta.architecture,
                "file_size_mib": round(meta.file_size_mib, 2),
                "n_layers": meta.n_layers,
                "hidden_size": meta.hidden_size,
                "n_heads": meta.n_heads,
                "n_kv_heads": meta.n_kv_heads,
                "quantization": meta.quantization,
                "is_moe": meta.is_moe,
                "n_experts": meta.n_experts,
                "n_active_experts": meta.n_active_experts,
            },
            "hardware": {
                "gpu_name": hw.gpu_name,
                "vram_total_mib": hw.vram_total_mib,
                "vram_free_mib": hw.vram_free_mib,
                "ram_total_mib": round(hw.ram_total_mib, 1),
                "ram_free_mib": round(hw.ram_free_mib, 1),
                "cpu_cores": hw.cpu_cores,
            },
            "offload_plan": {
                "vram_layers": plan.n_vram,
                "hybrid_layers": plan.n_hybrid,
                "ram_layers": plan.n_ram,
                "total_vram_mib": round(plan.total_vram_mib, 1),
                "total_ram_mib": round(plan.total_ram_mib, 1),
                "kv_cache_mib": round(plan.kv_cache_mib, 1),
                "estimated_decode_tok_s": round(plan.estimated_decode_tok_s, 1),
                "estimated_prompt_tok_s": round(plan.estimated_prompt_tok_s, 1),
            },
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    table = Table(title=f"Model Inspection: {meta.name}", border_style="orange1")
    table.add_column("Property", style="dim")
    table.add_column("Value", style="bold")
    table.add_row("Format / Path", f"{meta.format.upper()} ({meta.path})")
    table.add_row("Architecture", f"{meta.architecture}" + (f" (MoE {meta.n_active_experts}/{meta.n_experts} experts)" if meta.is_moe else " (Dense)"))
    table.add_row("Size / Quant", f"{meta.file_size_gib:.2f} GiB ({meta.file_size_mib:.0f} MiB) | {meta.quantization}")
    table.add_row("Dimensions", f"{meta.n_layers} layers | hidden={meta.hidden_size} | heads={meta.n_heads} (KV={meta.n_kv_heads})")
    table.add_row("Vocab / Max Ctx", f"{meta.vocab_size:,} tokens | {meta.context_length:,} ctx")
    console.print(table)
    render_offload_map(plan, console)


@app.command()
def convert(
    source: str = typer.Argument(..., help="Input .gguf model path"),
    output: Optional[str] = typer.Argument(None, help="Output .fwb path (defaults to <source>.fwb)"),
    align: int = typer.Option(64, "--align", help="Tensor byte alignment for zero-copy mmap"),
) -> None:
    """Convert a .gguf model into a 64-byte aligned zero-copy .fwb file via FireWebMaster."""
    src_path = Path(source)
    if not src_path.exists():
        console.print(f"[red]Error: source file not found: {source}[/red]")
        raise typer.Exit(code=1)

    total_bytes = src_path.stat().st_size
    progress = Progress(
        TextColumn("[bold orange1]FireWebMaster[/bold orange1]"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    with progress:
        task = progress.add_task("Converting", total=total_bytes)
        result = convert_gguf_to_fwb(
            source,
            output,
            alignment=align,
            progress_cb=lambda done, _tot: progress.update(task, completed=done),
        )
        progress.update(task, completed=total_bytes)

    console.print(
        Panel(
            f"[bold green]✓ Conversion Complete[/bold green]\n"
            f"Source: {result.source_path} ({result.source_bytes / (1024**2):.2f} MiB)\n"
            f"Output: {result.output_path} ({result.output_bytes / (1024**2):.2f} MiB)\n"
            f"Quantization preserved: [bold]{result.quantization}[/bold] | Alignment: {result.alignment}B | Tensors: {result.tensor_count}\n"
            f"Elapsed: {result.elapsed_s:.2f}s ({result.throughput_mbs:.1f} MB/s)",
            border_style="green",
        )
    )


@app.command()
def run(
    model: str = typer.Argument(..., help="Path to .fwb/.gguf file or built-in profile"),
    prompt: Optional[str] = typer.Option(None, "-p", "--prompt", help="Single-shot prompt (omit for interactive chat)"),
    ctx: int = typer.Option(4096, "--ctx", help="Context length"),
    kv_quant: str = typer.Option("Q8_0", "--kv-quant", help="KV-cache quantization (F16, Q8_0, Q4_0)"),
    vram_limit: Optional[float] = typer.Option(None, "--vram-limit", help="Override VRAM budget (MiB)"),
    max_tokens: int = typer.Option(128, "--max-tokens", help="Maximum tokens to generate"),
    temp: float = typer.Option(0.7, "--temp", help="Sampling temperature"),
    auto_convert: bool = typer.Option(False, "--auto-convert", help="Auto-convert .gguf to .fwb before running"),
    engine: str = typer.Option("auto", "--engine", help="Inference engine: auto|torch|rust (rust = native kern-rust-cuda, greedy)"),
    rep_penalty: float = typer.Option(1.0, "--rep-penalty", help="Repetition penalty (>1 reduces repeats; rust engine)"),
    no_repeat_ngram: int = typer.Option(0, "--no-repeat-ngram", help="Ban tokens completing seen n-grams (rust engine)"),
    instant: bool = typer.Option(False, "--instant", hidden=True, help="Skip pacing delays for fast automated tests"),
) -> None:
    """Run inference or interactive chat with live tok/s, peak VRAM/RAM, and offload telemetry."""
    meta = _resolve_model_with_optional_convert(model, auto_convert)

    if engine == "rust":
        _run_rust_engine(meta, prompt, max_tokens, console, rep_penalty, no_repeat_ngram, ctx=ctx)
        return

    hw = capture_hardware_snapshot()
    plan = plan_offload(meta, hw, context_length=ctx, kv_quant=kv_quant, vram_limit_mib=vram_limit)
    engine = create_engine(meta, plan)
    gen_cfg = GenerationConfig(max_tokens=max_tokens, temperature=temp, instant=instant)

    if prompt is None:
        run_interactive_chat(engine, meta, plan, gen_cfg, console)
        return

    metrics = TokenMetrics()
    chunks: list[str] = []
    with TelemetrySession(sample_interval_s=0.15) as telemetry:
        with Live(Text("Loading...", style="dim"), console=console, refresh_per_second=15, transient=True) as live:
            for tok in engine.stream_generate(prompt, gen_cfg, metrics, telemetry):
                chunks.append(tok)
                snap, peak_vram, peak_ram = telemetry.snapshot()
                live.update(
                    Panel(
                        Text("".join(chunks)),
                        title=f"[bold orange1]{meta.name}[/bold orange1]",
                        subtitle=f"[green]{metrics.live_tok_s:.1f} tok/s[/green] | VRAM {peak_vram:.0f} MiB | RAM {peak_ram / 1024:.2f} GiB",
                        border_style="orange1",
                    )
                )
        snap, peak_vram, peak_ram = telemetry.snapshot()

    console.print("".join(chunks).strip())
    console.print(
        f"\n[dim]Telemetry: {metrics.generated_tokens} tok @ {metrics.decode_tok_s:.1f} tok/s | "
        f"Prompt {metrics.prompt_tok_s:.1f} tok/s | TTFT {metrics.ttft_ms:.1f} ms | "
        f"Peak VRAM {peak_vram:.0f}/{snap.vram_total_mib:.0f} MiB | Peak RAM {peak_ram / 1024:.2f} GiB[/dim]"
    )


@app.command()
def bench(
    model: str = typer.Argument(..., help="Path to .fwb/.gguf file or built-in profile"),
    ctx: int = typer.Option(2048, "--ctx", help="Context length"),
    gen_tokens: int = typer.Option(64, "--gen-tokens", help="Tokens generated per run"),
    runs: int = typer.Option(3, "--runs", help="Number of benchmark iterations"),
    kv_quant: str = typer.Option("Q8_0", "--kv-quant", help="KV-cache quantization"),
    vram_limit: Optional[float] = typer.Option(None, "--vram-limit", help="Override VRAM budget (MiB)"),
    json_out: Optional[str] = typer.Option(None, "--json-out", help="Write benchmark report to JSON file"),
    instant: bool = typer.Option(False, "--instant", hidden=True, help="Skip pacing delays for fast tests"),
) -> None:
    """Benchmark prompt eval, decode tok/s, TTFT, and peak VRAM/RAM across multiple runs."""
    meta = inspect_model(model)
    hw = capture_hardware_snapshot()
    plan = plan_offload(meta, hw, context_length=ctx, kv_quant=kv_quant, vram_limit_mib=vram_limit)
    engine = create_engine(meta, plan)
    gen_cfg = GenerationConfig(max_tokens=gen_tokens, instant=instant)

    prompt = "Explain how zero-copy mmap and hybrid VRAM/RAM layer offloading enable large LLMs on 8GB GPUs."
    results: list[dict[str, float]] = []

    with TelemetrySession(sample_interval_s=0.1) as telemetry:
        for i in range(runs):
            metrics = TokenMetrics()
            t0 = time.perf_counter()
            for _ in engine.stream_generate(prompt, gen_cfg, metrics, telemetry):
                pass
            elapsed = time.perf_counter() - t0
            results.append(
                {
                    "run": float(i + 1),
                    "tokens": float(metrics.generated_tokens),
                    "ttft_ms": metrics.ttft_ms,
                    "prompt_tok_s": metrics.prompt_tok_s,
                    "decode_tok_s": metrics.decode_tok_s,
                    "elapsed_s": elapsed,
                }
            )
        snap, peak_vram, peak_ram = telemetry.snapshot()

    avg_decode = sum(r["decode_tok_s"] for r in results) / max(1, len(results))
    avg_prompt = sum(r["prompt_tok_s"] for r in results) / max(1, len(results))
    avg_ttft = sum(r["ttft_ms"] for r in results) / max(1, len(results))

    table = Table(title=f"FireWeb Benchmark — {meta.name} ({meta.quantization})", border_style="orange1")
    table.add_column("Run", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("TTFT (ms)", justify="right")
    table.add_column("Prompt tok/s", justify="right")
    table.add_column("Decode tok/s", justify="right", style="bold green")
    for r in results:
        table.add_row(
            f"{int(r['run'])}",
            f"{int(r['tokens'])}",
            f"{r['ttft_ms']:.1f}",
            f"{r['prompt_tok_s']:.1f}",
            f"{r['decode_tok_s']:.1f}",
        )
    table.add_section()
    table.add_row("AVG", f"{gen_tokens}", f"{avg_ttft:.1f}", f"{avg_prompt:.1f}", f"{avg_decode:.1f}")
    console.print(table)
    console.print(
        f"[bold]Peak VRAM:[/bold] {peak_vram:.0f} / {snap.vram_total_mib:.0f} MiB | "
        f"[bold]Peak RAM:[/bold] {peak_ram / 1024:.2f} / {snap.ram_total_mib / 1024:.2f} GiB | "
        f"[bold]Offload:[/bold] {plan.n_vram}V / {plan.n_hybrid}H / {plan.n_ram}R"
    )

    if json_out:
        report = {
            "model": meta.name,
            "quantization": meta.quantization,
            "hardware": hw.gpu_name,
            "avg_decode_tok_s": round(avg_decode, 2),
            "avg_prompt_tok_s": round(avg_prompt, 2),
            "avg_ttft_ms": round(avg_ttft, 2),
            "peak_vram_mib": round(peak_vram, 1),
            "peak_ram_mib": round(peak_ram, 1),
            "runs": results,
        }
        Path(json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"[green]✓ Saved benchmark report to {json_out}[/green]")
