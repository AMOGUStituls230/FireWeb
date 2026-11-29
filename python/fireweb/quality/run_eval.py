"""CLI runner for FireWeb Output Quality, Coherence & GGUF-vs-FWB Parity Suite."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from backends import (
    FireWebBackend,
    InferenceBackend,
    LlamaServerManager,
    MockBackend,
    OpenAICompatBackend,
)
from fwb_parity import verify_fwb_parity
from metrics import GradeResult, grade_response, summarize_results
from prompts import EVAL_PROMPTS


def evaluate_backend(backend: InferenceBackend, limit: int | None = None) -> tuple[list[GradeResult], dict[str, Any]]:
    prompts = EVAL_PROMPTS[:limit] if limit else EVAL_PROMPTS
    results: list[GradeResult] = []
    for p in prompts:
        res = backend.generate(p)
        if res.error:
            gr = GradeResult(
                prompt_id=p.id,
                category=p.category,
                language=p.language,
                passed=False,
                score=0.0,
                degeneration_flags=[f"backend_error:{res.error[:80]}"],
                details=res.error[:200],
            )
        else:
            gr = grade_response(p, res.text, res.elapsed_s, res.tokens_generated, res.tok_per_s)
        results.append(gr)
    return results, summarize_results(results)


def print_report(console: Console, model_label: str, results: list[GradeResult], summary: dict[str, Any]) -> None:
    table = Table(title=f"Quality Evaluation: {model_label}")
    table.add_column("ID", style="cyan")
    table.add_column("Category")
    table.add_column("Lang", justify="center")
    table.add_column("Pass", justify="center")
    table.add_column("Score", justify="right")
    table.add_column("tok/s", justify="right")
    table.add_column("Flags / Details")

    for r in results:
        status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        flags = ", ".join(r.degeneration_flags) if r.degeneration_flags else r.details[:55]
        table.add_row(
            r.prompt_id,
            r.category,
            r.language,
            status,
            f"{r.score*100:.0f}%",
            f"{r.tok_per_s:.1f}",
            flags,
        )
    console.print(table)
    console.print(
        f"\n[bold]Overall Score:[/bold] {summary['overall_score']}/100 | "
        f"[bold]Pass Rate:[/bold] {summary['passed']}/{summary['total']} ({summary['pass_rate']}%) | "
        f"[bold]Degeneration:[/bold] {summary['degeneration_rate']}% | "
        f"[bold]Avg Speed:[/bold] {summary['avg_tok_per_s']} tok/s"
    )
    console.print(f"[bold]Verdict:[/bold] {summary['verdict']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="FireWeb Quality & Coherence Evaluator")
    parser.add_argument("--gguf", type=str, help="Path to GGUF file (launches llama-server)")
    parser.add_argument("--fwb", type=str, help="Path to .fwb file (uses FireWebBackend)")
    parser.add_argument("--server-url", type=str, help="Existing OpenAI-compatible server URL")
    parser.add_argument("--model-name", type=str, default="local-model", help="Model label")
    parser.add_argument("--mock", choices=["perfect", "degraded", "empty"], help="Use mock backend")
    parser.add_argument("--ngl", type=int, default=99, help="GPU layers for llama-server")
    parser.add_argument("--ctx", type=int, default=2048, help="Context size for llama-server")
    parser.add_argument("--no-think", action="store_true", help="Disable thinking mode via chat_template_kwargs")
    parser.add_argument("--min-max-tokens", type=int, default=0, help="Floor for max_tokens per prompt")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of prompts")
    parser.add_argument("--compare-fwb", type=str, help="Verify .fwb parity against --gguf")
    parser.add_argument("--output-json", type=str, help="Write full JSON results to path")
    args = parser.parse_args()

    console = Console()
    prompts = EVAL_PROMPTS[: args.limit] if args.limit else EVAL_PROMPTS

    if args.mock:
        backend: InferenceBackend = MockBackend(args.mock)
        results, summary = evaluate_backend(backend, args.limit)
        print_report(console, backend.name, results, summary)
        if args.output_json:
            Path(args.output_json).write_text(
                json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return

    if args.server_url:
        backend = OpenAICompatBackend(args.server_url, args.model_name)
        results, summary = evaluate_backend(backend, args.limit)
        print_report(console, args.model_name, results, summary)
        if args.output_json:
            Path(args.output_json).write_text(
                json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return

    if args.gguf and args.compare_fwb:
        with LlamaServerManager(args.gguf, n_gpu_layers=args.ngl, ctx_size=args.ctx) as srv:
            ref = OpenAICompatBackend(srv.base_url, Path(args.gguf).name)
            cand = FireWebBackend(args.compare_fwb)
            parity = verify_fwb_parity(ref, cand, prompts=prompts)
            console.print(f"Parity Passed: {parity.passed} | Delta: {parity.overall_score_delta} | Sim: {parity.mean_token_similarity}")
            if args.output_json:
                Path(args.output_json).write_text(json.dumps(asdict(parity), indent=2, ensure_ascii=False), encoding="utf-8")
        return

    if args.gguf:
        with LlamaServerManager(args.gguf, n_gpu_layers=args.ngl, ctx_size=args.ctx) as srv:
            backend = OpenAICompatBackend(
                srv.base_url,
                Path(args.gguf).name,
                disable_thinking=args.no_think,
                min_max_tokens=args.min_max_tokens,
            )
            results, summary = evaluate_backend(backend, args.limit)
            print_report(console, Path(args.gguf).name, results, summary)
            if args.output_json:
                Path(args.output_json).write_text(
                    json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        return

    if args.fwb:
        backend = FireWebBackend(args.fwb)
        results, summary = evaluate_backend(backend, args.limit)
        print_report(console, Path(args.fwb).name, results, summary)
        if args.output_json:
            Path(args.output_json).write_text(
                json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
