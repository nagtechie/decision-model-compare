from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .metrics import compute_provider_metrics
from .models import CaseResult, NormalizedAnswer, QuestionSpec, TestCase, load_dataset
from .providers import (
    DecisionProvider,
    GeminiDecisionProvider,
    MockDecisionProvider,
    OpenAIDecisionProvider,
)
from .report import write_html_report

DEFAULT_DATASET = Path("datasets/sample_cases.json")


def _format_answer(q: QuestionSpec, ans: NormalizedAnswer | None, err: str | None) -> str:
    if err:
        return f"[red]ERR: {err[:32]}[/red]"
    if ans is None:
        return "[dim]—[/dim]"
    if ans.refused:
        return "[yellow]REFUSED[/yellow]"

    if q.type == "boolean":
        label = "true" if ans.value else "false"
        prob_str = f"p={ans.probability:.2f}" if ans.probability is not None else ""
        matched = isinstance(q.expected, bool) and ans.value is q.expected
        color = "green" if matched else "red"
        return f"[{color}]{label}[/{color}] ({prob_str})"
    if q.type == "choice":
        matched = isinstance(q.expected, str) and ans.value == q.expected
        color = "green" if matched else "red"
        return f"[{color}]{ans.value}[/{color}] ({ans.confidence:.2f})"
    if q.type == "score":
        val = float(ans.value) if isinstance(ans.value, (int, float)) else 0.0
        matched = isinstance(q.expected, (int, float)) and abs(val - float(q.expected)) <= 0.5
        color = "green" if matched else "yellow"
        return f"[{color}]{val:.2f}[/{color}] (c={ans.confidence:.2f})"
    return str(ans.value)


def _answers_agree(q: QuestionSpec, a: NormalizedAnswer | None, b: NormalizedAnswer | None) -> str:
    if a is None or b is None or a.refused or b.refused:
        return "[dim]n/a[/dim]"
    if q.type in ("boolean", "choice"):
        return "[green]agree[/green]" if a.value == b.value else "[red]diff[/red]"
    if q.type == "score" and isinstance(a.value, (int, float)) and isinstance(b.value, (int, float)):
        diff = abs(float(a.value) - float(b.value))
        if diff <= 0.5:
            return f"[green]Δ{diff:.2f}[/green]"
        return f"[yellow]Δ{diff:.2f}[/yellow]"
    return "[dim]n/a[/dim]"


def _pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _num(val: float | None, digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decision-model-compare",
        description="Compare Gemini Decisions API (gemini-decision-2) vs OpenAI Decisions API (gpt-6-luna).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to JSON dataset of text or image test cases (default: datasets/sample_cases.json).",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=["gemini", "openai"],
        default=None,
        help="Providers to run (default: auto-detect from GEMINI_API_KEY / OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--gemini-model",
        default=None,
        help="Gemini Decisions model ID (default: GEMINI_DECISION_MODEL env or gemini-decision-2).",
    )
    parser.add_argument(
        "--openai-model",
        default=None,
        help="OpenAI Decisions model ID (default: OPENAI_DECISION_MODEL env or gpt-6-luna).",
    )
    parser.add_argument(
        "--image-resolution",
        choices=["low", "medium", "high", "ultra_high"],
        default=None,
        help="Optional Gemini image media resolution.",
    )
    parser.add_argument(
        "--image-detail",
        choices=["low", "high", "auto", "original"],
        default=None,
        help="Optional OpenAI input_image detail level.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="Optional subset of case IDs to run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic offline mocks for both providers (no API keys required).",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional path to save full JSON benchmark report (e.g. results/latest.json).",
    )
    parser.add_argument(
        "--html",
        type=Path,
        default=None,
        help="Optional path to save a self-contained visual HTML report (e.g. results/report.html).",
    )
    return parser


def _resolve_providers(
    args: argparse.Namespace,
    console: Console,
) -> list[DecisionProvider]:
    gemini_model = args.gemini_model or os.getenv("GEMINI_DECISION_MODEL", "gemini-decision-2")
    openai_model = args.openai_model or os.getenv("OPENAI_DECISION_MODEL", "gpt-6-luna")

    if args.dry_run:
        requested = args.providers or ["gemini", "openai"]
        out: list[DecisionProvider] = []
        for p in requested:
            model = gemini_model if p == "gemini" else openai_model
            out.append(MockDecisionProvider(name=p, model=model))
        return out

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    requested = args.providers
    providers: list[DecisionProvider] = []

    if requested is None:
        if gemini_key:
            providers.append(
                GeminiDecisionProvider(
                    api_key=gemini_key,
                    model=gemini_model,
                    image_resolution=args.image_resolution,
                )
            )
        if openai_key:
            providers.append(
                OpenAIDecisionProvider(
                    api_key=openai_key,
                    model=openai_model,
                    image_detail=args.image_detail,
                )
            )
    else:
        for p in requested:
            if p == "gemini":
                if not gemini_key:
                    raise SystemExit("Missing GEMINI_API_KEY in environment or .env file.")
                providers.append(
                    GeminiDecisionProvider(
                        api_key=gemini_key,
                        model=gemini_model,
                        image_resolution=args.image_resolution,
                    )
                )
            elif p == "openai":
                if not openai_key:
                    raise SystemExit("Missing OPENAI_API_KEY in environment or .env file.")
                providers.append(
                    OpenAIDecisionProvider(
                        api_key=openai_key,
                        model=openai_model,
                        image_detail=args.image_detail,
                    )
                )

    if not providers:
        console.print(
            Panel.fit(
                "[bold yellow]No API keys detected.[/bold yellow]\n\n"
                "1. Copy [cyan].env.example[/cyan] to [cyan].env[/cyan] and add "
                "[green]GEMINI_API_KEY[/green] and/or [green]OPENAI_API_KEY[/green].\n"
                "   • Gemini key (free tier): https://aistudio.google.com/apikey\n"
                "   • OpenAI key: https://platform.openai.com/api-keys\n\n"
                "2. Or test the harness offline right now:\n"
                "   [bold]uv run decision-model-compare --dry-run[/bold]",
                title="Setup Required",
            )
        )
    return providers


def run_benchmark(
    cases: list[TestCase],
    providers: list[DecisionProvider],
    console: Console,
    save_path: Path | None = None,
    html_path: Path | None = None,
) -> dict[str, Any]:
    results: dict[str, dict[str, CaseResult]] = {p.name: {} for p in providers}

    for provider in providers:
        console.print(f"[bold]Running {provider.name}[/bold] ([cyan]{provider.model}[/cyan])...")
        for case in cases:
            results[provider.name][case.id] = provider.evaluate_case(case)

    provider_names = [p.name for p in providers]
    has_both = "gemini" in results and "openai" in results

    detail_table = Table(
        title="Side-by-Side Decision Results",
        show_lines=True,
    )
    detail_table.add_column("Case", style="bold")
    detail_table.add_column("Question")
    detail_table.add_column("Type", style="dim")
    detail_table.add_column("Expected", style="cyan")
    for p in providers:
        detail_table.add_column(f"{p.name}\n({p.model})")
    if has_both:
        detail_table.add_column("Agreement")

    for case in cases:
        for q in case.questions:
            row = [
                case.id,
                q.id,
                q.type,
                str(q.expected).lower() if isinstance(q.expected, bool) else str(q.expected),
            ]
            for pname in provider_names:
                c_res = results[pname][case.id]
                row.append(_format_answer(q, c_res.answers.get(q.id), c_res.error))
            if has_both:
                row.append(
                    _answers_agree(
                        q,
                        results["gemini"][case.id].answers.get(q.id),
                        results["openai"][case.id].answers.get(q.id),
                    )
                )
            detail_table.add_row(*row)

    console.print()
    console.print(detail_table)

    # Surface full unique API errors concisely if any occurred
    unique_errors: list[str] = []
    seen_errs: set[tuple[str, str]] = set()
    for p in providers:
        for cres in results[p.name].values():
            if cres.error and (p.name, cres.error) not in seen_errs:
                seen_errs.add((p.name, cres.error))
                unique_errors.append(f"[bold]{p.name}[/bold]: {cres.error}")
    if unique_errors:
        console.print()
        console.print(Panel("\n".join(unique_errors), title="API Errors", border_style="red"))

    metrics_by_provider = {
        p.name: compute_provider_metrics(p.name, p.model, cases, results[p.name])
        for p in providers
    }

    summary_table = Table(title="Aggregate Summary")
    summary_table.add_column("Provider", style="bold")
    summary_table.add_column("Model", style="cyan")
    summary_table.add_column("Bool Acc")
    summary_table.add_column("Brier ↓")
    summary_table.add_column("Choice Acc")
    summary_table.add_column("Score MAE ↓")
    summary_table.add_column("Latency avg / p95")
    summary_table.add_column("Tokens (in / cached)")
    summary_table.add_column("Est. Cost")

    for p in providers:
        m = metrics_by_provider[p.name]
        lat_str = (
            f"{m.avg_latency_ms:.0f} / {m.p95_latency_ms:.0f} ms"
            if m.avg_latency_ms is not None and m.p95_latency_ms is not None
            else "—"
        )
        summary_table.add_row(
            m.provider,
            m.model,
            f"{_pct(m.boolean_accuracy)} ({m.boolean_correct}/{m.boolean_total})",
            _num(m.boolean_brier, 4),
            f"{_pct(m.choice_accuracy)} ({m.choice_correct}/{m.choice_total})",
            _num(m.score_mae, 3),
            lat_str,
            f"{m.total_input_tokens} / {m.total_cached_tokens}",
            f"${m.estimated_cost_usd:.6f}",
        )

    console.print()
    console.print(summary_table)

    timestamp_utc = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "timestamp_utc": timestamp_utc,
        "cases": [c.id for c in cases],
        "summary": {k: v.to_dict() for k, v in metrics_by_provider.items()},
        "results": {
            pname: {cid: cres.to_dict() for cid, cres in cmap.items()}
            for pname, cmap in results.items()
        },
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"\n[green]Saved JSON report to[/green] {save_path}")

    if html_path is not None:
        write_html_report(
            out_path=html_path,
            cases=cases,
            provider_names=provider_names,
            metrics_by_provider=metrics_by_provider,
            results=results,
            timestamp_utc=timestamp_utc,
        )
        console.print(f"[green]Saved visual HTML report to[/green] {html_path}")

    return report


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    cases = load_dataset(args.dataset)
    if args.cases:
        wanted = set(args.cases)
        cases = [c for c in cases if c.id in wanted]
        if not cases:
            raise SystemExit(f"No cases matched IDs: {', '.join(args.cases)}")

    providers = _resolve_providers(args, console)
    if not providers:
        return 0

    run_benchmark(cases, providers, console, save_path=args.save, html_path=args.html)
    return 0
