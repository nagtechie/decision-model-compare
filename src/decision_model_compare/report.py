from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .models import CaseResult, NormalizedAnswer, ProviderMetrics, QuestionSpec, TestCase
from .providers import encode_image


def _fmt_answer_cell(q: QuestionSpec, ans: NormalizedAnswer | None, err: str | None) -> str:
    if err:
        return f'<span class="badge err">ERR</span> <span class="muted">{html.escape(err[:90])}</span>'
    if ans is None:
        return '<span class="muted">—</span>'
    if ans.refused:
        return '<span class="badge warn">REFUSED</span>'

    if q.type == "boolean":
        label = "true" if ans.value else "false"
        matched = isinstance(q.expected, bool) and ans.value is q.expected
        cls = "ok" if matched else "err"
        p = ans.probability if ans.probability is not None else 0.0
        return (
            f'<span class="badge {cls}">{label}</span> '
            f'<span class="muted">p={p:.2f}</span>'
        )
    if q.type == "choice":
        matched = isinstance(q.expected, str) and ans.value == q.expected
        cls = "ok" if matched else "err"
        return (
            f'<span class="badge {cls}">{html.escape(str(ans.value))}</span> '
            f'<span class="muted">conf={ans.confidence:.2f}</span>'
        )
    if q.type == "score":
        val = float(ans.value) if isinstance(ans.value, (int, float)) else 0.0
        matched = isinstance(q.expected, (int, float)) and abs(val - float(q.expected)) <= 0.5
        cls = "ok" if matched else "warn"
        return (
            f'<span class="badge {cls}">{val:.2f}</span> '
            f'<span class="muted">conf={ans.confidence:.2f}</span>'
        )
    return html.escape(str(ans.value))


def write_html_report(
    out_path: Path,
    cases: list[TestCase],
    provider_names: list[str],
    metrics_by_provider: dict[str, ProviderMetrics],
    results: dict[str, dict[str, CaseResult]],
    timestamp_utc: str,
) -> None:
    """Render a self-contained visual HTML report with embedded thumbnails."""
    summary_cards: list[str] = []
    for pname in provider_names:
        m = metrics_by_provider[pname]
        b_acc = f"{m.boolean_accuracy * 100:.1f}% ({m.boolean_correct}/{m.boolean_total})" if m.boolean_accuracy is not None else "—"
        c_acc = f"{m.choice_accuracy * 100:.1f}% ({m.choice_correct}/{m.choice_total})" if m.choice_accuracy is not None else "—"
        brier = f"{m.boolean_brier:.4f}" if m.boolean_brier is not None else "—"
        mae = f"{m.score_mae:.3f}" if m.score_mae is not None else "—"
        lat = f"{m.avg_latency_ms:.0f} ms (p95 {m.p95_latency_ms:.0f} ms)" if m.avg_latency_ms is not None and m.p95_latency_ms is not None else "—"
        summary_cards.append(
            f"""
            <div class="kpi-card">
              <div class="kpi-head">{html.escape(m.provider.upper())} <span class="model-tag">{html.escape(m.model)}</span></div>
              <div class="kpi-grid">
                <div><div class="k">Bool Acc</div><div class="v">{b_acc}</div></div>
                <div><div class="k">Brier ↓</div><div class="v">{brier}</div></div>
                <div><div class="k">Choice Acc</div><div class="v">{c_acc}</div></div>
                <div><div class="k">Score MAE ↓</div><div class="v">{mae}</div></div>
                <div><div class="k">Latency</div><div class="v">{lat}</div></div>
                <div><div class="k">Tokens / Est. Cost</div><div class="v">{m.total_input_tokens:,} in · ${m.estimated_cost_usd:.5f}</div></div>
              </div>
            </div>
            """
        )

    case_blocks: list[str] = []
    for case in cases:
        thumbs_html = ""
        for img_path in case.resolved_images():
            if img_path.exists():
                mime, b64 = encode_image(img_path)
                thumbs_html += f'<img class="thumb" src="data:{mime};base64,{b64}" alt="{html.escape(case.title)}" />'

        rows_html: list[str] = []
        for q in case.questions:
            exp_str = str(q.expected).lower() if isinstance(q.expected, bool) else str(q.expected)
            cells = "".join(
                f"<td>{_fmt_answer_cell(q, results[p][case.id].answers.get(q.id), results[p][case.id].error)}</td>"
                for p in provider_names
            )
            rows_html.append(
                f"""
                <tr>
                  <td><strong>{html.escape(q.id)}</strong><div class="q-instr">{html.escape(q.instructions)}</div></td>
                  <td><span class="type-pill">{html.escape(q.type)}</span></td>
                  <td><code>{html.escape(exp_str)}</code></td>
                  {cells}
                </tr>
                """
            )

        lat_meta = " · ".join(
            f"{p}: {results[p][case.id].latency_ms:.0f} ms ({results[p][case.id].input_tokens} tok)"
            for p in provider_names
        )
        provider_headers = "".join(
            f"<th>{html.escape(p)}<br><span class='muted'>{html.escape(metrics_by_provider[p].model)}</span></th>"
            for p in provider_names
        )
        context_html = f'<p class="case-context">{html.escape(case.input)}</p>' if case.input.strip() else ""
        media_col = f'<div class="media-col">{thumbs_html}</div>' if thumbs_html else ""

        case_blocks.append(
            f"""
            <section class="case-card">
              <div class="case-header">
                <div>
                  <h2>{html.escape(case.title)} <span class="case-id">{html.escape(case.id)}</span></h2>
                  {context_html}
                </div>
                <div class="lat-meta">{html.escape(lat_meta)}</div>
              </div>
              <div class="case-body">
                {media_col}
                <div class="table-col">
                  <table>
                    <thead>
                      <tr><th>Question</th><th>Type</th><th>Expected</th>{provider_headers}</tr>
                    </thead>
                    <tbody>{''.join(rows_html)}</tbody>
                  </table>
                </div>
              </div>
            </section>
            """
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Decision Model Comparison Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 20px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .kpi-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }}
  .kpi-head {{ font-weight: 700; font-size: 15px; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; }}
  .model-tag {{ background: #0f172a; color: #38bdf8; padding: 3px 8px; border-radius: 6px; font-size: 12px; font-family: ui-monospace, monospace; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .k {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: .04em; }}
  .v {{ font-size: 14px; font-weight: 600; margin-top: 2px; }}
  .case-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 18px; }}
  .case-header {{ display: flex; justify-content: space-between; gap: 12px; align-items: flex-start; margin-bottom: 14px; }}
  .case-header h2 {{ margin: 0; font-size: 17px; }}
  .case-id {{ color: #64748b; font-size: 12px; font-family: ui-monospace, monospace; margin-left: 6px; }}
  .case-context {{ margin: 6px 0 0; color: #cbd5e1; font-size: 13px; }}
  .lat-meta {{ color: #94a3b8; font-size: 12px; white-space: nowrap; }}
  .case-body {{ display: flex; gap: 18px; align-items: flex-start; flex-wrap: wrap; }}
  .media-col {{ flex: 0 0 260px; }}
  .thumb {{ width: 260px; border-radius: 8px; border: 1px solid #334155; display: block; }}
  .table-col {{ flex: 1 1 560px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #334155; vertical-align: top; }}
  th {{ color: #94a3b8; font-weight: 600; font-size: 12px; }}
  .q-instr {{ color: #94a3b8; font-size: 11px; margin-top: 2px; }}
  .type-pill {{ background: #0f172a; color: #94a3b8; padding: 2px 7px; border-radius: 999px; font-size: 11px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-weight: 600; font-size: 12px; }}
  .badge.ok {{ background: rgba(34,197,94,.18); color: #4ade80; }}
  .badge.warn {{ background: rgba(234,179,8,.18); color: #facc15; }}
  .badge.err {{ background: rgba(239,68,68,.18); color: #f87171; }}
  .muted {{ color: #94a3b8; font-size: 12px; }}
  code {{ background: #0f172a; padding: 2px 6px; border-radius: 4px; color: #38bdf8; }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>Decision Model Comparison Report</h1>
    <div class="sub">Generated {html.escape(timestamp_utc)} · {len(cases)} scenarios</div>
    <div class="kpi-row">{''.join(summary_cards)}</div>
    {''.join(case_blocks)}
  </div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
