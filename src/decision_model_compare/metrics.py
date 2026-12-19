from __future__ import annotations

import math
from statistics import mean

from .models import CaseResult, ProviderMetrics, TestCase

# Published list pricing (per 1M tokens) for both Decisions APIs
INPUT_PRICE_PER_M = 0.10
CACHED_INPUT_PRICE_PER_M = 0.01


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def compute_provider_metrics(
    provider: str,
    model: str,
    cases: list[TestCase],
    results_by_case: dict[str, CaseResult],
) -> ProviderMetrics:
    bool_correct = 0
    bool_total = 0
    brier_terms: list[float] = []

    choice_correct = 0
    choice_total = 0
    choice_confs: list[float] = []

    score_total = 0
    score_errors: list[float] = []

    latencies: list[float] = []
    errors = 0
    refusals = 0
    total_input = 0
    total_cached = 0
    total_output = 0

    for case in cases:
        res = results_by_case.get(case.id)
        if res is None:
            continue
        if res.error:
            errors += 1
            continue

        latencies.append(res.latency_ms)
        total_input += res.input_tokens
        total_cached += res.cached_tokens
        total_output += res.output_tokens

        for q in case.questions:
            ans = res.answers.get(q.id)
            if ans is None:
                continue
            if ans.refused:
                refusals += 1
                continue

            if q.type == "boolean" and isinstance(q.expected, bool):
                bool_total += 1
                if ans.value is q.expected:
                    bool_correct += 1
                if ans.probability is not None:
                    target = 1.0 if q.expected else 0.0
                    brier_terms.append((ans.probability - target) ** 2)
            elif q.type == "choice" and isinstance(q.expected, str):
                choice_total += 1
                if ans.value == q.expected:
                    choice_correct += 1
                choice_confs.append(ans.confidence)
            elif q.type == "score" and isinstance(q.expected, (int, float)):
                if isinstance(ans.value, (int, float)):
                    score_total += 1
                    score_errors.append(abs(float(ans.value) - float(q.expected)))

    uncached_input = max(total_input - total_cached, 0)
    est_cost = (
        (uncached_input * INPUT_PRICE_PER_M)
        + (total_cached * CACHED_INPUT_PRICE_PER_M)
    ) / 1_000_000.0

    return ProviderMetrics(
        provider=provider,
        model=model,
        cases_run=len(results_by_case),
        errors=errors,
        refusals=refusals,
        boolean_correct=bool_correct,
        boolean_total=bool_total,
        boolean_accuracy=(bool_correct / bool_total) if bool_total else None,
        boolean_brier=mean(brier_terms) if brier_terms else None,
        choice_correct=choice_correct,
        choice_total=choice_total,
        choice_accuracy=(choice_correct / choice_total) if choice_total else None,
        choice_avg_confidence=mean(choice_confs) if choice_confs else None,
        score_total=score_total,
        score_mae=mean(score_errors) if score_errors else None,
        avg_latency_ms=mean(latencies) if latencies else None,
        p95_latency_ms=_percentile(latencies, 95.0),
        total_input_tokens=total_input,
        total_cached_tokens=total_cached,
        total_output_tokens=total_output,
        estimated_cost_usd=est_cost,
    )
