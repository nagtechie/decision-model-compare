from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from decision_model_compare.cli import main
from decision_model_compare.metrics import compute_provider_metrics
from decision_model_compare.models import CaseResult, NormalizedAnswer, QuestionSpec, TestCase, load_dataset
from decision_model_compare.providers import (
    build_gemini_input,
    build_gemini_questions,
    build_openai_input,
    build_openai_questions,
    normalize_gemini_answer,
    normalize_openai_answer,
)

SAMPLE_DATASET = Path(__file__).resolve().parent.parent / "datasets" / "sample_cases.json"
IMAGE_DATASET = Path(__file__).resolve().parent.parent / "datasets" / "image_scenarios.json"


def test_load_sample_dataset() -> None:
    cases = load_dataset(SAMPLE_DATASET)
    assert len(cases) == 5
    for case in cases:
        assert case.id
        assert case.input
        assert len(case.questions) == 3
        types = {q.type for q in case.questions}
        assert types == {"boolean", "choice", "score"}


def test_build_gemini_questions_contract() -> None:
    case = load_dataset(SAMPLE_DATASET)[0]
    payload = build_gemini_questions(case.questions)

    assert payload["is_defect"]["type"] == "noul"
    assert "true_description" in payload["is_defect"]["criteria"]
    assert "false_description" in payload["is_defect"]["criteria"]

    assert payload["department"]["type"] == "choice"
    assert isinstance(payload["department"]["criteria"], dict)
    assert "returns" in payload["department"]["criteria"]

    assert payload["churn_risk"]["type"] == "score"
    assert isinstance(payload["churn_risk"]["criteria"], list)
    assert len(payload["churn_risk"]["criteria"]) == 4


def test_build_openai_questions_contract() -> None:
    case = load_dataset(SAMPLE_DATASET)[0]
    payload = build_openai_questions(case.questions)

    assert len(payload) == 3
    by_name = {q["name"]: q for q in payload}

    assert by_name["is_defect"]["type"] == "predicate"
    assert "True if:" in by_name["is_defect"]["instructions"]

    assert by_name["department"]["type"] == "choice"
    assert all("value" in c for c in by_name["department"]["choices"])

    assert by_name["churn_risk"]["type"] == "score"
    assert all("label" in lv for lv in by_name["churn_risk"]["levels"])


def test_normalize_gemini_answers() -> None:
    q_bool = QuestionSpec(id="b", type="boolean", instructions="?")
    q_choice = QuestionSpec(id="c", type="choice", instructions="?")
    q_score = QuestionSpec(id="s", type="score", instructions="?")

    nb = normalize_gemini_answer(q_bool, SimpleNamespace(type="noul", noul=0.92, confidence=0.92))
    assert nb.value is True
    assert nb.probability == pytest.approx(0.92)

    nc = normalize_gemini_answer(
        q_choice,
        SimpleNamespace(type="choice", choice="returns", confidence=0.88, probabilities={"returns": 0.88}),
    )
    assert nc.value == "returns"
    assert nc.probabilities["returns"] == pytest.approx(0.88)

    ns = normalize_gemini_answer(
        q_score,
        SimpleNamespace(type="score", score=2.75, confidence=0.81, probabilities={"3": 0.8}),
    )
    assert ns.value == pytest.approx(2.75)


def test_normalize_openai_answers_and_refusal() -> None:
    q_bool = QuestionSpec(id="b", type="boolean", instructions="?")
    q_choice = QuestionSpec(id="c", type="choice", instructions="?")
    q_score = QuestionSpec(id="s", type="score", instructions="?")

    nb = normalize_openai_answer(q_bool, SimpleNamespace(type="predicate", name="b", probability=0.15))
    assert nb.value is False
    assert nb.confidence == pytest.approx(0.85)

    nc = normalize_openai_answer(
        q_choice,
        SimpleNamespace(
            type="choice",
            name="c",
            choice="billing",
            confidence=0.91,
            probabilities=[SimpleNamespace(value="billing", probability=0.91)],
        ),
    )
    assert nc.value == "billing"
    assert nc.probabilities == {"billing": pytest.approx(0.91)}

    ns = normalize_openai_answer(
        q_score,
        SimpleNamespace(
            type="score",
            name="s",
            score=1.2,
            confidence=0.77,
            probabilities=[SimpleNamespace(label="low", value=1, probability=0.77)],
        ),
    )
    assert ns.value == pytest.approx(1.2)
    assert ns.probabilities == {"1": pytest.approx(0.77)}

    ref = normalize_openai_answer(q_bool, SimpleNamespace(type="refusal", name="b"))
    assert ref.refused is True
    assert ref.value is None


def test_compute_provider_metrics() -> None:
    case = TestCase(
        id="case1",
        title="t",
        input="x",
        questions=[
            QuestionSpec(id="b", type="boolean", instructions="?", expected=True),
            QuestionSpec(id="c", type="choice", instructions="?", expected="billing"),
            QuestionSpec(id="s", type="score", instructions="?", expected=2),
        ],
    )
    res = CaseResult(
        provider="openai",
        model="gpt-6-luna",
        case_id="case1",
        latency_ms=200.0,
        input_tokens=1000,
        cached_tokens=500,
        output_tokens=0,
        answers={
            "b": NormalizedAnswer(question_id="b", type="boolean", value=True, probability=0.9, confidence=0.9),
            "c": NormalizedAnswer(question_id="c", type="choice", value="billing", confidence=0.85),
            "s": NormalizedAnswer(question_id="s", type="score", value=1.5, confidence=0.8),
        },
    )
    m = compute_provider_metrics("openai", "gpt-6-luna", [case], {"case1": res})
    assert m.boolean_accuracy == pytest.approx(1.0)
    assert m.boolean_brier == pytest.approx(0.01)
    assert m.choice_accuracy == pytest.approx(1.0)
    assert m.score_mae == pytest.approx(0.5)
    # 500 uncached @ $0.10/1M + 500 cached @ $0.01/1M = $0.000055
    assert m.estimated_cost_usd == pytest.approx(0.000055)


def test_cli_dry_run_and_save(tmp_path: Path) -> None:
    out_file = tmp_path / "report.json"
    code = main(["--dataset", str(SAMPLE_DATASET), "--dry-run", "--save", str(out_file)])
    assert code == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert set(data["summary"].keys()) == {"gemini", "openai"}
    assert len(data["cases"]) == 5


def test_image_dataset_and_multimodal_inputs() -> None:
    cases = load_dataset(IMAGE_DATASET)
    assert len(cases) == 6
    case = cases[0]
    assert len(case.resolved_images()) == 1
    assert case.resolved_images()[0].exists()

    g_in = build_gemini_input(case, image_resolution="medium")
    assert isinstance(g_in, list)
    assert any(p.get("type") == "image" and p.get("resolution") == "medium" for p in g_in)

    o_in = build_openai_input(case, image_detail="low")
    assert isinstance(o_in, list)
    assert o_in[0]["role"] == "user"
    img_parts = [p for p in o_in[0]["content"] if p.get("type") == "input_image"]
    assert len(img_parts) == 1
    assert img_parts[0]["image_url"].startswith("data:image/jpeg;base64,")
    assert img_parts[0]["detail"] == "low"


def test_cli_image_dry_run_with_html_report(tmp_path: Path) -> None:
    html_file = tmp_path / "visual.html"
    code = main(["--dataset", str(IMAGE_DATASET), "--dry-run", "--html", str(html_file)])
    assert code == 0
    assert html_file.exists()
    content = html_file.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in content
    assert "delivery_damaged_package" in content
