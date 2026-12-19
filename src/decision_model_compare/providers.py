from __future__ import annotations

import base64
import hashlib
import mimetypes
import time
from pathlib import Path
from typing import Any, Protocol

from .models import CaseResult, NormalizedAnswer, QuestionSpec, TestCase


class DecisionProvider(Protocol):
    name: str
    model: str

    def evaluate_case(self, case: TestCase) -> CaseResult: ...


def encode_image(path: Path) -> tuple[str, str]:
    """Read an image file and return (mime_type, base64_utf8)."""
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        mime = "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return mime, data


def build_gemini_input(
    case: TestCase,
    image_resolution: str | None = None,
) -> str | list[dict[str, Any]]:
    """Build Gemini Decisions API `input` (str for text-only, content list for multimodal)."""
    img_paths = case.resolved_images()
    if not img_paths:
        return case.input

    parts: list[dict[str, Any]] = []
    if case.input.strip():
        parts.append({"type": "text", "text": case.input})
    for img_path in img_paths:
        mime, b64 = encode_image(img_path)
        img_part: dict[str, Any] = {
            "type": "image",
            "data": b64,
            "mime_type": mime,
        }
        if image_resolution:
            img_part["resolution"] = image_resolution
        parts.append(img_part)
    return parts


def build_openai_input(
    case: TestCase,
    image_detail: str | None = None,
) -> str | list[dict[str, Any]]:
    """Build OpenAI Decisions API `input` (str for text-only, user message list for multimodal)."""
    img_paths = case.resolved_images()
    if not img_paths:
        return case.input

    content: list[dict[str, Any]] = []
    if case.input.strip():
        content.append({"type": "input_text", "text": case.input})
    for img_path in img_paths:
        mime, b64 = encode_image(img_path)
        img_part: dict[str, Any] = {
            "type": "input_image",
            "image_url": f"data:{mime};base64,{b64}",
        }
        if image_detail:
            img_part["detail"] = image_detail
        content.append(img_part)

    return [
        {
            "type": "message",
            "role": "user",
            "content": content,
        }
    ]


def build_gemini_questions(questions: list[QuestionSpec]) -> dict[str, dict[str, Any]]:
    """Translate unified QuestionSpecs into Gemini Decisions API `questions` dict."""
    payload: dict[str, dict[str, Any]] = {}
    for q in questions:
        if q.type == "boolean":
            item: dict[str, Any] = {
                "type": "noul",
                "instructions": q.instructions,
            }
            criteria: dict[str, str] = {}
            if q.true_description:
                criteria["true_description"] = q.true_description
            if q.false_description:
                criteria["false_description"] = q.false_description
            if criteria:
                item["criteria"] = criteria
            payload[q.id] = item
        elif q.type == "choice":
            payload[q.id] = {
                "type": "choice",
                "instructions": q.instructions,
                "criteria": {
                    c["value"]: c.get("description", "") for c in q.choices
                },
            }
        elif q.type == "score":
            criteria_levels = [
                f"{lv['label']}: {lv['description']}"
                if lv.get("description")
                else lv["label"]
                for lv in q.levels
            ]
            payload[q.id] = {
                "type": "score",
                "instructions": q.instructions,
                "criteria": criteria_levels,
            }
        else:
            raise ValueError(f"Unsupported question type: {q.type!r}")
    return payload


def build_openai_questions(questions: list[QuestionSpec]) -> list[dict[str, Any]]:
    """Translate unified QuestionSpecs into OpenAI Decisions API `questions` list."""
    payload: list[dict[str, Any]] = []
    for q in questions:
        if q.type == "boolean":
            instructions = q.instructions
            extra_parts: list[str] = []
            if q.true_description:
                extra_parts.append(f"True if: {q.true_description}")
            if q.false_description:
                extra_parts.append(f"False if: {q.false_description}")
            if extra_parts:
                instructions = f"{instructions} {' '.join(extra_parts)}"
            payload.append(
                {
                    "type": "predicate",
                    "name": q.id,
                    "instructions": instructions,
                }
            )
        elif q.type == "choice":
            choices_out: list[dict[str, Any]] = []
            for c in q.choices:
                entry: dict[str, Any] = {"value": c["value"]}
                if c.get("description"):
                    entry["description"] = c["description"]
                choices_out.append(entry)
            payload.append(
                {
                    "type": "choice",
                    "name": q.id,
                    "instructions": q.instructions,
                    "choices": choices_out,
                }
            )
        elif q.type == "score":
            levels_out: list[dict[str, Any]] = []
            for lv in q.levels:
                entry = {"label": lv["label"]}
                if lv.get("description"):
                    entry["description"] = lv["description"]
                levels_out.append(entry)
            payload.append(
                {
                    "type": "score",
                    "name": q.id,
                    "instructions": q.instructions,
                    "levels": levels_out,
                }
            )
        else:
            raise ValueError(f"Unsupported question type: {q.type!r}")
    return payload


def normalize_gemini_answer(q: QuestionSpec, raw_answer: Any) -> NormalizedAnswer:
    """Normalize a google-genai Decision Answer into NormalizedAnswer."""
    ans_type = getattr(raw_answer, "type", None)
    if ans_type == "noul" or q.type == "boolean":
        prob = float(getattr(raw_answer, "noul"))
        conf = float(getattr(raw_answer, "confidence", max(prob, 1.0 - prob)))
        return NormalizedAnswer(
            question_id=q.id,
            type="boolean",
            value=prob >= 0.5,
            probability=prob,
            confidence=conf,
        )
    if ans_type == "choice" or q.type == "choice":
        probs_raw = getattr(raw_answer, "probabilities", None) or {}
        probs = {str(k): float(v) for k, v in probs_raw.items()}
        return NormalizedAnswer(
            question_id=q.id,
            type="choice",
            value=str(getattr(raw_answer, "choice")),
            confidence=float(getattr(raw_answer, "confidence", 0.0)),
            probabilities=probs,
        )
    if ans_type == "score" or q.type == "score":
        probs_raw = getattr(raw_answer, "probabilities", None) or {}
        probs = {str(k): float(v) for k, v in probs_raw.items()}
        return NormalizedAnswer(
            question_id=q.id,
            type="score",
            value=float(getattr(raw_answer, "score")),
            confidence=float(getattr(raw_answer, "confidence", 0.0)),
            probabilities=probs,
        )
    raise ValueError(f"Unexpected Gemini answer type {ans_type!r} for {q.id!r}")


def normalize_openai_answer(q: QuestionSpec, raw_answer: Any) -> NormalizedAnswer:
    """Normalize an openai.types.decision.Answer into NormalizedAnswer."""
    ans_type = getattr(raw_answer, "type", None)
    if ans_type == "refusal":
        return NormalizedAnswer(
            question_id=q.id,
            type=q.type,
            value=None,
            confidence=0.0,
            refused=True,
        )
    if ans_type == "predicate":
        prob = float(getattr(raw_answer, "probability"))
        return NormalizedAnswer(
            question_id=q.id,
            type="boolean",
            value=prob >= 0.5,
            probability=prob,
            confidence=max(prob, 1.0 - prob),
        )
    if ans_type == "choice":
        probs_list = getattr(raw_answer, "probabilities", None) or []
        probs = {str(p.value): float(p.probability) for p in probs_list}
        return NormalizedAnswer(
            question_id=q.id,
            type="choice",
            value=str(getattr(raw_answer, "choice")),
            confidence=float(getattr(raw_answer, "confidence", 0.0)),
            probabilities=probs,
        )
    if ans_type == "score":
        probs_list = getattr(raw_answer, "probabilities", None) or []
        probs = {str(p.value): float(p.probability) for p in probs_list}
        return NormalizedAnswer(
            question_id=q.id,
            type="score",
            value=float(getattr(raw_answer, "score")),
            confidence=float(getattr(raw_answer, "confidence", 0.0)),
            probabilities=probs,
        )
    raise ValueError(f"Unexpected OpenAI answer type {ans_type!r} for {q.id!r}")


class GeminiDecisionProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-decision-2",
        image_resolution: str | None = None,
    ) -> None:
        from google import genai

        self.model = model
        self.image_resolution = image_resolution
        self._client = genai.Client(
            api_key=api_key,
            http_options={"api_version": "v1beta"},
        )

    def evaluate_case(self, case: TestCase) -> CaseResult:
        q_payload = build_gemini_questions(case.questions)
        t0 = time.perf_counter()
        try:
            in_payload = build_gemini_input(case, image_resolution=self.image_resolution)
            response = self._client.decisions.create(
                model=self.model,
                input=in_payload,
                questions=q_payload,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            return CaseResult(
                provider=self.name,
                model=self.model,
                case_id=case.id,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                answers={},
                error=str(exc),
            )

        raw_answers = getattr(response, "answers", None) or {}
        answers: dict[str, NormalizedAnswer] = {}
        for q in case.questions:
            if q.id in raw_answers:
                answers[q.id] = normalize_gemini_answer(q, raw_answers[q.id])

        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "total_input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0)

        return CaseResult(
            provider=self.name,
            model=self.model,
            case_id=case.id,
            latency_ms=latency_ms,
            answers=answers,
            input_tokens=input_tokens,
            cached_tokens=0,
            output_tokens=output_tokens,
        )


class OpenAIDecisionProvider:
    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-6-luna",
        image_detail: str | None = None,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.image_detail = image_detail
        self._client = OpenAI(api_key=api_key)

    def evaluate_case(self, case: TestCase) -> CaseResult:
        q_payload = build_openai_questions(case.questions)
        t0 = time.perf_counter()
        try:
            in_payload = build_openai_input(case, image_detail=self.image_detail)
            response = self._client.decisions.create(
                model=self.model,
                input=in_payload,
                questions=q_payload,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            return CaseResult(
                provider=self.name,
                model=self.model,
                case_id=case.id,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                answers={},
                error=str(exc),
            )

        raw_list = list(getattr(response, "answers", None) or [])
        by_name = {getattr(a, "name", None): a for a in raw_list if getattr(a, "name", None)}
        answers: dict[str, NormalizedAnswer] = {}
        for idx, q in enumerate(case.questions):
            raw = by_name.get(q.id)
            if raw is None and idx < len(raw_list):
                raw = raw_list[idx]
            if raw is not None:
                answers[q.id] = normalize_openai_answer(q, raw)

        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        in_details = getattr(usage, "input_tokens_details", None)
        cached_tokens = int(getattr(in_details, "cached_tokens", 0) or 0)

        return CaseResult(
            provider=self.name,
            model=self.model,
            case_id=case.id,
            latency_ms=latency_ms,
            answers=answers,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
        )


class MockDecisionProvider:
    """Deterministic offline provider for `--dry-run` testing without API keys."""

    def __init__(self, name: str, model: str) -> None:
        self.name = name
        self.model = f"{model} (dry-run)"

    def evaluate_case(self, case: TestCase) -> CaseResult:
        # Validate real payload and image encoding even in dry-run mode.
        if self.name == "gemini":
            build_gemini_input(case)
            build_gemini_questions(case.questions)
            base_latency = 165.0 if case.images else 132.0
        else:
            build_openai_input(case)
            build_openai_questions(case.questions)
            base_latency = 245.0 if case.images else 205.0

        digest = int(hashlib.sha256(f"{self.name}:{case.id}".encode()).hexdigest()[:8], 16)
        jitter = (digest % 25) - 10

        answers: dict[str, NormalizedAnswer] = {}
        for idx, q in enumerate(case.questions):
            q_seed = (digest >> (idx * 4)) & 0xF
            if q.type == "boolean":
                expected_bool = bool(q.expected) if q.expected is not None else True
                if self.name == "gemini":
                    prob = 0.94 - (q_seed * 0.004) if expected_bool else 0.05 + (q_seed * 0.004)
                else:
                    prob = 0.88 - (q_seed * 0.006) if expected_bool else 0.11 + (q_seed * 0.006)
                prob = round(min(max(prob, 0.01), 0.99), 3)
                answers[q.id] = NormalizedAnswer(
                    question_id=q.id,
                    type="boolean",
                    value=prob >= 0.5,
                    probability=prob,
                    confidence=round(max(prob, 1.0 - prob), 3),
                )
            elif q.type == "choice":
                values = [c["value"] for c in q.choices]
                chosen = str(q.expected) if q.expected in values else values[0]
                top_p = 0.91 if self.name == "gemini" else 0.84
                rem = (1.0 - top_p) / max(len(values) - 1, 1)
                probs = {v: round(top_p if v == chosen else rem, 3) for v in values}
                answers[q.id] = NormalizedAnswer(
                    question_id=q.id,
                    type="choice",
                    value=chosen,
                    confidence=top_p,
                    probabilities=probs,
                )
            elif q.type == "score":
                max_lvl = max(len(q.levels) - 1, 1)
                exp_val = float(q.expected) if isinstance(q.expected, (int, float)) else 0.0
                offset = 0.06 if self.name == "gemini" else 0.18
                pred = exp_val - offset if exp_val >= max_lvl else exp_val + offset
                pred = round(min(max(pred, 0.0), float(max_lvl)), 2)
                answers[q.id] = NormalizedAnswer(
                    question_id=q.id,
                    type="score",
                    value=pred,
                    confidence=0.90 if self.name == "gemini" else 0.81,
                )

        img_tokens = len(case.images) * (560 if self.name == "gemini" else 900)
        est_tokens = max(80, len(case.input.split()) * 2 + len(case.questions) * 35 + img_tokens)
        cached = int(est_tokens * 0.25) if self.name == "openai" and not case.images else 0

        return CaseResult(
            provider=self.name,
            model=self.model,
            case_id=case.id,
            latency_ms=round(base_latency + jitter, 1),
            answers=answers,
            input_tokens=est_tokens,
            cached_tokens=cached,
            output_tokens=0,
        )
