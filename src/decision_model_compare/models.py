from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

QuestionType = Literal["boolean", "choice", "score"]


@dataclass(slots=True)
class QuestionSpec:
    id: str
    type: QuestionType
    instructions: str
    expected: bool | str | int | None = None
    true_description: str = ""
    false_description: str = ""
    choices: list[dict[str, str]] = field(default_factory=list)
    levels: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuestionSpec:
        q_type = data["type"]
        if q_type not in ("boolean", "choice", "score"):
            raise ValueError(f"Unsupported question type: {q_type!r}")
        return cls(
            id=str(data["id"]),
            type=q_type,
            instructions=str(data["instructions"]),
            expected=data.get("expected"),
            true_description=str(data.get("true_description", "")),
            false_description=str(data.get("false_description", "")),
            choices=list(data.get("choices", [])),
            levels=list(data.get("levels", [])),
        )


@dataclass(slots=True)
class TestCase:
    __test__ = False
    id: str
    title: str
    input: str = ""
    images: list[str] = field(default_factory=list)
    questions: list[QuestionSpec] = field(default_factory=list)
    base_dir: Path | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path | None = None) -> TestCase:
        images = [str(p) for p in data.get("images", [])]
        text_input = str(data.get("input", ""))
        if not text_input and not images:
            raise ValueError(f"Case {data.get('id')!r} must specify 'input' text and/or 'images'.")
        return cls(
            id=str(data["id"]),
            title=str(data.get("title", data["id"])),
            input=text_input,
            images=images,
            questions=[QuestionSpec.from_dict(q) for q in data["questions"]],
            base_dir=base_dir,
        )

    def resolved_images(self) -> list[Path]:
        resolved: list[Path] = []
        for raw in self.images:
            p = Path(raw)
            if not p.is_absolute() and self.base_dir is not None:
                p = (self.base_dir / p).resolve()
            resolved.append(p)
        return resolved


@dataclass(slots=True)
class NormalizedAnswer:
    question_id: str
    type: QuestionType
    value: bool | str | float | None
    confidence: float
    probability: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    refused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CaseResult:
    provider: str
    model: str
    case_id: str
    latency_ms: float
    answers: dict[str, NormalizedAnswer]
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "case_id": self.case_id,
            "latency_ms": round(self.latency_ms, 2),
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "error": self.error,
            "answers": {k: v.to_dict() for k, v in self.answers.items()},
        }


@dataclass(slots=True)
class ProviderMetrics:
    provider: str
    model: str
    cases_run: int
    errors: int
    refusals: int
    boolean_correct: int
    boolean_total: int
    boolean_accuracy: float | None
    boolean_brier: float | None
    choice_correct: int
    choice_total: int
    choice_accuracy: float | None
    choice_avg_confidence: float | None
    score_total: int
    score_mae: float | None
    avg_latency_ms: float | None
    p95_latency_ms: float | None
    total_input_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    estimated_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_dataset(path: Path) -> list[TestCase]:
    resolved_path = path.resolve()
    raw = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Dataset at {path} must be a JSON array of test cases.")
    return [TestCase.from_dict(item, base_dir=resolved_path.parent) for item in raw]
