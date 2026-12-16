from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Literal[
    "catalogo",
    "material",
    "producto",
    "envio",
    "contacto",
    "marca",
    "arrepentimiento",
    "reclamo",
    "fuera_de_alcance",
]

GOLDEN_SET_SIZE = 15
ANSWERABLE_SIZE = 12
OUT_OF_SCOPE_SIZE = 3


class ExpectedSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: Category
    answerable: bool
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1, max_length=300)
    expected_sources: list[ExpectedSource] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_consistency(self) -> "GoldenCase":
        is_out_of_scope = self.category == "fuera_de_alcance"
        if self.answerable == is_out_of_scope:
            raise ValueError(
                f"{self.id}: category y answerable no son consistentes"
            )
        if self.answerable and not self.expected_sources:
            raise ValueError(f"{self.id}: caso respondible sin fuente esperada")
        if not self.answerable and self.expected_sources:
            raise ValueError(f"{self.id}: caso fuera de alcance con fuentes")
        return self


class GoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    frozen_at: date
    cases: list[GoldenCase]

    @model_validator(mode="after")
    def validate_set(self) -> "GoldenSet":
        if len(self.cases) != GOLDEN_SET_SIZE:
            raise ValueError(f"El conjunto debe tener {GOLDEN_SET_SIZE} casos")

        answerable = sum(case.answerable for case in self.cases)
        if answerable != ANSWERABLE_SIZE:
            raise ValueError(f"El conjunto debe tener {ANSWERABLE_SIZE} casos respondibles")
        if len(self.cases) - answerable != OUT_OF_SCOPE_SIZE:
            raise ValueError(f"El conjunto debe tener {OUT_OF_SCOPE_SIZE} casos fuera de alcance")

        ids = [case.id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("El conjunto tiene IDs duplicados")

        questions = [case.question for case in self.cases]
        if len(questions) != len(set(questions)):
            raise ValueError("El conjunto tiene preguntas duplicadas")

        return self


class ClaimAssessment(BaseModel):
    claim: str = Field(min_length=1)
    supported: bool
    reason: str = Field(min_length=1, max_length=500)


class ContextRecallLLMOutput(BaseModel):
    claims: list[ClaimAssessment] = Field(min_length=1)


class ContextRecallResult(BaseModel):
    claims: list[ClaimAssessment]
    score: float = Field(ge=0.0, le=1.0)


class FaithfulnessLLMOutput(BaseModel):
    claims: list[ClaimAssessment] = Field(default_factory=list)


class FaithfulnessResult(BaseModel):
    claims: list[ClaimAssessment]
    score: float = Field(ge=0.0, le=1.0)


class AnswerRelevanceLLMOutput(BaseModel):
    noncommittal: bool
    questions: list[str] = Field(default_factory=list)


class AnswerRelevanceResult(BaseModel):
    noncommittal: bool
    generated_questions: list[str] = Field(default_factory=list)
    similarities: list[float] = Field(default_factory=list)
    score: float = Field(ge=-1.0, le=1.0)


class AbstentionResult(BaseModel):
    abstained: bool
    passed: bool
    reason: str = Field(min_length=1, max_length=500)


class CaseResult(BaseModel):
    case_id: str
    answerable: bool
    answer: str = ""
    context: str = ""
    retrieved: list[ExpectedSource] = Field(default_factory=list)
    context_recall: ContextRecallResult | None = None
    faithfulness: FaithfulnessResult | None = None
    answer_relevance: AnswerRelevanceResult | None = None
    abstention: AbstentionResult | None = None
    error: str | None = None
    judge_error: str | None = None


def load_golden_set(path: Path | None = None) -> GoldenSet:
    golden_path = path or Path(__file__).with_name("golden_set.json")
    return GoldenSet.model_validate_json(golden_path.read_text(encoding="utf-8"))
