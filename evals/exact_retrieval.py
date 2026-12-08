from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.models import GoldenSet

NORMALIZATION_VERSION = "1.0"
DEFAULT_CRITERIA_PATH = Path(__file__).with_name("exact_retrieval_criteria.json")

_TRANSLATION_TABLE = str.maketrans(
    {
        "\u00d7": "x",  # ×
        "\u00a0": " ",  # NBSP
        "\u2014": "-",  # —
        "\u2013": "-",  # –
        "\u201c": '"',  # “
        "\u201d": '"',  # ”
        "\u2018": "'",  # ‘
        "\u2019": "'",  # ’
    }
)


def normalize_for_matching(text: str) -> str:
    """Normaliza texto para matching determinista (NFKD, minúsculas, signos y espacios)."""
    if not text:
        return ""
    translated = text.translate(_TRANSLATION_TABLE)
    decomposed = unicodedata.normalize("NFKD", translated)
    without_accents = "".join(
        ch for ch in decomposed if not unicodedata.combining(ch)
    )
    return re.sub(r"\s+", " ", without_accents.lower()).strip()


class ExactCaseCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    required_groups: list[list[str]]
    notes: str = ""

    @model_validator(mode="after")
    def validate_groups(self) -> "ExactCaseCriteria":
        if not self.required_groups:
            raise ValueError(f"{self.case_id}: required_groups no puede estar vacío")
        for idx, group in enumerate(self.required_groups):
            if not group or any(not alt.strip() for alt in group):
                raise ValueError(
                    f"{self.case_id}: grupo {idx} debe tener al menos una alternativa no vacía"
                )
        return self


class ExactRetrievalCriteriaSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    normalization_version: str = Field(min_length=1)
    golden_set_version: str = Field(min_length=1)
    golden_set_sha256: str = Field(min_length=64, max_length=64)
    cases: list[ExactCaseCriteria]

    @model_validator(mode="after")
    def validate_set(self) -> "ExactRetrievalCriteriaSet":
        if self.normalization_version != NORMALIZATION_VERSION:
            raise ValueError(
                f"normalization_version esperada '{NORMALIZATION_VERSION}', recibida '{self.normalization_version}'"
            )
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("El conjunto de criterios tiene case_id duplicados")
        return self

    def by_case_id(self) -> dict[str, ExactCaseCriteria]:
        return {case.case_id: case for case in self.cases}


class ExactRetrievalEvaluation(BaseModel):
    exact_retrieval_pass: bool
    evidence_recall: float
    matched_groups: int
    total_groups: int
    missing_groups: list[list[str]] = Field(default_factory=list)


def load_exact_retrieval_criteria(
    path: Path | None = None,
) -> ExactRetrievalCriteriaSet:
    criteria_path = path or DEFAULT_CRITERIA_PATH
    return ExactRetrievalCriteriaSet.model_validate_json(
        criteria_path.read_text(encoding="utf-8")
    )


def validate_criteria_against_golden_set(
    criteria: ExactRetrievalCriteriaSet,
    golden: GoldenSet,
    golden_sha256: str | None = None,
) -> None:
    if criteria.golden_set_version != golden.version:
        raise ValueError(
            f"Versión de golden_set incompatible: {criteria.golden_set_version} != {golden.version}"
        )
    if golden_sha256 is not None and criteria.golden_set_sha256 != golden_sha256:
        raise ValueError(
            f"SHA-256 de golden_set incompatible: {criteria.golden_set_sha256} != {golden_sha256}"
        )

    answerable_ids = {case.id for case in golden.cases if case.answerable}
    out_of_scope_ids = {case.id for case in golden.cases if not case.answerable}
    criteria_ids = {case.case_id for case in criteria.cases}

    missing = sorted(answerable_ids - criteria_ids)
    extra = sorted(criteria_ids - answerable_ids)
    oos_overlap = sorted(criteria_ids & out_of_scope_ids)

    if missing or extra or oos_overlap:
        raise ValueError(
            f"Cobertura inválida contra golden_set: faltan={missing}, sobran={extra}, oos={oos_overlap}"
        )


def evaluate_exact_retrieval(
    context: str,
    case_criteria: ExactCaseCriteria,
) -> ExactRetrievalEvaluation:
    normalized_context = normalize_for_matching(context)
    total_groups = len(case_criteria.required_groups)
    missing_groups: list[list[str]] = []
    matched_groups = 0

    for group in case_criteria.required_groups:
        if any(
            normalize_for_matching(alternative) in normalized_context
            for alternative in group
        ):
            matched_groups += 1
        else:
            missing_groups.append(group)

    evidence_recall = round(matched_groups / total_groups, 4) if total_groups else 0.0
    return ExactRetrievalEvaluation(
        exact_retrieval_pass=matched_groups == total_groups,
        evidence_recall=evidence_recall,
        matched_groups=matched_groups,
        total_groups=total_groups,
        missing_groups=missing_groups,
    )
