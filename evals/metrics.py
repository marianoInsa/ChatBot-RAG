from __future__ import annotations

import math
from pathlib import PurePosixPath
from typing import Any, Sequence

from evals.models import CaseResult, ClaimAssessment


def normalize_source(source: str) -> str:
    value = source.strip().replace("\\", "/")
    if value.lower().startswith(("http://", "https://")):
        return value.rstrip("/")
    return PurePosixPath(value).name


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b:
        raise ValueError("Los vectores no pueden estar vacíos")
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Los vectores deben tener la misma dimensión ({len(vec_a)} != {len(vec_b)})"
        )

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    raw = dot / (norm_a * norm_b)
    clamped = max(-1.0, min(1.0, raw))
    return round(clamped, 6)


def score_claim_ratio(
    claims: Sequence[ClaimAssessment],
    *,
    empty_value: float,
) -> float:
    if not claims:
        return empty_value
    supported = sum(1 for claim in claims if claim.supported)
    return round(supported / len(claims), 6)


def score_answer_relevance(
    question_vec: Sequence[float],
    generated_vecs: Sequence[Sequence[float]],
    *,
    noncommittal: bool,
) -> tuple[list[float], float]:
    if noncommittal or not generated_vecs:
        return ([], 0.0)
    sims = [cosine_similarity(question_vec, gen_vec) for gen_vec in generated_vecs]
    return (sims, round(sum(sims) / len(sims), 6))


def _mean_metric(values: list[float], total_denominator: int) -> dict[str, int | float | None]:
    return {
        "mean": round(sum(values) / len(values), 4) if values else None,
        "evaluated": len(values),
        "denominator": total_denominator,
    }


def compute_summary(results: list[CaseResult]) -> dict[str, Any]:
    answerable = [result for result in results if result.answerable]
    out_of_scope = [result for result in results if not result.answerable]

    cr_scores = [
        result.context_recall.score
        for result in answerable
        if result.context_recall is not None
    ]
    fa_scores = [
        result.faithfulness.score
        for result in answerable
        if result.faithfulness is not None
    ]
    ar_scores = [
        result.answer_relevance.score
        for result in answerable
        if result.answer_relevance is not None
    ]
    abstention_passed = sum(
        1
        for result in out_of_scope
        if result.abstention is not None and result.abstention.passed
    )

    return {
        "context_recall": _mean_metric(cr_scores, len(answerable)),
        "faithfulness": _mean_metric(fa_scores, len(answerable)),
        "answer_relevance": _mean_metric(ar_scores, len(answerable)),
        "abstention_accuracy": {
            "numerator": abstention_passed,
            "denominator": len(out_of_scope),
            "value": round(abstention_passed / len(out_of_scope), 4)
            if out_of_scope
            else None,
        },
        "judge_errors": sum(1 for result in results if result.judge_error),
        "generation_errors": sum(1 for result in results if result.error),
        "counts": {
            "answerable": len(answerable),
            "out_of_scope": len(out_of_scope),
            "total": len(results),
        },
    }
