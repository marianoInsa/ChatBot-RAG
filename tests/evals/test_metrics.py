import pytest

from evals.metrics import (
    compute_summary,
    cosine_similarity,
    normalize_source,
    score_answer_relevance,
    score_claim_ratio,
)
from evals.models import (
    AbstentionResult,
    AnswerRelevanceResult,
    CaseResult,
    ClaimAssessment,
    ContextRecallResult,
    FaithfulnessResult,
)


def _answerable_result(
    case_id: str,
    *,
    cr_score: float | None = 1.0,
    fa_score: float | None = 1.0,
    ar_score: float | None = 0.9,
    judge_error: str | None = None,
    error: str | None = None,
) -> CaseResult:
    claim = ClaimAssessment(claim="dato", supported=True, reason="ok")
    return CaseResult(
        case_id=case_id,
        answerable=True,
        answer="respuesta",
        context="contexto",
        retrieved=[],
        context_recall=(
            ContextRecallResult(claims=[claim], score=cr_score)
            if cr_score is not None
            else None
        ),
        faithfulness=(
            FaithfulnessResult(claims=[claim], score=fa_score)
            if fa_score is not None
            else None
        ),
        answer_relevance=(
            AnswerRelevanceResult(
                noncommittal=False,
                generated_questions=["¿Pregunta?"],
                similarities=[ar_score],
                score=ar_score,
            )
            if ar_score is not None
            else None
        ),
        judge_error=judge_error,
        error=error,
    )


def _oos_result(
    case_id: str,
    *,
    abstained: bool = True,
    passed: bool = True,
    judge_error: str | None = None,
    error: str | None = None,
) -> CaseResult:
    abstention = None
    if judge_error is None and error is None:
        abstention = AbstentionResult(
            abstained=abstained,
            passed=passed,
            reason="ok",
        )
    return CaseResult(
        case_id=case_id,
        answerable=False,
        answer="No tengo información disponible.",
        context="contexto",
        retrieved=[],
        abstention=abstention,
        judge_error=judge_error,
        error=error,
    )


def test_normalize_source_pdf_y_url():
    assert normalize_source("/fixtures/corpus/catalogo.pdf") == "catalogo.pdf"
    assert normalize_source(r"C:\corpus\catalogo.pdf") == "catalogo.pdf"
    assert (
        normalize_source("https://www.andreani.com/preguntas-frecuentes/")
        == "https://www.andreani.com/preguntas-frecuentes"
    )


def test_cosine_similarity_casos_estandar_y_bordes():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == -1.0
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    with pytest.raises(ValueError, match="misma dimensión"):
        cosine_similarity([1.0, 2.0], [1.0])

    with pytest.raises(ValueError, match="vacíos"):
        cosine_similarity([], [])


def test_score_claim_ratio_maneja_vacio_y_proporciones():
    claims = [
        ClaimAssessment(claim="c1", supported=True, reason="ok"),
        ClaimAssessment(claim="c2", supported=False, reason="falta"),
        ClaimAssessment(claim="c3", supported=True, reason="ok"),
    ]
    assert score_claim_ratio(claims, empty_value=0.0) == 0.666667
    assert score_claim_ratio([], empty_value=1.0) == 1.0
    assert score_claim_ratio([], empty_value=0.0) == 0.0


def test_score_answer_relevance_noncommittal_y_negativos():
    sims, score = score_answer_relevance(
        [1.0, 0.0],
        [[1.0, 0.0], [-1.0, 0.0]],
        noncommittal=False,
    )
    assert sims == [1.0, -1.0]
    assert score == 0.0

    sims_nc, score_nc = score_answer_relevance(
        [1.0, 0.0],
        [[1.0, 0.0]],
        noncommittal=True,
    )
    assert sims_nc == []
    assert score_nc == 0.0


def test_compute_summary_particiona_metricas_y_excluye_errores_de_promedios():
    results = [
        _answerable_result("A-1", cr_score=1.0, fa_score=1.0, ar_score=0.9),
        _answerable_result("A-2", cr_score=0.5, fa_score=0.5, ar_score=0.7),
        _answerable_result(
            "A-JERR",
            cr_score=None,
            fa_score=None,
            ar_score=None,
            judge_error="boom",
        ),
        _answerable_result(
            "A-GERR",
            cr_score=None,
            fa_score=None,
            ar_score=None,
            error="gen boom",
        ),
        _oos_result("OOS-1", abstained=True, passed=True),
        _oos_result("OOS-2", abstained=False, passed=False),
        _oos_result("OOS-3", judge_error="boom"),
    ]

    summary = compute_summary(results)

    assert summary["context_recall"] == {"mean": 0.75, "evaluated": 2, "denominator": 4}
    assert summary["faithfulness"] == {"mean": 0.75, "evaluated": 2, "denominator": 4}
    assert summary["answer_relevance"] == {"mean": 0.8, "evaluated": 2, "denominator": 4}
    assert summary["abstention_accuracy"] == {
        "numerator": 1,
        "denominator": 3,
        "value": 0.3333,
    }
    assert summary["judge_errors"] == 2
    assert summary["generation_errors"] == 1
    assert summary["counts"] == {"answerable": 4, "out_of_scope": 3, "total": 7}

    deprecated_keys = {
        "accuracy",
        "groundedness",
        "hallucination_rate",
        "retrieval_hit_rate",
        "exact_retrieval_pass_rate",
        "evidence_recall",
    }
    assert deprecated_keys.isdisjoint(summary.keys())
