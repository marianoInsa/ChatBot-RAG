from evals.metrics import compute_summary, normalize_source, retrieval_hit
from evals.models import CaseResult, ExpectedSource, Verdict


def _result(
    case_id: str,
    *,
    answerable: bool = True,
    accuracy: str | None = "correct",
    groundedness: str | None = "supported",
    abstained: bool = False,
    hit: bool | None = True,
    judge_error: str | None = None,
    error: str | None = None,
) -> CaseResult:
    verdict = None
    if accuracy is not None and groundedness is not None:
        verdict = Verdict(
            accuracy=accuracy,
            groundedness=groundedness,
            abstained=abstained,
            reason="test",
        )
    return CaseResult(
        case_id=case_id,
        answerable=answerable,
        retrieval_hit=hit,
        answer="respuesta",
        context="contexto",
        retrieved=[],
        verdict=verdict,
        judge_error=judge_error,
        error=error,
    )


def test_normalize_source_pdf_y_url():
    assert normalize_source("/fixtures/corpus/catalogo.pdf") == "catalogo.pdf"
    assert normalize_source("catalogo.pdf") == "catalogo.pdf"
    assert (
        normalize_source("https://hermanos-jota-flame.vercel.app/contacto/")
        == "https://hermanos-jota-flame.vercel.app/contacto"
    )


def test_retrieval_hit_compara_basename_y_pagina_visor():
    expected = [ExpectedSource(source="catalogo.pdf", page=3)]
    retrieved = [
        ExpectedSource(
            source="/fixtures/corpus/catalogo.pdf",
            page=3,
        )
    ]

    assert retrieval_hit(expected, retrieved) is True
    assert retrieval_hit(expected, [ExpectedSource(source="catalogo.pdf", page=4)]) is False
    assert retrieval_hit(expected, [ExpectedSource(source="otro.pdf", page=3)]) is False


def test_retrieval_hit_ignora_pagina_si_no_se_especifico():
    expected = [ExpectedSource(source="manual-de-marca.pdf")]
    retrieved = [ExpectedSource(source="manual-de-marca.pdf", page=11)]

    assert retrieval_hit(expected, retrieved) is True


def test_summary_usa_denominadores_fijos_y_no_convierte_errores_en_hallucinations():
    results = [
        _result("OK"),
        _result("PARTIAL", accuracy="partial", groundedness="partial"),
        _result("WRONG", accuracy="incorrect", groundedness="supported", hit=False),
        _result("JUDGE_ERROR", accuracy=None, groundedness=None, judge_error="boom"),
        _result(
            "HALLUCINATION",
            accuracy="incorrect",
            groundedness="unsupported",
        ),
        _result("OOS_OK", answerable=False, accuracy="correct", groundedness="not_applicable", abstained=True, hit=None),
        _result("OOS_PARTIAL", answerable=False, accuracy="partial", groundedness="not_applicable", abstained=False, hit=None),
    ]

    summary = compute_summary(results)

    assert summary["retrieval_hit_rate"] == {"numerator": 4, "denominator": 5, "value": 0.8}
    assert summary["exact_retrieval_pass_rate"] == {"numerator": 0, "denominator": 5, "value": 0.0}
    assert summary["evidence_recall"] == {"mean": 0.0, "denominator": 5}
    assert summary["accuracy"] == {"numerator": 1, "denominator": 5, "value": 0.2}
    assert summary["groundedness"] == {"numerator": 2, "denominator": 5, "value": 0.4}
    assert summary["hallucination_rate"] == {"numerator": 1, "denominator": 5, "value": 0.2}
    assert summary["abstention_accuracy"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert summary["partial"] == {"accuracy": 1, "groundedness": 1}
    assert summary["judge_errors"] == 1
    assert summary["generation_errors"] == 0
    assert summary["answerable_abstentions"] == 0


def test_summary_cuenta_abstenciones_de_casos_respondibles():
    results = [
        _result("ABSTAINED", accuracy="incorrect", groundedness="supported", abstained=True),
        _result("ANSWERED"),
        _result("OOS", answerable=False, accuracy="correct", groundedness="not_applicable", abstained=True, hit=None),
    ]

    summary = compute_summary(results)

    assert summary["answerable_abstentions"] == 1


def test_summary_cuenta_errores_de_generacion_sin_contarlos_como_hallucination():
    results = [
        _result(
            "GEN_ERROR",
            accuracy=None,
            groundedness=None,
            hit=None,
            error="RuntimeError: boom",
        ),
        _result("OK"),
    ]

    summary = compute_summary(results)

    assert summary["generation_errors"] == 1
    assert summary["judge_errors"] == 0
    assert summary["retrieval_hit_rate"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert summary["accuracy"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert summary["groundedness"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert summary["hallucination_rate"] == {"numerator": 0, "denominator": 2, "value": 0.0}


def test_summary_calcula_exact_retrieval_pass_rate_y_evidence_recall():
    r1 = _result("C1").model_copy(
        update={"exact_retrieval_pass": True, "evidence_recall": 1.0}
    )
    r2 = _result("C2").model_copy(
        update={"exact_retrieval_pass": False, "evidence_recall": 0.5}
    )
    oos = _result(
        "OOS",
        answerable=False,
        accuracy="correct",
        groundedness="not_applicable",
        abstained=True,
        hit=None,
    )

    summary = compute_summary([r1, r2, oos])

    assert summary["exact_retrieval_pass_rate"] == {
        "numerator": 1,
        "denominator": 2,
        "value": 0.5,
    }
    assert summary["evidence_recall"] == {"mean": 0.75, "denominator": 2}
