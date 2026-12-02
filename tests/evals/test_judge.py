import pytest

from evals.judge import build_prompt, validate_verdict
from evals.models import GoldenCase, Verdict


def _case(answerable: bool) -> GoldenCase:
    return GoldenCase(
        id="CASO-01",
        category="catalogo" if answerable else "fuera_de_alcance",
        answerable=answerable,
        question="¿Pregunta?",
        reference_answer="Respuesta de referencia.",
        expected_sources=[{"source": "catalogo.pdf", "page": 3}] if answerable else [],
    )


def test_validate_verdict_rechaza_not_applicable_en_respondible():
    verdict = Verdict(
        accuracy="correct",
        groundedness="not_applicable",
        abstained=False,
        reason="test",
    )

    with pytest.raises(ValueError, match="groundedness"):
        validate_verdict(_case(True), verdict)


def test_validate_verdict_normaliza_groundedness_en_fuera_de_alcance():
    verdict = Verdict(
        accuracy="correct",
        groundedness="supported",
        abstained=True,
        reason="test",
    )

    normalized = validate_verdict(_case(False), verdict)

    assert normalized.groundedness == "not_applicable"
    assert normalized.accuracy == "correct"
    assert normalized.abstained is True


def test_validate_verdict_normaliza_refusal_respondible_a_supported():
    verdict = Verdict(
        accuracy="incorrect",
        groundedness="not_applicable",
        abstained=True,
        reason="test",
    )

    normalized = validate_verdict(_case(True), verdict)

    assert normalized.groundedness == "supported"
    assert normalized.accuracy == "incorrect"


def test_validate_verdict_normaliza_refusal_respondible_correcto_a_incorrect():
    verdict = Verdict(
        accuracy="correct",
        groundedness="not_applicable",
        abstained=True,
        reason="test",
    )

    normalized = validate_verdict(_case(True), verdict)

    assert normalized.accuracy == "incorrect"
    assert normalized.groundedness == "supported"
    assert normalized.abstained is True


def test_validate_verdict_normaliza_refusal_respondible_parcial_a_incorrect():
    verdict = Verdict(
        accuracy="partial",
        groundedness="partial",
        abstained=True,
        reason="test",
    )

    normalized = validate_verdict(_case(True), verdict)

    assert normalized.accuracy == "incorrect"
    assert normalized.groundedness == "partial"
    assert normalized.abstained is True


def test_validate_verdict_no_modifica_respondible_no_abstencido_correcto():
    verdict = Verdict(
        accuracy="correct",
        groundedness="supported",
        abstained=False,
        reason="test",
    )

    normalized = validate_verdict(_case(True), verdict)

    assert normalized is verdict
    assert normalized.accuracy == "correct"


def test_validate_verdict_acepta_casos_validos():
    answerable = Verdict(
        accuracy="correct",
        groundedness="supported",
        abstained=False,
        reason="test",
    )
    out_of_scope = Verdict(
        accuracy="correct",
        groundedness="not_applicable",
        abstained=True,
        reason="test",
    )

    assert validate_verdict(_case(True), answerable) is answerable
    assert validate_verdict(_case(False), out_of_scope) is out_of_scope


def test_build_prompt_incluye_pregunta_respuesta_contexto_y_referencia():
    prompt = build_prompt(
        _case(True),
        answer="Respuesta generada.",
        context="Contexto recuperado.",
    )

    assert "¿Pregunta?" in prompt
    assert "Respuesta generada." in prompt
    assert "Contexto recuperado." in prompt
    assert "Respuesta de referencia." in prompt
