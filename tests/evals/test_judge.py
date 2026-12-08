from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import logging

import httpx
import pytest
from pydantic import ValidationError

from evals.judge import build_judge, build_prompt, judge_case, validate_verdict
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


def test_build_judge_desactiva_reintentos_anidados_en_clientes(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    from app.config.config import get_settings

    get_settings.cache_clear()

    with patch("evals.judge.ChatGoogleGenerativeAI") as mock_gemini:
        mock_gemini.return_value.with_structured_output.return_value = MagicMock()
        build_judge("gemini")
        assert mock_gemini.call_args.kwargs["max_retries"] == 0

    with patch("evals.judge.ChatGroq") as mock_groq:
        mock_groq.return_value.with_structured_output.return_value = MagicMock()
        build_judge("groq")
        assert mock_groq.call_args.kwargs["max_retries"] == 0


def test_judge_case_reintenta_cuando_salida_es_none_y_luego_tiene_exito():
    valid = Verdict(
        accuracy="correct",
        groundedness="supported",
        abstained=False,
        reason="ok",
    )
    judge = MagicMock()
    judge.invoke.side_effect = [None, valid]
    sleeps: list[float] = []

    verdict = judge_case(
        judge,
        _case(True),
        "Respuesta",
        "Contexto",
        sleep_fn=sleeps.append,
        jitter_fn=lambda a, b: 0.1,
    )

    assert verdict == valid
    assert judge.invoke.call_count == 2
    assert sleeps == [1.1]


def test_judge_case_reintenta_429_con_backoff_1s_y_2s_y_jitter():
    valid = Verdict(
        accuracy="correct",
        groundedness="supported",
        abstained=False,
        reason="ok",
    )
    req = httpx.Request("POST", "https://api.example.com")
    err_429 = httpx.HTTPStatusError(
        "rate limit",
        request=req,
        response=httpx.Response(429, request=req),
    )
    judge = MagicMock()
    judge.invoke.side_effect = [err_429, err_429, valid]
    sleeps: list[float] = []

    verdict = judge_case(
        judge,
        _case(True),
        "Respuesta",
        "Contexto",
        sleep_fn=sleeps.append,
        jitter_fn=lambda a, b: b,
    )

    assert verdict == valid
    assert judge.invoke.call_count == 3
    assert sleeps == [1.25, 2.5]


def test_judge_case_respeta_retry_after_header():
    valid = Verdict(
        accuracy="correct",
        groundedness="supported",
        abstained=False,
        reason="ok",
    )
    req = httpx.Request("POST", "https://api.example.com")
    err_429 = httpx.HTTPStatusError(
        "rate limit",
        request=req,
        response=httpx.Response(429, headers={"Retry-After": "4"}, request=req),
    )
    judge = MagicMock()
    judge.invoke.side_effect = [err_429, valid]
    sleeps: list[float] = []

    verdict = judge_case(
        judge,
        _case(True),
        "Respuesta",
        "Contexto",
        sleep_fn=sleeps.append,
    )

    assert verdict == valid
    assert sleeps == [4.0]


def test_judge_case_falla_rapido_en_error_no_reintentable():
    err_401 = SimpleNamespace()  # dummy
    del err_401
    judge = MagicMock()
    judge.invoke.side_effect = RuntimeError("judge boom")
    sleeps: list[float] = []

    with pytest.raises(RuntimeError, match="judge boom"):
        judge_case(judge, _case(True), "Respuesta", "Contexto", sleep_fn=sleeps.append)

    assert judge.invoke.call_count == 1
    assert sleeps == []


def test_judge_case_agota_reintentos_y_registra_error_explicito(caplog):
    judge = MagicMock()
    judge.invoke.return_value = None
    sleeps: list[float] = []

    with caplog.at_level(logging.ERROR):
        with pytest.raises(ValidationError):
            judge_case(
                judge,
                _case(True),
                "Respuesta",
                "Contexto",
                sleep_fn=sleeps.append,
                jitter_fn=lambda a, b: 0.0,
            )

    assert judge.invoke.call_count == 3
    assert sleeps == [1.0, 2.0]
    assert "3/3" in caplog.text
    assert "CASO-01" in caplog.text
