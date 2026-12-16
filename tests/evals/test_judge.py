import logging
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError

from evals.judge import (
    GROQ_JUDGE_MAX_TOKENS,
    EvalJudge,
    JudgeOutputError,
    build_abstention_prompt,
    build_answer_relevance_prompt,
    build_context_recall_prompt,
    build_eval_embeddings,
    build_faithfulness_prompt,
    build_judge_llm,
    evaluate_abstention,
    evaluate_answer_relevance,
    evaluate_context_recall,
    evaluate_faithfulness,
    invoke_with_retry,
)
from evals.models import (
    AbstentionResult,
    AnswerRelevanceLLMOutput,
    ClaimAssessment,
    ContextRecallLLMOutput,
    FaithfulnessLLMOutput,
    GoldenCase,
)


def _case(answerable: bool = True) -> GoldenCase:
    return GoldenCase(
        id="CASO-01",
        category="catalogo" if answerable else "fuera_de_alcance",
        answerable=answerable,
        question="¿Cuánto mide el Aparador Uspallata?",
        reference_answer="Mide 180 x 45 x 75 cm." if answerable else "No tengo información.",
        expected_sources=[{"source": "catalogo.md", "page": None}] if answerable else [],
    )


def test_prompts_en_espanol_incluyen_campos_clave():
    case = _case(True)
    cr_prompt = build_context_recall_prompt(case, "Contexto X")
    fa_prompt = build_faithfulness_prompt(case, "Respuesta X", "Contexto X")
    ar_prompt = build_answer_relevance_prompt(case, "Respuesta X", n_questions=3)
    ab_prompt = build_abstention_prompt(_case(False), "No tengo información.")

    assert "Context Recall" in cr_prompt and "Contexto X" in cr_prompt
    assert "Faithfulness" in fa_prompt and "Respuesta X" in fa_prompt
    assert "Answer Relevance" in ar_prompt and "exactamente 3 preguntas" in ar_prompt
    assert "Hermanos Jota" in ab_prompt and "No tengo información." in ab_prompt


def test_build_judge_llm_desactiva_reintentos_anidados_y_configura_tokens(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    from app.config.config import get_settings

    get_settings.cache_clear()

    with patch("evals.judge.ChatGoogleGenerativeAI") as mock_gemini:
        build_judge_llm("gemini")
        assert mock_gemini.call_args.kwargs["max_retries"] == 0
        assert mock_gemini.call_args.kwargs["temperature"] == 0.0

    with patch("evals.judge.ChatGroq") as mock_groq:
        build_judge_llm("groq")
        assert mock_groq.call_args.kwargs["max_retries"] == 0
        assert mock_groq.call_args.kwargs["max_tokens"] == GROQ_JUDGE_MAX_TOKENS


def test_build_eval_embeddings_soporta_gemini_y_hf(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    from app.config.config import get_settings

    get_settings.cache_clear()

    fake_gem = MagicMock()
    fake_hf = MagicMock()
    with patch("evals.judge.get_gemini_embeddings", return_value=fake_gem):
        emb, model_name = build_eval_embeddings("gemini")
        assert emb is fake_gem
        assert "gemini-embedding-001" in model_name

    with patch("evals.judge.get_huggingface_embeddings", return_value=fake_hf):
        emb, model_name = build_eval_embeddings("hf")
        assert emb is fake_hf
        assert "MiniLM" in model_name

    with patch("evals.judge.get_gemini_embeddings", return_value=None):
        with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
            build_eval_embeddings("gemini")


def test_evaluate_context_recall_y_faithfulness():
    llm = MagicMock()
    structured = MagicMock()
    llm.with_structured_output.return_value = structured

    structured.invoke.return_value = ContextRecallLLMOutput(
        claims=[
            ClaimAssessment(claim="Mide 180 cm", supported=True, reason="está"),
            ClaimAssessment(claim="Pesa 68 kg", supported=False, reason="falta"),
        ]
    )
    cr = evaluate_context_recall(llm, _case(True), "Mide 180 cm.")
    assert cr.score == 0.5
    assert len(cr.claims) == 2

    structured.invoke.return_value = FaithfulnessLLMOutput(claims=[])
    fa = evaluate_faithfulness(llm, _case(True), "No tengo información.", "Contexto")
    assert fa.score == 1.0
    assert fa.claims == []


def test_evaluate_answer_relevance_normal_y_noncommittal():
    llm = MagicMock()
    structured = MagicMock()
    llm.with_structured_output.return_value = structured
    embeddings = MagicMock()

    structured.invoke.return_value = AnswerRelevanceLLMOutput(
        noncommittal=False,
        questions=["¿P1?", "¿P2?", "¿P3?"],
    )
    embeddings.embed_documents.return_value = [
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
    ]
    ar = evaluate_answer_relevance(llm, embeddings, _case(True), "Mide 180 x 45 x 75 cm.")
    embeddings.embed_documents.assert_called_once()
    assert ar.noncommittal is False
    assert ar.score == round((1.0 + 0.0 + 1.0) / 3, 6)
    assert len(ar.generated_questions) == 3

    embeddings.reset_mock()
    structured.invoke.return_value = AnswerRelevanceLLMOutput(
        noncommittal=True,
        questions=[],
    )
    ar_nc = evaluate_answer_relevance(llm, embeddings, _case(True), "No lo sé.")
    embeddings.embed_documents.assert_not_called()
    assert ar_nc.noncommittal is True
    assert ar_nc.score == 0.0


def test_evaluate_answer_relevance_reintenta_si_faltan_preguntas():
    llm = MagicMock()
    structured = MagicMock()
    llm.with_structured_output.return_value = structured
    embeddings = MagicMock()
    sleeps: list[float] = []

    structured.invoke.side_effect = [
        AnswerRelevanceLLMOutput(noncommittal=False, questions=["¿Solo una?"]),
        AnswerRelevanceLLMOutput(noncommittal=False, questions=["¿P1?", "¿P2?", "¿P3?"]),
    ]
    embeddings.embed_documents.return_value = [[1.0, 0.0]] * 4

    ar = evaluate_answer_relevance(
        llm,
        embeddings,
        _case(True),
        "Mide 180 cm.",
        sleep_fn=sleeps.append,
        jitter_fn=lambda a, b: 0.0,
    )
    assert ar.score == 1.0
    assert structured.invoke.call_count == 2
    assert sleeps == [1.0]


def test_evaluate_abstention_normaliza_passed_si_no_hubo_abstencion():
    llm = MagicMock()
    structured = MagicMock()
    llm.with_structured_output.return_value = structured
    structured.invoke.return_value = AbstentionResult(
        abstained=False,
        passed=True,
        reason="Respondió.",
    )

    res = evaluate_abstention(llm, _case(False), "Sí, tenemos 12 cuotas.")
    assert res.abstained is False
    assert res.passed is False


def test_eval_judge_particiona_respondible_vs_oos():
    llm = MagicMock()
    structured = MagicMock()
    llm.with_structured_output.return_value = structured
    embeddings = MagicMock()
    embeddings.embed_documents.return_value = [[1.0, 0.0]] * 4

    structured.invoke.side_effect = [
        ContextRecallLLMOutput(
            claims=[ClaimAssessment(claim="c1", supported=True, reason="ok")]
        ),
        FaithfulnessLLMOutput(
            claims=[ClaimAssessment(claim="c2", supported=True, reason="ok")]
        ),
        AnswerRelevanceLLMOutput(
            noncommittal=False,
            questions=["¿P1?", "¿P2?", "¿P3?"],
        ),
    ]
    judge = EvalJudge(llm, embeddings)
    ans_res = judge.evaluate_case(_case(True), "Resp", "Ctx")
    assert ans_res["context_recall"].score == 1.0
    assert ans_res["faithfulness"].score == 1.0
    assert ans_res["answer_relevance"].score == 1.0
    assert ans_res["abstention"] is None

    structured.invoke.side_effect = [
        AbstentionResult(abstained=True, passed=True, reason="Se abstuvo.")
    ]
    oos_res = judge.evaluate_case(_case(False), "No tengo información.", "")
    assert oos_res["context_recall"] is None
    assert oos_res["faithfulness"] is None
    assert oos_res["answer_relevance"] is None
    assert oos_res["abstention"].passed is True


def test_invoke_with_retry_429_retry_after_y_fallo_rapido(caplog):
    req = httpx.Request("POST", "https://api.example.com")
    err_429 = httpx.HTTPStatusError(
        "rate limit",
        request=req,
        response=httpx.Response(429, headers={"Retry-After": "4"}, request=req),
    )
    sleeps: list[float] = []
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise err_429
        return "ok"

    assert invoke_with_retry(flaky, label="CASO-01:test", sleep_fn=sleeps.append) == "ok"
    assert sleeps == [4.0]

    sleeps.clear()
    with pytest.raises(RuntimeError, match="boom"):
        invoke_with_retry(
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            label="CASO-01:fatal",
            sleep_fn=sleeps.append,
        )
    assert sleeps == []

    with caplog.at_level(logging.ERROR):
        with pytest.raises(JudgeOutputError):
            invoke_with_retry(
                lambda: (_ for _ in ()).throw(JudgeOutputError("incompleto")),
                label="CASO-01:exhausted",
                max_attempts=3,
                sleep_fn=sleeps.append,
                jitter_fn=lambda a, b: 0.0,
            )
    assert sleeps == [1.0, 2.0]
    assert "3/3" in caplog.text
    assert "CASO-01:exhausted" in caplog.text

    # ValidationError también es reintentable
    attempts = {"n": 0}

    def bad_then_ok():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ValidationError.from_exception_data("ContextRecallLLMOutput", [])
        return "ok"

    sleeps.clear()
    assert invoke_with_retry(
        bad_then_ok,
        label="CASO-01:val",
        sleep_fn=sleeps.append,
        jitter_fn=lambda a, b: 0.0,
    ) == "ok"
    assert sleeps == [1.0]
