from unittest.mock import MagicMock

from langchain_core.documents import Document
import pytest

from app.services.chat_service import ChatTrace
from evals.models import (
    AbstentionResult,
    AnswerRelevanceResult,
    ClaimAssessment,
    ContextRecallResult,
    ExpectedSource,
    FaithfulnessResult,
    GoldenCase,
)
from evals.runner import _run_case, build_parser, retrieved_sources, run


def test_retrieved_sources_convierte_pagina_metadata_a_pagina_visor():
    docs = [
        Document(
            page_content="contenido",
            metadata={"source": "/fixtures/corpus/catalogo.pdf", "page": 2},
        ),
        Document(
            page_content="contenido web",
            metadata={
                "source": "https://www.andreani.com/preguntas-frecuentes/",
                "page": None,
            },
        ),
    ]

    sources = retrieved_sources(docs)

    assert sources[0].page == 3
    assert sources[1].page is None
    assert sources[0].source == "catalogo.pdf"
    assert sources[1].source == "https://www.andreani.com/preguntas-frecuentes"


def test_retrieved_sources_marca_fuente_desconocida_si_falta_metadata():
    sources = retrieved_sources([Document(page_content="contenido", metadata={})])
    assert sources == [ExpectedSource(source="unknown")]


def test_retrieved_sources_normaliza_separadores_de_windows():
    sources = retrieved_sources(
        [
            Document(
                page_content="contenido",
                metadata={"source": r"C:\corpus\catalogo.pdf"},
            )
        ]
    )
    assert sources == [ExpectedSource(source="catalogo.pdf")]


def _golden_case(answerable: bool = True) -> GoldenCase:
    return GoldenCase(
        id="CASO-01" if answerable else "OOS-01",
        category="catalogo" if answerable else "fuera_de_alcance",
        answerable=answerable,
        question="¿Tienen sillas de madera?",
        reference_answer="Sí, hay sillas de madera en el catálogo.",
        expected_sources=[ExpectedSource(source="catalogo.pdf", page=3)] if answerable else [],
    )


def test_run_case_registra_error_del_generador_y_no_llama_al_juez():
    service = MagicMock()
    service.chat.side_effect = RuntimeError("boom")
    judge = MagicMock()

    result = _run_case(service, judge, _golden_case())

    assert result.error == "RuntimeError: boom"
    assert result.context_recall is None
    assert result.retrieved == []
    judge.evaluate_case.assert_not_called()


def test_run_case_registra_error_del_juez_y_conserva_la_respuesta():
    trace = ChatTrace(
        response="Hay sillas de madera.",
        documents=[
            Document(
                page_content="Silla de madera",
                metadata={"source": r"C:\corpus\catalogo.pdf", "page": 2},
            )
        ],
        context="Silla de madera disponible.",
    )
    service = MagicMock()
    service.chat.return_value = trace
    judge = MagicMock()
    judge.evaluate_case.side_effect = RuntimeError("judge boom")

    result = _run_case(service, judge, _golden_case())

    assert result.judge_error == "RuntimeError: judge boom"
    assert result.context_recall is None
    assert result.answer == trace.response
    assert result.context == trace.context
    assert result.retrieved == [ExpectedSource(source="catalogo.pdf", page=3)]


def test_run_case_respondible_y_oos():
    trace = ChatTrace(
        response="Hay sillas.",
        documents=[Document(page_content="Silla", metadata={"source": "catalogo.md"})],
        context="Silla",
    )
    service = MagicMock()
    service.chat.return_value = trace
    judge = MagicMock()
    claim = ClaimAssessment(claim="Hay sillas", supported=True, reason="ok")
    judge.evaluate_case.return_value = {
        "context_recall": ContextRecallResult(claims=[claim], score=1.0),
        "faithfulness": FaithfulnessResult(claims=[claim], score=1.0),
        "answer_relevance": AnswerRelevanceResult(
            noncommittal=False,
            generated_questions=["¿Hay sillas?", "¿Venden sillas?", "¿Tienen sillas?"],
            similarities=[0.9, 0.85, 0.95],
            score=0.9,
        ),
        "abstention": None,
    }

    res_ans = _run_case(service, judge, _golden_case(True))
    assert res_ans.context_recall.score == 1.0
    assert res_ans.faithfulness.score == 1.0
    assert res_ans.answer_relevance.score == 0.9
    assert res_ans.abstention is None

    judge.evaluate_case.return_value = {
        "context_recall": None,
        "faithfulness": None,
        "answer_relevance": None,
        "abstention": AbstentionResult(abstained=True, passed=True, reason="ok"),
    }
    res_oos = _run_case(service, judge, _golden_case(False))
    assert res_oos.context_recall is None
    assert res_oos.abstention.passed is True


def test_run_case_reintenta_error_429_del_generador_con_try_again():
    trace = ChatTrace(
        response="Hay sillas.",
        documents=[Document(page_content="Silla", metadata={"source": "catalogo.md"})],
        context="Silla",
    )
    service = MagicMock()
    service.chat.side_effect = [
        RuntimeError("RateLimitError: 429 Please try again in 500ms."),
        trace,
    ]
    judge = MagicMock()
    judge.evaluate_case.return_value = {
        "context_recall": None,
        "faithfulness": None,
        "answer_relevance": None,
        "abstention": AbstentionResult(abstained=True, passed=True, reason="ok"),
    }
    sleeps: list[float] = []

    result = _run_case(service, judge, _golden_case(False), sleep_fn=sleeps.append)

    assert result.error is None
    assert result.answer == "Hay sillas."
    assert service.chat.call_count == 2
    assert sleeps == [1.0]


def test_parser_defaults_y_rechazo_mismo_proveedor():
    args = build_parser().parse_args([])
    assert args.generator == "groq"
    assert args.judge == "gemini"
    assert args.embeddings == "gemini"
    assert args.answer_relevance_n == 3
    assert args.sleep == 1.0

    args_hf = build_parser().parse_args(["--embeddings", "hf", "--sleep", "0"])
    assert args_hf.embeddings == "hf"
    assert args_hf.sleep == 0.0

    same = build_parser().parse_args(["--generator", "gemini", "--judge", "gemini"])
    with pytest.raises(SystemExit, match="proveedores distintos"):
        run(same)
