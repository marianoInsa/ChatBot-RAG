from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.services.chat_service import ChatTrace
from evals.models import ExpectedSource, GoldenCase
from evals.runner import _run_case, retrieved_sources


def test_retrieved_sources_convierte_pagina_metadata_a_pagina_visor():
    docs = [
        Document(
            page_content="contenido",
            metadata={"source": "/fixtures/corpus/catalogo.pdf", "page": 2},
        ),
        Document(
            page_content="contenido web",
            metadata={"source": "https://hermanos-jota-flame.vercel.app/contacto/", "page": None},
        ),
    ]

    sources = retrieved_sources(docs)

    assert sources[0].page == 3
    assert sources[1].page is None
    assert sources[0].source == "catalogo.pdf"
    assert sources[1].source == "https://hermanos-jota-flame.vercel.app/contacto"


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


def _golden_case() -> GoldenCase:
    return GoldenCase(
        id="catalogo-1",
        category="catalogo",
        answerable=True,
        question="¿Tienen sillas de madera?",
        reference_answer="Sí, hay sillas de madera en el catálogo.",
        expected_sources=[ExpectedSource(source="catalogo.pdf", page=3)],
    )


def test_run_case_registra_error_del_generador_y_no_llama_al_juez():
    service = MagicMock()
    service.chat.side_effect = RuntimeError("boom")
    judge = MagicMock()

    result = _run_case(service, judge, _golden_case())

    assert result.error == "RuntimeError: boom"
    assert result.verdict is None
    assert result.retrieved == []
    judge.invoke.assert_not_called()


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
    judge.invoke.side_effect = RuntimeError("judge boom")

    result = _run_case(service, judge, _golden_case())

    assert result.judge_error == "RuntimeError: judge boom"
    assert result.verdict is None
    assert result.answer == trace.response
    assert result.context == trace.context
    assert result.retrieved == [ExpectedSource(source="catalogo.pdf", page=3)]


def test_run_case_evalua_exact_retrieval_sobre_contexto_truncado():
    from evals.exact_retrieval import ExactCaseCriteria
    from evals.models import Verdict

    trace = ChatTrace(
        response="Las sillas son apilables.",
        documents=[
            Document(
                page_content="Sillas Córdoba apilables.",
                metadata={"source": "catalogo.md"},
            )
        ],
        context="Sillas Córdoba apilables.",
    )
    service = MagicMock()
    service.chat.return_value = trace
    judge = MagicMock()
    judge.invoke.return_value = Verdict(
        accuracy="correct",
        groundedness="supported",
        abstained=False,
        reason="ok",
    )
    criteria = ExactCaseCriteria(
        case_id="catalogo-1",
        required_groups=[["Sillas Córdoba"], ["apilables"]],
    )

    result = _run_case(service, judge, _golden_case(), exact_criteria=criteria)

    assert result.exact_retrieval_pass is True
    assert result.evidence_recall == 1.0
    assert result.missing_evidence_groups == []


def test_run_case_reintenta_error_429_del_generador_con_try_again():
    from evals.models import Verdict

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
    judge.invoke.return_value = Verdict(
        accuracy="correct",
        groundedness="supported",
        abstained=False,
        reason="ok",
    )
    sleeps: list[float] = []

    result = _run_case(service, judge, _golden_case(), sleep_fn=sleeps.append)

    assert result.error is None
    assert result.answer == "Hay sillas."
    assert service.chat.call_count == 2
    assert sleeps == [1.0]
