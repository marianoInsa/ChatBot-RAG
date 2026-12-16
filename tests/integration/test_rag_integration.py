"""Tests de integración y regresión contra el índice FAISS real y contratos HTTP."""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.embedding_models.huggingface import get_huggingface_embeddings
from app.services.chat_service import ChatService
from app.services.data_service import DataIngestionService


@pytest.fixture(scope="module")
def real_vector_store():
    """Carga el índice FAISS versionado en modo solo lectura."""
    embeddings = get_huggingface_embeddings()
    return DataIngestionService(embeddings).load_vector_store()


@pytest.fixture(scope="module")
def integration_client():
    """TestClient con lifespan real (carga FAISS real sin llamar APIs externas)."""
    from app.main import app

    with TestClient(app) as client:
        yield client


def _fake_chat_model(answer: str = "Respuesta determinista de integración."):
    model = MagicMock()
    reply = MagicMock()
    reply.content = answer
    model.invoke.return_value = reply
    return model


@pytest.mark.integration
@pytest.mark.regression
class TestFaissRealIntegration:
    """Verifica la integridad del índice FAISS real y recuperación MMR."""

    def test_indice_faiss_cargado_con_dimension_esperada(self, real_vector_store):
        assert real_vector_store.index.ntotal > 0
        assert real_vector_store.index.d == 384

    def test_recuperacion_mmr_sobre_corpus_real(self, real_vector_store):
        service = ChatService(vector_store=real_vector_store, chat_model=_fake_chat_model())
        docs = service.retrieve("¿Qué productos ofrece Hermanos Jota?")
        assert len(docs) > 0
        assert all(doc.page_content.strip() for doc in docs)
        assert any("source" in doc.metadata for doc in docs)

    def test_indice_contiene_exactamente_9_fuentes_activas_con_chunks(self, real_vector_store):
        from collections import Counter
        from app.config.config import get_settings
        from evals.metrics import normalize_source

        settings = get_settings()
        docs = list(real_vector_store.docstore._dict.values())
        counts = Counter(normalize_source(doc.metadata.get("source", "unknown")) for doc in docs)
        expected = {p.name for p in settings.file_path.iterdir() if p.is_file()} | {
            normalize_source(url) for url in settings.urls
        }

        assert set(counts.keys()) == expected
        assert len(counts) == 9
        assert all(count > 0 for count in counts.values())

    def test_retrieval_fuentes_sobre_corpus_real_supera_umbrales(self, real_vector_store):
        from app.config.config import get_settings
        from evals.metrics import normalize_source
        from evals.models import ExpectedSource, load_golden_set
        from evals.runner import retrieved_sources

        def _matches(expected: ExpectedSource, retrieved: ExpectedSource) -> bool:
            if normalize_source(expected.source) != normalize_source(retrieved.source):
                return False
            if expected.page is None:
                return True
            return retrieved.page == expected.page

        settings = get_settings()
        service = ChatService(vector_store=real_vector_store, chat_model=_fake_chat_model())
        golden = load_golden_set()

        source_hits = 0
        for case in golden.cases:
            if not case.answerable:
                continue
            docs = service.retrieve(case.question)
            context = ChatService.format_docs(docs)[: settings.max_context_length]
            assert context.strip(), f"{case.id} devolvió contexto vacío"
            candidates = retrieved_sources(docs)
            hit = any(
                _matches(expected, candidate)
                for expected in case.expected_sources
                for candidate in candidates
            )
            source_hits += int(hit)

        assert source_hits >= 11

    def test_casos_solapados_mantienen_retrieval_exacto(self, real_vector_store):
        from app.config.config import get_settings
        from evals.metrics import normalize_source
        from evals.models import load_golden_set
        from evals.runner import retrieved_sources

        settings = get_settings()
        service = ChatService(vector_store=real_vector_store, chat_model=_fake_chat_model())
        golden_by_id = {c.id: c for c in load_golden_set().cases}
        expected_anchors = {
            "MAR-06": ("30%", "36,6%"),
            "MAR-07": ("herencia viva", "10 años"),
            "WEB-04": ("maquillaje", "alcohol"),
        }

        for case_id, anchors in expected_anchors.items():
            case = golden_by_id[case_id]
            docs = service.retrieve(case.question)
            context = ChatService.format_docs(docs)[: settings.max_context_length].lower()
            candidates = retrieved_sources(docs)
            expected_sources = {normalize_source(src.source) for src in case.expected_sources}
            assert any(
                normalize_source(cand.source) in expected_sources for cand in candidates
            ), f"{case_id} no recuperó ninguna fuente esperada"
            for anchor in anchors:
                assert anchor in context, f"{case_id} perdió el ancla '{anchor}' en contexto"

    def test_sin_url_rota_vercel_en_corpus_ui_e_indice(self, real_vector_store):
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[2]
        broken = "hermanos-jota-flame.vercel.app"
        assert broken not in (repo_root / "streamlit_app.py").read_text(encoding="utf-8")
        for md in (repo_root / "corpus").glob("*.md"):
            assert broken not in md.read_text(encoding="utf-8")
        for doc in real_vector_store.docstore._dict.values():
            assert broken not in doc.page_content
            assert broken not in str(doc.metadata.get("source", ""))

    def test_indice_sin_paths_absolutos(self, real_vector_store):
        import re

        abs_pattern = re.compile(r"(^[A-Za-z]:[/\\]|\\|^/app/|^/home/|^/Users/|^/tmp/)")
        for doc in real_vector_store.docstore._dict.values():
            source = doc.metadata.get("source", "")
            assert isinstance(source, str) and source
            assert not abs_pattern.search(source), f"Path absoluto detectado en índice: {source}"


@pytest.mark.integration
@pytest.mark.regression
class TestApiContractRegression:
    """Verifica contratos HTTP reales sobre FastAPI + FAISS real."""

    def test_root_y_health_responden_ok(self, integration_client):
        root = integration_client.get("/")
        assert root.status_code == 200
        assert root.json()["status"] == "ok"

        health = integration_client.get("/health")
        assert health.status_code == 200
        data = health.json()
        assert data["status"] == "ok"
        assert data["vector_store"] == "loaded"
        assert data["chunks"] > 0

    @patch("app.main.get_chat_model")
    def test_chat_end_to_end_con_llm_determinista(self, mock_get_model, integration_client):
        mock_get_model.return_value = _fake_chat_model("Ofrecemos muebles de diseño artesanal.")

        response = integration_client.post(
            "/api/chat",
            json={
                "question": "¿Qué productos ofrecen en Hermanos Jota?",
                "model_provider": "gemini",
                "api_key": "fake-key",
            },
        )

        assert response.status_code == 200
        payload = response.json()
        assert payload["response"] == "Ofrecemos muebles de diseño artesanal."
        assert 1 <= len(payload["sources"]) <= 5
        for src in payload["sources"]:
            assert "\\" not in src["source"]
            assert not src["source"].startswith(("/app/", "/home/", "/Users/", "/tmp/"))
        mock_get_model.return_value.invoke.assert_called_once()

    @patch("app.main.get_chat_model")
    def test_chat_abstencion_retorna_sources_vacio(self, mock_get_model, integration_client):
        mock_get_model.return_value = _fake_chat_model("No tengo información disponible sobre ese tema.")

        response = integration_client.post(
            "/api/chat",
            json={
                "question": "¿Venden electrodomésticos?",
                "model_provider": "gemini",
                "api_key": "fake-key",
            },
        )

        assert response.status_code == 200
        assert response.json()["sources"] == []

    def test_chat_rechaza_proveedor_invalido_y_ollama_deshabilitado(self, integration_client):
        from app.config.config import get_settings

        invalid = integration_client.post(
            "/api/chat",
            json={"question": "Hola", "model_provider": "desconocido", "api_key": ""},
        )
        assert invalid.status_code == 422

        disabled_ollama = get_settings().model_copy(update={"enable_ollama": False})
        with patch("app.main.get_settings", return_value=disabled_ollama):
            ollama = integration_client.post(
                "/api/chat",
                json={"question": "Hola", "model_provider": "ollama", "api_key": ""},
            )
            assert ollama.status_code == 400

    @patch("app.main.get_chat_model")
    def test_langserve_rag_invoke_contract(self, mock_get_model, integration_client):
        mock_get_model.return_value = _fake_chat_model("Respuesta LangServe.")

        response = integration_client.post(
            "/rag/invoke",
            json={
                "input": {
                    "question": "¿Hacen envíos?",
                    "model_provider": "groq",
                    "api_key": "fake-key",
                }
            },
        )

        assert response.status_code == 200
        output = response.json()["output"]
        assert output["response"] == "Respuesta LangServe."
        assert 1 <= len(output["sources"]) <= 5

    @patch("app.main.get_chat_model")
    def test_langserve_rag_invoke_rate_limit_retorna_429_con_retry_after(
        self, mock_get_model, integration_client
    ):
        from app.config.config import get_settings
        from app.main import rate_limit_service

        rate_limit_service.reset()
        mock_get_model.return_value = _fake_chat_model("Respuesta LangServe.")
        limited_settings = get_settings().model_copy(update={"rate_limit_public_requests": 2})
        headers = {"X-Forwarded-For": "198.51.100.42"}
        payload = {
            "input": {
                "question": "¿Hacen envíos?",
                "model_provider": "groq",
                "api_key": "fake-key",
            }
        }

        try:
            with patch("app.main.get_settings", return_value=limited_settings):
                assert integration_client.post("/rag/invoke", headers=headers, json=payload).status_code == 200
                assert integration_client.post("/rag/invoke", headers=headers, json=payload).status_code == 200
                blocked = integration_client.post("/rag/invoke", headers=headers, json=payload)
                assert blocked.status_code == 429
                assert int(blocked.headers["retry-after"]) >= 1
        finally:
            rate_limit_service.reset()

    def test_cors_permitido_y_bloqueado(self, integration_client):
        allowed = integration_client.options(
            "/api/chat",
            headers={
                "Origin": "https://chatbot-rag-ui.streamlit.app",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert allowed.headers.get("access-control-allow-origin") == "https://chatbot-rag-ui.streamlit.app"

        disallowed = integration_client.options(
            "/api/chat",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in disallowed.headers

    def test_chat_multiturno_seguimiento_recupera_contexto_real(
        self, integration_client
    ):
        from app.main import rate_limit_service

        rate_limit_service.reset()
        captured_contexts: list[str] = []

        def fake_invoke(messages):
            captured_contexts.append(str(messages))
            reply = MagicMock()
            reply.content = "La Butaca Mendoza está disponible según el catálogo."
            return reply

        fake_model = MagicMock()
        fake_model.invoke.side_effect = fake_invoke

        with patch("app.main.get_chat_model", return_value=fake_model):
            response = integration_client.post(
                "/api/chat",
                json={
                    "question": "¿Cuál es su precio?",
                    "model_provider": "gemini",
                    "api_key": "fake-key",
                    "history": [
                        {"role": "user", "content": "Contame sobre la Butaca Mendoza"},
                        {"role": "assistant", "content": "Es una butaca tapizada en bouclé."},
                    ],
                },
            )

        assert response.status_code == 200
        payload = response.json()
        assert any(src["source"] == "catalogo.md" for src in payload["sources"])
        assert "Butaca Mendoza" in captured_contexts[0]

    def test_s2s_auto_fallback_groq_a_gemini_sobre_indice_real(
        self, integration_client, monkeypatch
    ):
        from app.config.config import get_settings
        from app.main import rate_limit_service

        rate_limit_service.reset()
        monkeypatch.setenv("SERVICE_API_TOKEN", "integration-s2s-token")
        monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
        monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
        get_settings.cache_clear()

        failing_groq = MagicMock()
        failing_groq.invoke.side_effect = RuntimeError("groq down")
        ok_gemini = _fake_chat_model("Respuesta de respaldo Gemini.")

        try:
            with patch(
                "app.main.get_auto_chat_models",
                return_value=[("groq", failing_groq), ("gemini", ok_gemini)],
            ):
                response = integration_client.post(
                    "/api/chat",
                    headers={"X-Service-Token": "integration-s2s-token"},
                    json={"question": "¿Hacen envíos?", "model_provider": "auto"},
                )

            assert response.status_code == 200
            data = response.json()
            assert data["provider_used"] == "gemini"
            assert data["response"] == "Respuesta de respaldo Gemini."
            assert 1 <= len(data["sources"]) <= 5

            # Tráfico público sin token ni api_key no puede usar claves del servidor
            public_res = integration_client.post(
                "/api/chat",
                json={"question": "¿Hacen envíos?", "model_provider": "groq", "api_key": ""},
            )
            assert public_res.status_code == 400
        finally:
            get_settings.cache_clear()
