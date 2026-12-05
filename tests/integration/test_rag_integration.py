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
        assert response.json() == {"response": "Ofrecemos muebles de diseño artesanal."}
        mock_get_model.return_value.invoke.assert_called_once()

    def test_chat_rechaza_proveedor_invalido_y_ollama_deshabilitado(self, integration_client):
        invalid = integration_client.post(
            "/api/chat",
            json={"question": "Hola", "model_provider": "desconocido", "api_key": ""},
        )
        assert invalid.status_code == 422

        with patch("app.main.settings.enable_ollama", False):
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
        assert response.json()["output"] == {"response": "Respuesta LangServe."}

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
