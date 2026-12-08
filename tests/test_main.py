"""Tests para app/main.py — endpoints FastAPI."""
from unittest.mock import patch, MagicMock
import pytest
from fastapi.testclient import TestClient

from app.models.chat_models import SourceReference
from app.services.chat_service import ChatTrace


@pytest.fixture
def mock_app_dependencies():
    """Mock de todas las dependencias externas antes de importar app."""
    with patch("app.main.get_embeddings") as mock_emb, \
         patch("app.main.DataIngestionService") as mock_data_svc, \
         patch("app.main.get_settings") as mock_get_settings:

        mock_settings = MagicMock()
        mock_settings.enable_ollama = False
        mock_settings.port = 8000
        mock_get_settings.return_value = mock_settings

        mock_embeddings = MagicMock()
        mock_emb.return_value = mock_embeddings

        mock_vs = MagicMock()
        mock_vs.index = MagicMock()
        mock_vs.index.ntotal = 10
        mock_vs.as_retriever.return_value = MagicMock()

        mock_service = MagicMock()
        mock_service.load_vector_store.return_value = mock_vs
        mock_data_svc.return_value = mock_service

        yield {
            "embeddings": mock_embeddings,
            "vector_store": mock_vs,
            "data_service": mock_service,
            "settings": mock_settings,
        }


@pytest.fixture
def client(mock_app_dependencies):
    """TestClient de FastAPI con dependencias mockeadas."""
    from app.main import app
    with TestClient(app) as c:
        yield c


class TestHealthCheck:
    """Tests para el endpoint GET /."""

    def test_health_check_retorna_ok(self, client):
        """GET / debe retornar status ok."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "service" in data

    def test_health_endpoint_retorna_200_con_vector_store(self, client, mock_app_dependencies):
        """GET /health debe retornar 200 cuando vector_store está cargado."""
        import app.main as main_module
        main_module.vector_store = mock_app_dependencies["vector_store"]

        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["vector_store"] == "loaded"
        assert data["chunks"] == 10

    def test_health_endpoint_retorna_503_sin_vector_store(self, client):
        """GET /health debe retornar 503 si vector_store no está disponible."""
        import app.main as main_module
        main_module.vector_store = None

        response = client.get("/health")
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "degraded"
        assert data["vector_store"] == "unavailable"
        assert data["chunks"] == 0


class TestChatEndpoint:
    """Tests para el endpoint POST /api/chat."""

    @patch("app.main.ChatService")
    @patch("app.main.get_chat_model")
    def test_chat_exitoso(self, mock_get_model, mock_chat_svc_class, client):
        """Debe retornar respuesta exitosa con modelo válido."""
        mock_model = MagicMock()
        mock_get_model.return_value = mock_model

        mock_chat_svc = MagicMock()
        mock_chat_svc.chat.return_value = ChatTrace(
            response="Respuesta de prueba.",
            documents=[],
            context="",
            sources=[
                SourceReference(
                    source="catalogo.md",
                    source_type="markdown",
                    page=None,
                    title="catalogo",
                )
            ],
        )
        mock_chat_svc_class.return_value = mock_chat_svc

        response = client.post("/api/chat", json={
            "question": "¿Qué productos tienen?",
            "model_provider": "gemini",
            "api_key": "fake-key"
        })

        assert response.status_code == 200
        payload = response.json()
        assert payload["response"] == "Respuesta de prueba."
        assert payload["sources"] == [
            {
                "source": "catalogo.md",
                "source_type": "markdown",
                "page": None,
                "title": "catalogo",
            }
        ]

    def test_ollama_deshabilitado(self, client, mock_app_dependencies):
        """Debe retornar 400 si se pide ollama y está deshabilitado."""
        mock_app_dependencies["settings"].enable_ollama = False

        response = client.post("/api/chat", json={
            "question": "Hola",
            "model_provider": "ollama",
            "api_key": ""
        })

        assert response.status_code == 400
        assert "Ollama" in response.json()["detail"]

    @patch("app.main.get_chat_model")
    def test_modelo_invalido(self, mock_get_model, client):
        """Debe retornar 400 si el modelo no se puede inicializar."""
        mock_get_model.return_value = None

        response = client.post("/api/chat", json={
            "question": "Hola",
            "model_provider": "gemini",
            "api_key": ""
        })

        assert response.status_code == 400

    @patch("app.main.ChatService")
    @patch("app.main.get_chat_model")
    def test_error_inesperado_retorna_500_generico(self, mock_get_model, mock_chat_svc_class, client):
        """Debe retornar 500 sin filtrar detalles internos de la excepción."""
        mock_get_model.return_value = MagicMock()
        mock_chat_svc = MagicMock()
        mock_chat_svc.chat.side_effect = RuntimeError("secret-internal-stack-info")
        mock_chat_svc_class.return_value = mock_chat_svc

        response = client.post("/api/chat", json={
            "question": "Hola",
            "model_provider": "gemini",
            "api_key": "fake-key"
        })

        assert response.status_code == 500
        detail = response.json()["detail"]
        assert detail == "Error interno del servidor."
        assert "secret-internal-stack-info" not in detail

    def test_cors_permite_origen_configurado_y_rechaza_no_autorizado(self, client):
        """OPTIONS /api/chat refleja origen permitido y omite orígenes no autorizados."""
        allowed = client.options(
            "/api/chat",
            headers={
                "Origin": "https://chatbot-rag-ui.streamlit.app",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert allowed.headers.get("access-control-allow-origin") == "https://chatbot-rag-ui.streamlit.app"

        disallowed = client.options(
            "/api/chat",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in disallowed.headers


class TestRagChain:
    """Tests para la función rag_chain."""

    @patch("app.main.ChatService")
    @patch("app.main.get_chat_model")
    def test_rag_chain_con_dict(self, mock_get_model, mock_chat_svc_class, client, mock_app_dependencies):
        """rag_chain debe funcionar con input de tipo dict."""
        import app.main as main_module
        main_module.vector_store = mock_app_dependencies["vector_store"]

        mock_model = MagicMock()
        mock_get_model.return_value = mock_model

        mock_svc = MagicMock()
        mock_svc.chat.return_value = ChatTrace(
            response="Respuesta RAG",
            documents=[],
            context="",
            sources=[
                SourceReference(
                    source="politica-de-envios.pdf",
                    source_type="pdf",
                    page=2,
                    title="Política de Envíos",
                )
            ],
        )
        mock_chat_svc_class.return_value = mock_svc

        from app.main import rag_chain
        result = rag_chain({
            "question": "¿Horarios?",
            "model_provider": "gemini",
            "api_key": "key"
        })

        assert result.response == "Respuesta RAG"
        assert len(result.sources) == 1
        assert result.sources[0].source == "politica-de-envios.pdf"
        assert result.sources[0].page == 2

    def test_rag_chain_sin_pregunta(self, client, mock_app_dependencies):
        """rag_chain debe lanzar ValueError si no hay pregunta."""
        import app.main as main_module
        main_module.vector_store = mock_app_dependencies["vector_store"]

        from app.main import rag_chain
        with pytest.raises(ValueError, match="No se proporcionó una pregunta"):
            rag_chain({"question": "", "model_provider": "gemini", "api_key": ""})

    def test_rag_chain_sin_vector_store(self, client):
        """rag_chain debe lanzar RuntimeError si vector_store es None."""
        import app.main as main_module
        main_module.vector_store = None

        from app.main import rag_chain
        with pytest.raises(RuntimeError, match="Vector store no está disponible"):
            rag_chain({"question": "Hola", "model_provider": "gemini", "api_key": ""})
