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
        mock_settings.service_api_token = ""
        mock_settings.rate_limit_enabled = True
        mock_settings.rate_limit_window_seconds = 60
        mock_settings.rate_limit_public_requests = 20
        mock_settings.rate_limit_service_requests = 60
        mock_settings.rate_limit_service_client_requests = 20
        mock_settings.rate_limit_max_clients = 10000
        mock_settings.trust_proxy_headers = True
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
    from app.main import app, rate_limit_service
    rate_limit_service.reset()
    with TestClient(app) as c:
        yield c
    rate_limit_service.reset()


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

    @patch("app.main.ChatService")
    @patch("app.main.get_chat_model")
    def test_rag_chain_nunca_usa_claves_de_servidor_y_rechaza_auto(
        self, mock_get_model, mock_chat_svc_class, client, mock_app_dependencies
    ):
        import app.main as main_module
        main_module.vector_store = mock_app_dependencies["vector_store"]

        mock_get_model.return_value = MagicMock()
        mock_svc = MagicMock()
        mock_svc.chat.return_value = ChatTrace(
            response="OK", documents=[], context="", sources=[], provider_used="groq"
        )
        mock_chat_svc_class.return_value = mock_svc

        from app.main import rag_chain
        rag_chain({"question": "Hola", "model_provider": "groq", "api_key": "user-key"})
        mock_get_model.assert_called_with(
            chat_model="groq", user_api_key="user-key", allow_server_key=False
        )

        with pytest.raises(ValueError, match="auto"):
            rag_chain({"question": "Hola", "model_provider": "auto", "api_key": ""})


class TestServiceAuthAndAutoMode:
    """Tests para autenticación S2S, modo auto, validación, rate limit, CORS y no bloqueo."""

    @patch("app.main.ChatService")
    @patch("app.main.get_chat_model")
    def test_sin_token_fuerza_allow_server_key_false(
        self, mock_get_model, mock_chat_svc_class, client
    ):
        mock_get_model.return_value = MagicMock()
        mock_svc = MagicMock()
        mock_svc.chat.return_value = ChatTrace(
            response="OK", documents=[], context="", sources=[], provider_used="groq"
        )
        mock_chat_svc_class.return_value = mock_svc

        res = client.post(
            "/api/chat",
            json={"question": "Hola", "model_provider": "groq", "api_key": "user-k"},
        )
        assert res.status_code == 200
        mock_get_model.assert_called_once_with(
            chat_model="groq", user_api_key="user-k", allow_server_key=False
        )

    def test_token_invalido_retorna_401_sin_filtrar_token_en_logs(
        self, client, mock_app_dependencies, caplog
    ):
        mock_app_dependencies["settings"].service_api_token = "expected-secret"
        secret_attempt = "wrong-secret-token-xyz"

        with caplog.at_level("WARNING"):
            res = client.post(
                "/api/chat",
                headers={"X-Service-Token": secret_attempt},
                json={"question": "Hola", "model_provider": "auto", "api_key": ""},
            )

        assert res.status_code == 401
        assert secret_attempt not in caplog.text
        assert "expected-secret" not in caplog.text

    def test_auto_sin_token_retorna_401(self, client, mock_app_dependencies):
        mock_app_dependencies["settings"].service_api_token = "expected-secret"
        res = client.post(
            "/api/chat",
            json={"question": "Hola", "model_provider": "auto", "api_key": ""},
        )
        assert res.status_code == 401

    @patch("app.main.ChatService")
    @patch("app.main.get_auto_chat_models")
    def test_auto_autenticado_conmuta_groq_a_gemini(
        self, mock_auto_models, mock_chat_svc_class, client, mock_app_dependencies
    ):
        mock_app_dependencies["settings"].service_api_token = "s2s-secret"
        mock_auto_models.return_value = [("groq", MagicMock()), ("gemini", MagicMock())]

        mock_svc = MagicMock()
        mock_svc.chat_with_fallback.return_value = ChatTrace(
            response="Respuesta por respaldo Gemini.",
            documents=[],
            context="",
            sources=[],
            provider_used="gemini",
        )
        mock_chat_svc_class.return_value = mock_svc

        res = client.post(
            "/api/chat",
            headers={"X-Service-Token": "s2s-secret"},
            json={
                "question": "¿Cuánto cuesta?",
                "model_provider": "auto",
                "history": [{"role": "user", "content": "Butaca Mendoza"}],
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["response"] == "Respuesta por respaldo Gemini."
        assert data["provider_used"] == "gemini"

    @patch("app.main.get_auto_chat_models")
    def test_auto_sin_candidatos_retorna_503(
        self, mock_auto_models, client, mock_app_dependencies
    ):
        mock_app_dependencies["settings"].service_api_token = "s2s-secret"
        mock_auto_models.return_value = []

        res = client.post(
            "/api/chat",
            headers={"X-Service-Token": "s2s-secret"},
            json={"question": "Hola", "model_provider": "auto"},
        )
        assert res.status_code == 503

    def test_validacion_estricta_entrada_422(self, client):
        assert client.post("/api/chat", json={"question": "   ", "model_provider": "gemini"}).status_code == 422
        assert client.post("/api/chat", json={"question": "a" * 1001, "model_provider": "gemini"}).status_code == 422
        too_many = [{"role": "user", "content": "hola"} for _ in range(11)]
        assert client.post("/api/chat", json={"question": "Hola", "history": too_many}).status_code == 422
        assert client.post(
            "/api/chat",
            json={"question": "Hola", "history": [{"role": "user", "content": "   "}]},
        ).status_code == 422

    @patch("app.main.ChatService")
    @patch("app.main.get_chat_model")
    def test_rate_limit_publico_y_ultimo_hop_xff_y_health_exento(
        self, mock_get_model, mock_chat_svc_class, client, mock_app_dependencies
    ):
        mock_app_dependencies["settings"].rate_limit_public_requests = 2
        mock_get_model.return_value = MagicMock()
        mock_svc = MagicMock()
        mock_svc.chat.return_value = ChatTrace(
            response="OK", documents=[], context="", sources=[], provider_used="gemini"
        )
        mock_chat_svc_class.return_value = mock_svc

        # Incluso si el atacante cambia la primera IP de XFF, el último hop (proxy real) manda.
        for spoofed in ("10.0.0.1, 203.0.113.5", "10.0.0.2, 203.0.113.5"):
            res = client.post(
                "/api/chat",
                headers={"X-Forwarded-For": spoofed},
                json={"question": "Hola", "model_provider": "gemini", "api_key": "k"},
            )
            assert res.status_code == 200

        blocked = client.post(
            "/api/chat",
            headers={"X-Forwarded-For": "10.0.0.3, 203.0.113.5"},
            json={"question": "Hola", "model_provider": "gemini", "api_key": "k"},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) >= 1

        # /health y / siguen exentos de rate limiting
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200

    @patch("app.main.ChatService")
    @patch("app.main.get_auto_chat_models")
    def test_rate_limit_servicio_aisla_por_x_client_id(
        self, mock_auto_models, mock_chat_svc_class, client, mock_app_dependencies
    ):
        mock_app_dependencies["settings"].service_api_token = "s2s-secret"
        mock_app_dependencies["settings"].rate_limit_service_requests = 10
        mock_app_dependencies["settings"].rate_limit_service_client_requests = 1
        mock_auto_models.return_value = [("groq", MagicMock())]

        mock_svc = MagicMock()
        mock_svc.chat_with_fallback.return_value = ChatTrace(
            response="OK", documents=[], context="", sources=[], provider_used="groq"
        )
        mock_chat_svc_class.return_value = mock_svc

        r1 = client.post(
            "/api/chat",
            headers={"X-Service-Token": "s2s-secret", "X-Client-Id": "sess-a"},
            json={"question": "Hola", "model_provider": "auto"},
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/api/chat",
            headers={"X-Service-Token": "s2s-secret", "X-Client-Id": "sess-a"},
            json={"question": "Hola", "model_provider": "auto"},
        )
        assert r2.status_code == 429

        # Otro visitante mantiene su propia cuota
        r3 = client.post(
            "/api/chat",
            headers={"X-Service-Token": "s2s-secret", "X-Client-Id": "sess-b"},
            json={"question": "Hola", "model_provider": "auto"},
        )
        assert r3.status_code == 200

    @patch("app.main.ChatService")
    @patch("app.main.get_auto_chat_models")
    def test_rate_limit_servicio_cliente_abusivo_no_bloquea_a_otro_cliente(
        self, mock_auto_models, mock_chat_svc_class, client, mock_app_dependencies
    ):
        mock_app_dependencies["settings"].service_api_token = "s2s-secret"
        mock_app_dependencies["settings"].rate_limit_service_requests = 3
        mock_app_dependencies["settings"].rate_limit_service_client_requests = 1
        mock_auto_models.return_value = [("groq", MagicMock())]

        mock_svc = MagicMock()
        mock_svc.chat_with_fallback.return_value = ChatTrace(
            response="OK", documents=[], context="", sources=[], provider_used="groq"
        )
        mock_chat_svc_class.return_value = mock_svc

        first = client.post(
            "/api/chat",
            headers={"X-Service-Token": "s2s-secret", "X-Client-Id": "sess-abusive"},
            json={"question": "Hola", "model_provider": "auto"},
        )
        assert first.status_code == 200

        for _ in range(3):
            rejected = client.post(
                "/api/chat",
                headers={"X-Service-Token": "s2s-secret", "X-Client-Id": "sess-abusive"},
                json={"question": "Hola", "model_provider": "auto"},
            )
            assert rejected.status_code == 429

        legit = client.post(
            "/api/chat",
            headers={"X-Service-Token": "s2s-secret", "X-Client-Id": "sess-legit"},
            json={"question": "Hola", "model_provider": "auto"},
        )
        assert legit.status_code == 200

    @patch("app.main.ChatService")
    @patch("app.main.get_chat_model")
    def test_langserve_rag_invoke_y_batch_respetan_rate_limit_publico_compartido(
        self, mock_get_model, mock_chat_svc_class, client, mock_app_dependencies
    ):
        mock_app_dependencies["settings"].rate_limit_public_requests = 2
        mock_get_model.return_value = MagicMock()

        mock_svc = MagicMock()
        mock_svc.chat.return_value = ChatTrace(
            response="OK", documents=[], context="", sources=[], provider_used="gemini"
        )
        mock_chat_svc_class.return_value = mock_svc

        shared_ip_headers = {"X-Forwarded-For": "203.0.113.9"}

        r1 = client.post(
            "/api/chat",
            headers=shared_ip_headers,
            json={"question": "Hola", "model_provider": "gemini", "api_key": "k"},
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/rag/invoke",
            headers=shared_ip_headers,
            json={"input": {"question": "Hola", "model_provider": "gemini", "api_key": "k"}},
        )
        assert r2.status_code == 200

        blocked_invoke = client.post(
            "/rag/invoke",
            headers=shared_ip_headers,
            json={"input": {"question": "Hola", "model_provider": "gemini", "api_key": "k"}},
        )
        assert blocked_invoke.status_code == 429
        assert int(blocked_invoke.headers["retry-after"]) >= 1

        blocked_batch = client.post(
            "/rag/batch",
            headers=shared_ip_headers,
            json={"inputs": [{"question": "Hola", "model_provider": "gemini", "api_key": "k"}]},
        )
        assert blocked_batch.status_code == 429
        assert int(blocked_batch.headers["retry-after"]) >= 1

    def test_cors_excluye_headers_s2s_explicitamente(self, client):
        preflight = client.options(
            "/api/chat",
            headers={
                "Origin": "https://chatbot-rag-ui.streamlit.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-Service-Token, X-Client-Id",
            },
        )
        allowed_headers = preflight.headers.get("access-control-allow-headers", "").lower()
        assert "x-service-token" not in allowed_headers
        assert "x-client-id" not in allowed_headers

    @pytest.mark.asyncio
    async def test_chat_no_bloquea_sonda_health_concurrente(self, mock_app_dependencies):
        import asyncio
        import threading
        import httpx
        import app.main as main_module

        main_module.rate_limit_service.reset()
        main_module.vector_store = mock_app_dependencies["vector_store"]

        started = threading.Event()
        release = threading.Event()

        def slow_chat(*args, **kwargs):
            started.set()
            release.wait(timeout=2.0)
            return ChatTrace(
                response="Listo", documents=[], context="", sources=[], provider_used="gemini"
            )

        with patch("app.main.get_chat_model", return_value=MagicMock()), \
             patch("app.main.ChatService") as mock_chat_svc_class:
            mock_svc = MagicMock()
            mock_svc.chat.side_effect = slow_chat
            mock_chat_svc_class.return_value = mock_svc

            transport = httpx.ASGITransport(app=main_module.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                chat_task = asyncio.create_task(
                    ac.post(
                        "/api/chat",
                        json={"question": "Hola", "model_provider": "gemini", "api_key": "k"},
                    )
                )
                while not started.is_set():
                    await asyncio.sleep(0.01)

                health_res = await asyncio.wait_for(ac.get("/health"), timeout=0.5)
                assert health_res.status_code == 200

                release.set()
                chat_res = await chat_task
                assert chat_res.status_code == 200


class TestRetrieverServiceLifecycleAndReuse:
    """Tests para warm-up y reutilización de RetrieverService en app/main.py."""

    def test_lifespan_inicializa_y_calienta_retriever_service(self, client, mock_app_dependencies):
        import app.main as main_module
        from app.services.retriever_service import RetrieverService

        assert isinstance(main_module.retriever_service, RetrieverService)
        assert main_module.retriever_service.vector_store is mock_app_dependencies["vector_store"]
        mock_app_dependencies["vector_store"].as_retriever.assert_called_once()

    def test_lifespan_limpia_estado_si_falla_carga(self, mock_app_dependencies):
        import app.main as main_module

        mock_app_dependencies["data_service"].load_vector_store.side_effect = RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            with TestClient(main_module.app):
                pass

        assert main_module.vector_store is None
        assert main_module.retriever_service is None

    @patch("app.main.ChatService")
    @patch("app.main.get_auto_chat_models")
    @patch("app.main.get_chat_model")
    def test_endpoints_y_rag_chain_reutilizan_retriever_service_compartido(
        self,
        mock_get_model,
        mock_auto_models,
        mock_chat_svc_class,
        client,
        mock_app_dependencies,
    ):
        import app.main as main_module

        mock_app_dependencies["settings"].service_api_token = "s2s-secret"
        mock_get_model.return_value = MagicMock()
        mock_auto_models.return_value = [("groq", MagicMock())]

        mock_svc = MagicMock()
        mock_svc.chat.return_value = ChatTrace(
            response="OK", documents=[], context="", sources=[], provider_used="gemini"
        )
        mock_svc.chat_with_fallback.return_value = ChatTrace(
            response="OK", documents=[], context="", sources=[], provider_used="groq"
        )
        mock_chat_svc_class.return_value = mock_svc

        r1 = client.post(
            "/api/chat",
            json={"question": "Hola", "model_provider": "gemini", "api_key": "user-key"},
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/api/chat",
            headers={"X-Service-Token": "s2s-secret"},
            json={"question": "Hola", "model_provider": "auto"},
        )
        assert r2.status_code == 200

        main_module.rag_chain({"question": "Hola", "model_provider": "groq", "api_key": "user-key"})

        assert mock_chat_svc_class.call_count == 3
        for call in mock_chat_svc_class.call_args_list:
            assert call.kwargs.get("retriever_service") is main_module.retriever_service

    def test_resolve_retriever_service_retorna_none_si_vector_store_cambia(
        self, client, mock_app_dependencies
    ):
        import app.main as main_module

        assert main_module._resolve_retriever_service(MagicMock()) is None
        assert (
            main_module._resolve_retriever_service(main_module.vector_store)
            is main_module.retriever_service
        )
