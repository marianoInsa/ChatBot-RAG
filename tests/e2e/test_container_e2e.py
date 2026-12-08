"""Tests E2E HTTP contra el contenedor productivo levantado por docker-compose.ci.yml."""
import os

import httpx
import pytest

BASE_URL = os.getenv("E2E_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


@pytest.mark.e2e
class TestContainerE2E:
    """Suite E2E contra el servicio HTTP real en contenedor."""

    def test_health_y_root_activos(self):
        with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
            health = client.get("/health")
            assert health.status_code == 200
            data = health.json()
            assert data["status"] == "ok"
            assert data["vector_store"] == "loaded"
            assert data["chunks"] > 0

            root = client.get("/")
            assert root.status_code == 200
            assert root.json()["status"] == "ok"

            docs = client.get("/docs")
            assert docs.status_code == 200

    def test_chat_validacion_contratos_sin_cuota_externa(self):
        with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
            ollama = client.post(
                "/api/chat",
                json={"question": "Hola", "model_provider": "ollama", "api_key": ""},
            )
            assert ollama.status_code == 400

            empty_key = client.post(
                "/api/chat",
                json={"question": "Hola", "model_provider": "gemini", "api_key": ""},
            )
            assert empty_key.status_code == 400

            invalid = client.post(
                "/api/chat",
                json={"question": "Hola", "model_provider": "otro", "api_key": ""},
            )
            assert invalid.status_code == 422

            empty_question = client.post(
                "/api/chat",
                json={"question": "   ", "model_provider": "gemini", "api_key": "k"},
            )
            assert empty_question.status_code == 422

            too_long = client.post(
                "/api/chat",
                json={"question": "x" * 1001, "model_provider": "gemini", "api_key": "k"},
            )
            assert too_long.status_code == 422

            auto_no_token = client.post(
                "/api/chat",
                json={"question": "Hola", "model_provider": "auto", "api_key": ""},
            )
            assert auto_no_token.status_code == 401

            bad_token = client.post(
                "/api/chat",
                headers={"X-Service-Token": "invalid-token"},
                json={"question": "Hola", "model_provider": "gemini", "api_key": "k"},
            )
            assert bad_token.status_code == 401

    def test_cors_en_contenedor(self):
        with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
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
