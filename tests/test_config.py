"""Tests para configuración externa vía Settings y sincronía de .env.example."""
from pathlib import Path

from pydantic import ValidationError
import pytest

from app.config.config import Settings, get_settings


def test_settings_respeta_overrides_por_entorno_sin_recargar(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "750")
    monkeypatch.setenv("CHUNK_OVERLAP", "120")
    monkeypatch.setenv("MARKDOWN_CHUNK_SIZE", "1600")
    monkeypatch.setenv("HYBRID_K", "12")
    monkeypatch.setenv("RETRIEVAL_MODE", "dense")
    monkeypatch.setenv("MAX_CONTEXT_LENGTH", "10000")
    monkeypatch.setenv("GROQ_MODEL", "custom-groq")
    monkeypatch.setenv("GOOGLE_MODEL", "custom-gemini")
    monkeypatch.setenv("HF_LOCAL_FILES_ONLY", "false")
    monkeypatch.setenv("WEB_MAX_RETRIES", "5")
    monkeypatch.setenv("URLS", "https://example.com/a,https://example.com/b")
    monkeypatch.setenv("SERVICE_API_TOKEN", "test-s2s-token")
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT_SECONDS", "15")
    monkeypatch.setenv("RATE_LIMIT_PUBLIC_REQUESTS", "12")
    monkeypatch.setenv("RATE_LIMIT_SERVICE_REQUESTS", "45")
    monkeypatch.setenv("RATE_LIMIT_SERVICE_CLIENT_REQUESTS", "15")

    get_settings.cache_clear()
    try:
        s = Settings(_env_file=None)
        assert s.chunk_size == 750
        assert s.chunk_overlap == 120
        assert s.markdown_chunk_size == 1600
        assert s.hybrid_k == 12
        assert s.retrieval_mode == "dense"
        assert s.max_context_length == 10000
        assert s.groq_model == "custom-groq"
        assert s.google_model == "custom-gemini"
        assert s.hf_local_files_only is False
        assert s.web_max_retries == 5
        assert s.urls == ["https://example.com/a", "https://example.com/b"]
        assert s.service_api_token == "test-s2s-token"
        assert s.llm_request_timeout_seconds == 15.0
        assert s.rate_limit_public_requests == 12
        assert s.rate_limit_service_requests == 45
        assert s.rate_limit_service_client_requests == 15

        monkeypatch.setenv("URLS", '["https://example.org/1"]')
        s_json = Settings(_env_file=None)
        assert s_json.urls == ["https://example.org/1"]
    finally:
        get_settings.cache_clear()


def test_env_example_documenta_variables_operativas_sin_secretos():
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    text = env_example.read_text(encoding="utf-8")

    expected_keys = [
        "GROQ_MODEL=",
        "GOOGLE_MODEL=",
        "CHUNK_SIZE=",
        "CHUNK_OVERLAP=",
        "MARKDOWN_CHUNK_SIZE=",
        "DEDUP_SIMILARITY_THRESHOLD=",
        "HF_LOCAL_FILES_ONLY=",
        "RETRIEVAL_MODE=",
        "HYBRID_K=",
        "MAX_CONTEXT_LENGTH=",
        "WEB_MAX_RETRIES=",
        "SERVICE_API_TOKEN=",
        "LLM_REQUEST_TIMEOUT_SECONDS=",
        "RATE_LIMIT_PUBLIC_REQUESTS=",
        "RATE_LIMIT_SERVICE_REQUESTS=",
    ]
    for key in expected_keys:
        assert key in text

    assert "gsk_" not in text
    assert "AIza" not in text


def test_settings_rechaza_retrieval_mode_invalido(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "invalid")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValidationError):
            Settings(_env_file=None)
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize(
    "env_var",
    [
        "RATE_LIMIT_WINDOW_SECONDS",
        "RATE_LIMIT_PUBLIC_REQUESTS",
        "RATE_LIMIT_SERVICE_REQUESTS",
        "RATE_LIMIT_SERVICE_CLIENT_REQUESTS",
        "RATE_LIMIT_MAX_CLIENTS",
    ],
)
@pytest.mark.parametrize("invalid_value", ["0", "-1"])
def test_settings_rechaza_rate_limit_no_positivo(monkeypatch, env_var, invalid_value):
    monkeypatch.setenv(env_var, invalid_value)
    get_settings.cache_clear()
    try:
        with pytest.raises(ValidationError):
            Settings(_env_file=None)
    finally:
        get_settings.cache_clear()


def test_settings_acepta_rate_limit_minimo_uno(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "1")
    monkeypatch.setenv("RATE_LIMIT_PUBLIC_REQUESTS", "1")
    monkeypatch.setenv("RATE_LIMIT_SERVICE_REQUESTS", "1")
    monkeypatch.setenv("RATE_LIMIT_SERVICE_CLIENT_REQUESTS", "1")
    monkeypatch.setenv("RATE_LIMIT_MAX_CLIENTS", "1")
    get_settings.cache_clear()
    try:
        s = Settings(_env_file=None)
        assert s.rate_limit_window_seconds == 1
        assert s.rate_limit_public_requests == 1
        assert s.rate_limit_service_requests == 1
        assert s.rate_limit_service_client_requests == 1
        assert s.rate_limit_max_clients == 1
    finally:
        get_settings.cache_clear()
