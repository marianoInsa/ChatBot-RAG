"""Tests unitarios para validar los modelos LLM por defecto en Settings."""
from app.config.config import Settings


def test_default_llm_models(monkeypatch):
    """Verifica que los modelos por defecto sean los esperados sin leer .env."""
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GOOGLE_MODEL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.google_model == "gemini-flash-lite-latest"
