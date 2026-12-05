"""Smoke tests livianos en vivo para verificar disponibilidad de modelos Groq y Gemini."""
import os
import re

import httpx
import pytest
from dotenv import load_dotenv

from app.chat_models.gemini import get_gemini
from app.chat_models.groq import get_groq
from app.config.config import get_settings

load_dotenv()


def _clean_response(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


@pytest.mark.live_models
def test_groq_model_catalog_and_ping():
    """Verifica en vivo que el modelo Groq configurado exista en el catálogo y responda."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    assert api_key, "GROQ_API_KEY es requerida para el smoke test en vivo."

    model_id = os.getenv("GROQ_MODEL") or get_settings().groq_model
    response = httpx.get(
        f"https://api.groq.com/openai/v1/models/{model_id}",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=15.0,
    )
    assert response.status_code == 200, (
        f"Groq model '{model_id}' no disponible ({response.status_code}): {response.text}"
    )
    assert response.json().get("id") == model_id

    chat_model = get_groq(user_api_key=api_key)
    assert chat_model is not None
    result = chat_model.invoke("Responde únicamente OK")
    cleaned = _clean_response(str(result.content))
    assert cleaned, f"Groq devolvió respuesta vacía para '{model_id}'."


@pytest.mark.live_models
def test_gemini_model_catalog_and_ping():
    """Verifica en vivo que el modelo Gemini configurado exista en el catálogo y responda."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    assert api_key, "GOOGLE_API_KEY es requerida para el smoke test en vivo."

    model_id = os.getenv("GOOGLE_MODEL") or get_settings().google_model
    response = httpx.get(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}",
        params={"key": api_key},
        timeout=15.0,
    )
    assert response.status_code == 200, (
        f"Gemini model '{model_id}' no disponible ({response.status_code}): {response.text}"
    )
    methods = response.json().get("supportedGenerationMethods", [])
    assert "generateContent" in methods

    chat_model = get_gemini(user_api_key=api_key)
    assert chat_model is not None
    result = chat_model.invoke("Responde únicamente OK")
    cleaned = _clean_response(str(result.content))
    assert cleaned, f"Gemini devolvió respuesta vacía para '{model_id}'."
