from langchain_google_genai import ChatGoogleGenerativeAI

import logging
from app.config.config import get_settings

logger = logging.getLogger(__name__)


def get_gemini(
    user_api_key: str | None = None,
    *,
    allow_server_key: bool = True,
) -> ChatGoogleGenerativeAI | None:
    settings = get_settings()
    effective_user_key = (user_api_key or "").strip()
    server_key = (
        settings.google_api_key.strip()
        if allow_server_key and isinstance(settings.google_api_key, str)
        else ""
    )
    api_key = effective_user_key or server_key
    if not api_key:
        logger.warning("No se proporcionó API Key para Google Gemini.")
        return None

    raw_timeout = getattr(settings, "llm_request_timeout_seconds", 25.0)
    timeout = (
        float(raw_timeout)
        if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool)
        else 25.0
    )
    raw_retries = getattr(settings, "llm_max_retries", 1)
    max_retries = (
        raw_retries
        if isinstance(raw_retries, int) and not isinstance(raw_retries, bool)
        else 1
    )

    return ChatGoogleGenerativeAI(
        model=settings.google_model,
        api_key=api_key,
        max_output_tokens=900,
        timeout=timeout,
        max_retries=max_retries,
    )

if __name__ == "__main__":
    print(get_gemini())