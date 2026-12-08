import logging
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from app.chat_models.groq import get_groq
from app.chat_models.gemini import get_gemini
from app.chat_models.ollama import get_ollama_instance
from app.config.config import get_settings

logger = logging.getLogger(__name__)

AUTO_PROVIDER_ORDER: tuple[Literal["groq", "gemini"], ...] = ("groq", "gemini")


def get_chat_model(
    chat_model: str = "ollama",
    user_api_key: str | None = None,
    *,
    allow_server_key: bool = True,
) -> BaseChatModel | None:
    settings = get_settings()
    if chat_model == "ollama":
        if settings.enable_ollama:
            return get_ollama_instance()
        else:
            logger.warning("Ollama sólo está habilitado localmente.")
            return None

    elif chat_model == "gemini":
        gemini = get_gemini(user_api_key, allow_server_key=allow_server_key)
        if gemini is not None:
            return gemini

    elif chat_model == "groq":
        groq = get_groq(user_api_key, allow_server_key=allow_server_key)
        if groq is not None:
            return groq

    logger.warning(f"No se pudo inicializar el modelo: {chat_model}")
    return None


def get_auto_chat_models() -> list[tuple[Literal["groq", "gemini"], BaseChatModel]]:
    """Construye los modelos candidatos para modo 'auto' (Groq -> Gemini) usando claves de servidor."""
    candidates: list[tuple[Literal["groq", "gemini"], BaseChatModel]] = []
    for provider in AUTO_PROVIDER_ORDER:
        try:
            model = get_chat_model(provider, user_api_key=None, allow_server_key=True)
        except Exception as exc:
            logger.warning(
                "No se pudo inicializar el proveedor %s en modo auto (%s).",
                provider,
                type(exc).__name__,
            )
            model = None
        if model is not None:
            candidates.append((provider, model))
    return candidates