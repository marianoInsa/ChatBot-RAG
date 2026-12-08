from functools import lru_cache
import logging
import os

from langchain_huggingface import HuggingFaceEmbeddings

from app.config.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_huggingface_embeddings() -> HuggingFaceEmbeddings:
    """Inicializa y cachea HuggingFaceEmbeddings usando caché local primero."""
    settings = get_settings()
    model_name = settings.hugging_face_embeddings_model_name
    offline_forced = os.getenv("HF_HUB_OFFLINE", "").strip() == "1"
    prefer_local = bool(getattr(settings, "hf_local_files_only", True)) or offline_forced

    if prefer_local:
        try:
            logger.info("Cargando embeddings HuggingFace desde caché local: %s", model_name)
            return HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"local_files_only": True},
            )
        except Exception as exc:
            if offline_forced:
                raise
            logger.info(
                "Modelo HuggingFace no encontrado en caché local (%s); descargando %s.",
                type(exc).__name__,
                model_name,
            )

    logger.info("Inicializando embeddings HuggingFace: %s", model_name)
    return HuggingFaceEmbeddings(model_name=model_name)
