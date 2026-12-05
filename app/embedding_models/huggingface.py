from functools import lru_cache
import logging
from langchain_huggingface import HuggingFaceEmbeddings
from app.config.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_huggingface_embeddings() -> HuggingFaceEmbeddings:
    """Inicializa y cachea el modelo de embeddings HuggingFace bajo demanda."""
    model_name = get_settings().hugging_face_embeddings_model_name
    logger.info("Inicializando embeddings HuggingFace: %s", model_name)
    return HuggingFaceEmbeddings(model_name=model_name)
