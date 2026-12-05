from langchain_core.embeddings import Embeddings
from app.embedding_models.huggingface import get_huggingface_embeddings
from app.embedding_models.gemini import get_gemini_embeddings
import logging
logger = logging.getLogger(__name__)

def get_embeddings(embeddings: str = "default") -> Embeddings | None:
    if embeddings == "default":
        return get_huggingface_embeddings()
    elif embeddings == "gemini":
        return get_gemini_embeddings()
    else:
        logger.error("Modelo de embeddings no soportado o error al cargar el modelo.")
        return None