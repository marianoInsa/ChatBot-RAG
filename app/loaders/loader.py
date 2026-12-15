from pathlib import Path
from typing import List
from langchain_core.documents import Document
import logging

from app.loaders.pdf import PDFLoader
from app.loaders.markdown import MarkdownLoader
from app.loaders.web import WebLoader
from app.loaders.normalizer import normalize_documents
from app.config.config import get_settings

logger = logging.getLogger(__name__)
SUPPORTED_LOCAL_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".md"})


def _load_file(file: Path) -> List[Document]:
    suffix = file.suffix.lower()
    if suffix not in SUPPORTED_LOCAL_EXTENSIONS:
        return []
    if suffix == ".pdf":
        return PDFLoader(file).load()
    if suffix == ".md":
        return MarkdownLoader(file).load()
    return []


def load_documents(path: str, include_web: bool = True) -> List[Document]:
    path = Path(path).resolve()
    settings = get_settings()
    all_docs: List[Document] = []

    # CARGA LOCAL
    logger.info(f"Iniciando carga local desde: {path}")
    try:
        if path.exists():
            if path.is_dir():
                for file in path.glob("**/*"):
                    all_docs.extend(_load_file(file))
            elif path.is_file() and path.suffix.lower() in SUPPORTED_LOCAL_EXTENSIONS:
                all_docs.extend(_load_file(path))
            else:
                logger.warning(f"Ruta no soportada: {path}")
        logger.info(f"Carga local completada. Documentos cargados: {len(all_docs)}")
    except Exception as e:
        logger.error(f"Error durante la carga local: {e}")

    # CARGA WEB
    if include_web and settings.urls:
        logger.info(f"Iniciando carga Web de {len(settings.urls)} URLs...")
        try:
            web_loader = WebLoader(settings.urls)
            web_docs = web_loader.load()

            if web_docs:
                logger.info(f"Carga web finalizada: {len(web_docs)} documentos obtenidos.")
                all_docs.extend(web_docs)
            else:
                logger.warning("La carga web finalizó sin obtener documentos.")
        except Exception as e:
            logger.error(f"Error durante la carga web: {e}")

    return normalize_documents(all_docs)

if __name__ == "__main__":
    docs = load_documents("corpus", include_web=True)
    print(docs)