from pathlib import Path
from typing import List
import logging
from langchain_core.documents import Document
from app.loaders.base import BaseLoader

logger = logging.getLogger(__name__)


class MarkdownLoader(BaseLoader):
    def __init__(self, path: Path):
        self.path = path.resolve()

    def load(self) -> List[Document]:
        docs: List[Document] = []

        logger.info(f"Cargando Markdown: {self.path}")

        try:
            content = self.path.read_text(encoding="utf-8").strip()
            if content:
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": str(self.path),
                            "source_type": "markdown",
                            "title": self.path.stem,
                            "page": None,
                        },
                    )
                )
            else:
                logger.warning(f"Markdown sin contenido: {self.path}")
        except Exception as e:
            logger.error(f"Error cargando Markdown {self.path}: {e}")

        return docs
