from pathlib import PurePosixPath
from typing import List
from langchain_core.documents import Document


def sanitize_source(raw_source: str | None) -> str | None:
    """Normaliza source: URL sin barra final o basename sin path absoluto."""
    if not raw_source or not isinstance(raw_source, str):
        return None
    value = raw_source.strip().replace("\\", "/")
    if not value:
        return None
    if value.lower().startswith(("http://", "https://")):
        return value.rstrip("/")
    basename = PurePosixPath(value).name
    return basename or None


def normalize_documents(docs: List[Document]) -> List[Document]:
    normalized: List[Document] = []

    for doc in docs:
        content = (doc.page_content or "").strip()

        if not content:
            continue

        normalized.append(
            Document(
                page_content=content,
                metadata={
                    "title": doc.metadata.get("title", ""),
                    "source": sanitize_source(doc.metadata.get("source")),
                    "page": doc.metadata.get("page"),
                    "source_type": doc.metadata.get("source_type"),
                },
            )
        )

    return normalized
