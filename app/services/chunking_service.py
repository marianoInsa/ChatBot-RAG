from __future__ import annotations

import logging
import math
import re
from typing import Any, List, Sequence
import unicodedata

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.config.config import get_settings

logger = logging.getLogger(__name__)
_WORD_RE = re.compile(r"[a-z0-9@#%$.,_-]+")


def _normalize_for_dedup(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", plain).strip()


def _dedup_tokens(normalized_text: str) -> frozenset[str]:
    tokens: set[str] = set()
    for raw in _WORD_RE.findall(normalized_text):
        cleaned = raw.strip(".,_-:")
        if len(cleaned) >= 2 or cleaned.isdigit():
            tokens.add(cleaned)
    return frozenset(tokens)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _resolve_int(settings: Any, name: str, default: int) -> int:
    value = getattr(settings, name, default)
    return value if _is_int(value) else default


def _resolve_float(settings: Any, name: str, default: float) -> float:
    value = getattr(settings, name, default)
    return float(value) if _is_number(value) else default


def _validate_threshold(value: Any) -> float:
    if not _is_number(value):
        raise ValueError("dedup_similarity_threshold debe ser un número entre 0 y 1.")
    threshold = float(value)
    if not math.isfinite(threshold) or threshold <= 0 or threshold > 1:
        raise ValueError("dedup_similarity_threshold debe cumplir 0 < threshold <= 1.")
    return threshold


class ChunkingService:
    """Servicio responsable de dividir y deduplicar documentos del corpus."""

    DEFAULT_CHUNK_SIZE = 900
    DEFAULT_CHUNK_OVERLAP = 200
    DEFAULT_MARKDOWN_CHUNK_SIZE = 1400
    DEFAULT_MARKDOWN_CHUNK_OVERLAP = 150
    DEFAULT_DEDUP_SIMILARITY_THRESHOLD = 0.85

    def __init__(
        self,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        markdown_chunk_size: int = DEFAULT_MARKDOWN_CHUNK_SIZE,
        markdown_chunk_overlap: int = DEFAULT_MARKDOWN_CHUNK_OVERLAP,
        dedup_similarity_threshold: float = DEFAULT_DEDUP_SIMILARITY_THRESHOLD,
    ) -> None:
        if not _is_int(chunk_size) or chunk_size <= 0:
            raise ValueError("chunk_size debe ser un entero positivo.")
        if not _is_int(chunk_overlap) or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap debe cumplir 0 <= chunk_overlap < chunk_size.")
        if not _is_int(markdown_chunk_size) or markdown_chunk_size <= 0:
            raise ValueError("markdown_chunk_size debe ser un entero positivo.")
        if (
            not _is_int(markdown_chunk_overlap)
            or markdown_chunk_overlap < 0
            or markdown_chunk_overlap >= markdown_chunk_size
        ):
            raise ValueError(
                "markdown_chunk_overlap debe cumplir 0 <= markdown_chunk_overlap < markdown_chunk_size."
            )

        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._markdown_chunk_size = markdown_chunk_size
        self._markdown_chunk_overlap = markdown_chunk_overlap
        self._dedup_similarity_threshold = _validate_threshold(dedup_similarity_threshold)

        self._generic_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._md_primary_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2")],
            strip_headers=False,
        )
        self._md_sub_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("###", "h3")],
            strip_headers=False,
        )
        self._md_fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._markdown_chunk_size,
            chunk_overlap=self._markdown_chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> ChunkingService:
        """Crea un ChunkingService validado desde Settings (o get_settings())."""
        resolved = get_settings() if settings is None else settings
        return cls(
            chunk_size=_resolve_int(resolved, "chunk_size", cls.DEFAULT_CHUNK_SIZE),
            chunk_overlap=_resolve_int(resolved, "chunk_overlap", cls.DEFAULT_CHUNK_OVERLAP),
            markdown_chunk_size=_resolve_int(
                resolved, "markdown_chunk_size", cls.DEFAULT_MARKDOWN_CHUNK_SIZE
            ),
            markdown_chunk_overlap=_resolve_int(
                resolved, "markdown_chunk_overlap", cls.DEFAULT_MARKDOWN_CHUNK_OVERLAP
            ),
            dedup_similarity_threshold=_resolve_float(
                resolved,
                "dedup_similarity_threshold",
                cls.DEFAULT_DEDUP_SIMILARITY_THRESHOLD,
            ),
        )

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def chunk_overlap(self) -> int:
        return self._chunk_overlap

    @property
    def markdown_chunk_size(self) -> int:
        return self._markdown_chunk_size

    @property
    def markdown_chunk_overlap(self) -> int:
        return self._markdown_chunk_overlap

    @property
    def dedup_similarity_threshold(self) -> float:
        return self._dedup_similarity_threshold

    @staticmethod
    def _header_prefix(metadata: dict[str, Any]) -> str:
        parts = [metadata[key] for key in ("h1", "h2", "h3") if metadata.get(key)]
        return " > ".join(parts)

    def _split_markdown_document(self, doc: Document) -> List[Document]:
        base_meta = dict(doc.metadata)
        sections = self._md_primary_splitter.split_text(doc.page_content)
        if not sections:
            sections = [Document(page_content=doc.page_content, metadata={})]

        chunks: List[Document] = []
        for section in sections:
            sec_text = (section.page_content or "").strip()
            if not sec_text:
                continue

            sec_meta = dict(section.metadata)
            if len(sec_text) <= self._markdown_chunk_size:
                meta = dict(base_meta)
                prefix = self._header_prefix(sec_meta)
                if prefix:
                    meta["section"] = prefix
                chunks.append(Document(page_content=sec_text, metadata=meta))
                continue

            subsections = self._md_sub_splitter.split_text(sec_text) or [
                Document(page_content=sec_text, metadata={})
            ]
            for sub in subsections:
                sub_text = (sub.page_content or "").strip()
                if not sub_text:
                    continue
                combined_headers = {**sec_meta, **sub.metadata}
                prefix = self._header_prefix(combined_headers)
                leaf_header = (
                    combined_headers.get("h3")
                    or combined_headers.get("h2")
                    or combined_headers.get("h1")
                )

                sub_parts = (
                    [sub_text]
                    if len(sub_text) <= self._markdown_chunk_size
                    else self._md_fallback_splitter.split_text(sub_text)
                )
                for part in sub_parts:
                    part_clean = part.strip()
                    if not part_clean:
                        continue
                    if prefix and leaf_header and leaf_header not in part_clean:
                        content = f"{prefix}\n{part_clean}"
                    else:
                        content = part_clean
                    meta = dict(base_meta)
                    if prefix:
                        meta["section"] = prefix
                    chunks.append(Document(page_content=content, metadata=meta))

        return chunks

    def deduplicate_chunks(
        self,
        chunks: Sequence[Document],
        *,
        similarity_threshold: float | None = None,
    ) -> List[Document]:
        """Elimina chunks duplicados o solapados conservando >=1 chunk por fuente no vacía."""
        threshold = (
            self._dedup_similarity_threshold
            if similarity_threshold is None
            else _validate_threshold(similarity_threshold)
        )
        if not chunks:
            return []

        candidates: list[tuple[int, Document, str, str]] = []
        source_counts: dict[str, int] = {}
        for orig_idx, doc in enumerate(chunks):
            norm = _normalize_for_dedup(doc.page_content or "")
            if not norm:
                continue
            src = str(doc.metadata.get("source") or "unknown")
            source_counts[src] = source_counts.get(src, 0) + 1
            candidates.append((orig_idx, doc, src, norm))

        if not candidates:
            return []

        candidates.sort(key=lambda item: len(item[1].page_content), reverse=True)

        kept_indices: set[int] = set()
        kept_records: list[tuple[str, frozenset[str]]] = []
        exact_seen: set[str] = set()

        for orig_idx, _doc, src, norm in candidates:
            is_exact_dup = norm in exact_seen
            is_dup = is_exact_dup
            tokens: frozenset[str] = frozenset()

            if not is_exact_dup:
                tokens = _dedup_tokens(norm)
                if tokens:
                    for kept_norm, kept_tokens in kept_records:
                        intersection = len(tokens & kept_tokens)
                        if not intersection:
                            continue
                        union = len(tokens | kept_tokens)
                        jaccard = intersection / union
                        containment = intersection / min(len(tokens), len(kept_tokens))
                        if jaccard >= threshold or (
                            containment >= 0.92 and len(norm) <= len(kept_norm)
                        ):
                            is_dup = True
                            break

            if is_dup and source_counts.get(src, 0) > 1:
                source_counts[src] -= 1
                continue

            kept_indices.add(orig_idx)
            if not is_exact_dup:
                exact_seen.add(norm)
                if tokens:
                    kept_records.append((norm, tokens))

        deduped = [chunks[idx] for idx in range(len(chunks)) if idx in kept_indices]
        removed = len(chunks) - len(deduped)
        if removed:
            logger.info("Deduplicación de chunks: eliminados %d de %d.", removed, len(chunks))
        return deduped

    def chunk_documents(self, documents: Sequence[Document]) -> List[Document]:
        """Divide documentos preservando estructura de secciones/tablas en Markdown."""
        chunks: List[Document] = []
        for doc in documents:
            content = (doc.page_content or "").strip()
            if not content:
                continue

            if doc.metadata.get("source_type") == "markdown":
                chunks.extend(self._split_markdown_document(doc))
            else:
                for chunk in self._generic_splitter.split_documents([doc]):
                    if (chunk.page_content or "").strip():
                        chunks.append(chunk)

        return self.deduplicate_chunks(chunks)

