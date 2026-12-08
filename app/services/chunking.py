from __future__ import annotations

import logging
import re
import unicodedata
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

logger = logging.getLogger(__name__)
_WORD_RE = re.compile(r"[a-z0-9@#%$.,_-]+")


def _normalize_for_dedup(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", plain).strip()


def _dedup_tokens(normalized_text: str) -> frozenset[str]:
    return frozenset(
        tok.strip(".,_-:")
        for tok in _WORD_RE.findall(normalized_text)
        if len(tok.strip(".,_-:")) >= 2 or tok.strip(".,_-:").isdigit()
    )


def deduplicate_chunks(
    chunks: List[Document],
    *,
    similarity_threshold: float = 0.85,
) -> List[Document]:
    """Elimina chunks duplicados o altamente solapados conservando >=1 chunk por fuente."""
    if not chunks:
        return []

    source_counts: dict[str, int] = {}
    for ch in chunks:
        src = str(ch.metadata.get("source") or "unknown")
        source_counts[src] = source_counts.get(src, 0) + 1

    # Ordenar por longitud descendente para conservar la versión más informativa,
    # reconstruyendo el orden original al final.
    indexed = list(enumerate(chunks))
    indexed.sort(key=lambda pair: len(pair[1].page_content), reverse=True)

    kept_indices: set[int] = set()
    kept_records: list[tuple[str, frozenset[str]]] = []
    exact_seen: set[str] = set()

    for orig_idx, doc in indexed:
        src = str(doc.metadata.get("source") or "unknown")
        norm = _normalize_for_dedup(doc.page_content)
        if not norm:
            continue

        is_dup = False
        if norm in exact_seen:
            is_dup = True
        else:
            tokens = _dedup_tokens(norm)
            if tokens:
                for kept_norm, kept_tokens in kept_records:
                    if not kept_tokens:
                        continue
                    intersection = len(tokens & kept_tokens)
                    if not intersection:
                        continue
                    union = len(tokens | kept_tokens)
                    jaccard = intersection / union
                    containment = intersection / min(len(tokens), len(kept_tokens))
                    if jaccard >= similarity_threshold or (
                        containment >= 0.92 and len(norm) <= len(kept_norm)
                    ):
                        is_dup = True
                        break
            else:
                tokens = frozenset()

        if is_dup and source_counts.get(src, 0) > 1:
            source_counts[src] -= 1
            continue

        kept_indices.add(orig_idx)
        exact_seen.add(norm)
        kept_records.append((norm, _dedup_tokens(norm)))

    deduped = [chunks[idx] for idx in range(len(chunks)) if idx in kept_indices]
    removed = len(chunks) - len(deduped)
    if removed:
        logger.info("Deduplicación de chunks: eliminados %d de %d.", removed, len(chunks))
    return deduped


def _header_prefix(metadata: dict) -> str:
    parts = [metadata[key] for key in ("h1", "h2", "h3") if metadata.get(key)]
    return " > ".join(parts)


def _split_markdown_document(
    doc: Document,
    *,
    markdown_chunk_size: int,
    markdown_chunk_overlap: int,
) -> List[Document]:
    primary_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2")],
        strip_headers=False,
    )
    sub_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("###", "h3")],
        strip_headers=False,
    )
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=markdown_chunk_size,
        chunk_overlap=markdown_chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    base_meta = dict(doc.metadata)
    sections = primary_splitter.split_text(doc.page_content)
    if not sections:
        sections = [Document(page_content=doc.page_content, metadata={})]

    chunks: List[Document] = []
    for section in sections:
        sec_text = (section.page_content or "").strip()
        if not sec_text:
            continue

        sec_meta = dict(section.metadata)
        if len(sec_text) <= markdown_chunk_size:
            meta = dict(base_meta)
            prefix = _header_prefix(sec_meta)
            if prefix:
                meta["section"] = prefix
            chunks.append(Document(page_content=sec_text, metadata=meta))
            continue

        subsections = sub_splitter.split_text(sec_text) or [
            Document(page_content=sec_text, metadata={})
        ]
        for sub in subsections:
            sub_text = (sub.page_content or "").strip()
            if not sub_text:
                continue
            combined_headers = {**sec_meta, **sub.metadata}
            prefix = _header_prefix(combined_headers)
            leaf_header = (
                combined_headers.get("h3")
                or combined_headers.get("h2")
                or combined_headers.get("h1")
            )

            sub_parts = (
                [sub_text]
                if len(sub_text) <= markdown_chunk_size
                else fallback_splitter.split_text(sub_text)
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


def split_documents_structured(
    documents: List[Document],
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 200,
    markdown_chunk_size: int = 1400,
    markdown_chunk_overlap: int = 150,
    dedup_similarity_threshold: float = 0.85,
) -> List[Document]:
    """Divide documentos preservando estructura de secciones/tablas en Markdown."""
    generic_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Document] = []
    for doc in documents:
        content = (doc.page_content or "").strip()
        if not content:
            continue

        if doc.metadata.get("source_type") == "markdown":
            chunks.extend(
                _split_markdown_document(
                    doc,
                    markdown_chunk_size=markdown_chunk_size,
                    markdown_chunk_overlap=markdown_chunk_overlap,
                )
            )
        else:
            for chunk in generic_splitter.split_documents([doc]):
                if (chunk.page_content or "").strip():
                    chunks.append(chunk)

    return deduplicate_chunks(chunks, similarity_threshold=dedup_similarity_threshold)
