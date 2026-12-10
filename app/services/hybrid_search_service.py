from __future__ import annotations

from functools import lru_cache
import re
import threading
from typing import Any
import weakref

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

_STEMMER = SnowballStemmer("spanish")
_TOKEN_RE = re.compile(r"\b\w+\b")


@lru_cache(maxsize=1)
def _get_spanish_stopwords() -> frozenset[str]:
    try:
        return frozenset(stopwords.words("spanish"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return frozenset(stopwords.words("spanish"))


def preprocess_es(text: str) -> list[str]:
    """Tokeniza en español, elimina stopwords y aplica Snowball stemming."""
    if not text:
        return []
    stop_words = _get_spanish_stopwords()
    tokens = _TOKEN_RE.findall(text.lower())
    return [_STEMMER.stem(token) for token in tokens if token not in stop_words]


def extract_documents_from_vector_store(vector_store: Any) -> list[Document]:
    """Extrae Documents reales del docstore de FAISS; retorna [] en mocks."""
    docstore = getattr(vector_store, "docstore", None)
    raw_dict = getattr(docstore, "_dict", None)
    if not isinstance(raw_dict, dict) or not raw_dict:
        return []
    return [doc for doc in raw_dict.values() if isinstance(doc, Document)]


_BM25_CACHE: weakref.WeakKeyDictionary[Any, tuple[int, int, BM25Retriever]] = (
    weakref.WeakKeyDictionary()
)
_BM25_CACHE_LOCK = threading.Lock()


def get_cached_bm25_retriever(
    vector_store: Any,
    documents: list[Document],
    *,
    k: int = 30,
) -> BM25Retriever | None:
    """Reutiliza BM25Retriever por instancia de vector_store cuando no cambió."""
    if not documents or k <= 0:
        return None
    doc_count = len(documents)
    with _BM25_CACHE_LOCK:
        try:
            cached = _BM25_CACHE.get(vector_store)
            if cached is not None and cached[0] == doc_count and cached[1] == k:
                return cached[2]
        except TypeError:
            pass

        retriever = BM25Retriever.from_documents(
            documents,
            k=k,
            preprocess_func=preprocess_es,
        )
        try:
            _BM25_CACHE[vector_store] = (doc_count, k, retriever)
        except TypeError:
            pass
        return retriever


def build_hybrid_retriever(
    vector_store: Any,
    dense_retriever: BaseRetriever,
    documents: list[Document],
    *,
    bm25_k: int = 30,
    rrf_k: int = 60,
    weights: tuple[float, float] = (0.5, 0.5),
) -> BaseRetriever:
    """Combina dense_retriever (FAISS MMR) y BM25Retriever con EnsembleRetriever."""
    bm25_retriever = get_cached_bm25_retriever(vector_store, documents, k=bm25_k)
    if bm25_retriever is None:
        return dense_retriever
    return EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=list(weights),
        c=rrf_k,
    )
