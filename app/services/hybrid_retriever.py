from __future__ import annotations

from collections import Counter
import math
import re
import threading
import unicodedata
from typing import Any, List
import weakref

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

_TRANSLATION_TABLE = str.maketrans(
    {
        "\u00d7": "x",
        "\u00a0": " ",
        "\u2014": "-",
        "\u2013": "-",
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
    }
)

SPANISH_STOPWORDS = frozenset(
    {
        "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
        "contra", "cual", "cuales", "cuando", "cuanta", "cuantas", "cuanto",
        "cuantos", "de", "del", "desde", "donde", "dos", "el", "ella", "ellas",
        "ellos", "en", "entre", "era", "eran", "es", "esa", "esas", "ese",
        "esos", "esta", "estan", "estas", "este", "estos", "fue", "fueron",
        "ha", "hace", "hacen", "hacer", "hasta", "hay", "la", "las", "le",
        "les", "lo", "los", "mas", "me", "mi", "mis", "mucho", "muy", "ni",
        "no", "nos", "o", "os", "otra", "otras", "otro", "otros", "para",
        "pero", "por", "porque", "puede", "pueden", "puedo", "que", "quien",
        "quienes", "se", "sea", "ser", "si", "sin", "sobre", "son", "su",
        "sus", "te", "tiene", "tienen", "tengo", "toda", "todas", "todo",
        "todos", "tu", "tus", "u", "un", "una", "unas", "uno", "unos", "y",
        "ya",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9@#%$.,_-]+")


def tokenize_spanish(text: str) -> list[str]:
    """Normaliza texto en español y extrae tokens eliminando stopwords."""
    if not text:
        return []
    translated = text.translate(_TRANSLATION_TABLE)
    decomposed = unicodedata.normalize("NFKD", translated)
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()

    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(plain):
        cleaned = raw.strip(".,_-:")
        if not cleaned or cleaned in SPANISH_STOPWORDS:
            continue
        if len(cleaned) == 1 and not cleaned.isdigit():
            continue
        tokens.append(cleaned)
    return tokens


class BM25Index:
    """Índice BM25 Okapi ligero en Python puro sobre Documentos."""

    def __init__(
        self,
        documents: list[Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._tokenized_docs = [tokenize_spanish(doc.page_content) for doc in self.documents]
        self._doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self._tokenized_docs]
        self._df: Counter[str] = Counter()
        for toks in self._tokenized_docs:
            for term in set(toks):
                self._df[term] += 1
        self._n_docs = len(self.documents)
        total_len = sum(len(toks) for toks in self._tokenized_docs)
        self._avgdl = (total_len / self._n_docs) if self._n_docs else 0.0

    def __len__(self) -> int:
        return self._n_docs

    def search(self, query: str, k: int = 25) -> list[Document]:
        if not self._n_docs or k <= 0:
            return []
        query_tokens = tokenize_spanish(query)
        if not query_tokens:
            return []

        avgdl = self._avgdl or 1.0
        scored: list[tuple[float, int]] = []
        for idx, tf_map in enumerate(self._doc_freqs):
            dl = len(self._tokenized_docs[idx])
            score = 0.0
            for term in query_tokens:
                tf = tf_map.get(term, 0)
                if not tf:
                    continue
                df = self._df[term]
                idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [self.documents[idx] for _, idx in scored[:k]]


def extract_documents_from_vector_store(vector_store: Any) -> list[Document]:
    """Extrae Documents reales del docstore de FAISS; retorna [] en mocks."""
    docstore = getattr(vector_store, "docstore", None)
    raw_dict = getattr(docstore, "_dict", None)
    if not isinstance(raw_dict, dict) or not raw_dict:
        return []
    docs = [doc for doc in raw_dict.values() if isinstance(doc, Document)]
    return docs


_BM25_CACHE: weakref.WeakKeyDictionary[Any, tuple[int, BM25Index]] = (
    weakref.WeakKeyDictionary()
)
_BM25_CACHE_LOCK = threading.Lock()


def get_cached_bm25_index(vector_store: Any, documents: list[Document]) -> BM25Index:
    """Reutiliza el índice BM25 por instancia de vector_store cuando no cambió."""
    doc_count = len(documents)
    with _BM25_CACHE_LOCK:
        try:
            cached = _BM25_CACHE.get(vector_store)
            if cached is not None and cached[0] == doc_count:
                return cached[1]
        except TypeError:
            cached = None

        index = BM25Index(documents)
        try:
            _BM25_CACHE[vector_store] = (doc_count, index)
        except TypeError:
            pass
        return index


def _doc_key(doc: Document) -> tuple[Any, Any, str]:
    return (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.page_content,
    )


class HybridRRFRetriever(BaseRetriever):
    """Combina un retriever denso y BM25 mediante Reciprocal Rank Fusion (RRF)."""

    dense_retriever: Any
    bm25_index: Any = None
    k: int = 10
    bm25_k: int = 25
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> List[Document]:
        dense_docs: list[Document] = self.dense_retriever.invoke(query)
        if self.bm25_index is None or len(self.bm25_index) == 0:
            return dense_docs[: self.k]

        bm25_docs: list[Document] = self.bm25_index.search(query, k=self.bm25_k)
        scores: dict[tuple[Any, Any, str], float] = {}
        doc_map: dict[tuple[Any, Any, str], Document] = {}

        for rank, doc in enumerate(dense_docs, start=1):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + self.dense_weight / (self.rrf_k + rank)
            doc_map.setdefault(key, doc)

        for rank, doc in enumerate(bm25_docs, start=1):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + self.bm25_weight / (self.rrf_k + rank)
            doc_map.setdefault(key, doc)

        ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
        return [doc_map[key] for key in ranked_keys[: self.k]]
