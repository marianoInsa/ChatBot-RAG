from __future__ import annotations

from functools import lru_cache
import logging
import math
import re
import threading
from typing import Any, Literal
import weakref

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

from app.config.config import get_settings

SearchMode = Literal["dense", "lexical", "hybrid"]
VALID_SEARCH_MODES = frozenset({"dense", "lexical", "hybrid"})

logger = logging.getLogger(__name__)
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


def _extract_documents_from_vector_store(vector_store: Any) -> list[Document]:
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


def _get_cached_bm25_retriever(
    vector_store: Any,
    documents: list[Document],
    *,
    k: int,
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


def _validate_positive_int(value: Any, name: str) -> int:
    if not _is_int(value) or value <= 0:
        raise ValueError(f"{name} debe ser un entero positivo.")
    return value


def _validate_lambda_mult(value: Any) -> float:
    if not _is_number(value):
        raise ValueError("mmr_lambda_mult debe ser un número entre 0 y 1.")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise ValueError("mmr_lambda_mult debe cumplir 0.0 <= mmr_lambda_mult <= 1.0.")
    return parsed


def _validate_search_mode(value: Any) -> SearchMode:
    if not isinstance(value, str) or value not in VALID_SEARCH_MODES:
        raise ValueError("mode debe ser 'dense', 'lexical' o 'hybrid'.")
    return value  # type: ignore[return-value]


def _resolve_search_mode(settings: Any, name: str, default: SearchMode) -> SearchMode:
    value = getattr(settings, name, default)
    if not isinstance(value, str):
        return default
    return _validate_search_mode(value)


def _validate_weights(weights: Any) -> tuple[float, float]:
    if not isinstance(weights, tuple) or len(weights) != 2:
        raise ValueError("weights debe ser una tupla de exactamente 2 números.")
    parsed: list[float] = []
    for item in weights:
        if not _is_number(item):
            raise ValueError("weights debe contener números finitos no negativos.")
        val = float(item)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError("weights debe contener números finitos no negativos.")
        parsed.append(val)
    if parsed[0] + parsed[1] <= 0.0:
        raise ValueError("La suma de weights debe ser mayor que 0.")
    return (parsed[0], parsed[1])


class RetrieverService:
    """Servicio responsable de la recuperación densa (FAISS MMR), léxica (BM25) e híbrida (RRF)."""

    DEFAULT_MMR_K = 20
    DEFAULT_MMR_FETCH_K = 50
    DEFAULT_MMR_LAMBDA_MULT = 0.5
    DEFAULT_HYBRID_K = 14
    DEFAULT_HYBRID_BM25_K = 30
    DEFAULT_HYBRID_RRF_K = 60
    DEFAULT_HYBRID_WEIGHTS: tuple[float, float] = (0.5, 0.5)
    DEFAULT_SEARCH_MODE: SearchMode = "hybrid"

    def __init__(
        self,
        vector_store: Any,
        *,
        mmr_k: int = DEFAULT_MMR_K,
        mmr_fetch_k: int = DEFAULT_MMR_FETCH_K,
        mmr_lambda_mult: float = DEFAULT_MMR_LAMBDA_MULT,
        hybrid_k: int = DEFAULT_HYBRID_K,
        hybrid_bm25_k: int = DEFAULT_HYBRID_BM25_K,
        hybrid_rrf_k: int = DEFAULT_HYBRID_RRF_K,
        weights: tuple[float, float] = DEFAULT_HYBRID_WEIGHTS,
        default_mode: SearchMode = DEFAULT_SEARCH_MODE,
    ) -> None:
        if vector_store is None:
            raise ValueError("vector_store no puede ser None.")

        validated_mmr_k = _validate_positive_int(mmr_k, "mmr_k")
        validated_mmr_fetch_k = _validate_positive_int(mmr_fetch_k, "mmr_fetch_k")
        if validated_mmr_fetch_k < validated_mmr_k:
            raise ValueError("mmr_fetch_k debe ser mayor o igual que mmr_k.")

        self._vector_store = vector_store
        self._mmr_k = validated_mmr_k
        self._mmr_fetch_k = validated_mmr_fetch_k
        self._mmr_lambda_mult = _validate_lambda_mult(mmr_lambda_mult)
        self._hybrid_k = _validate_positive_int(hybrid_k, "hybrid_k")
        self._hybrid_bm25_k = _validate_positive_int(hybrid_bm25_k, "hybrid_bm25_k")
        self._hybrid_rrf_k = _validate_positive_int(hybrid_rrf_k, "hybrid_rrf_k")
        self._weights = _validate_weights(weights)
        self._default_mode = _validate_search_mode(default_mode)

        self._dense_retriever: BaseRetriever | None = None
        self._lexical_retriever: BM25Retriever | None = None
        self._lexical_initialized: bool = False
        self._hybrid_retriever: BaseRetriever | None = None
        self._retriever_lock = threading.Lock()

    @classmethod
    def from_settings(
        cls,
        vector_store: Any,
        settings: Any | None = None,
    ) -> RetrieverService:
        """Crea un RetrieverService validado desde Settings (o get_settings())."""
        resolved = get_settings() if settings is None else settings
        return cls(
            vector_store=vector_store,
            mmr_k=_resolve_int(resolved, "mmr_k", cls.DEFAULT_MMR_K),
            mmr_fetch_k=_resolve_int(resolved, "mmr_fetch_k", cls.DEFAULT_MMR_FETCH_K),
            mmr_lambda_mult=_resolve_float(
                resolved, "mmr_lambda_mult", cls.DEFAULT_MMR_LAMBDA_MULT
            ),
            hybrid_k=_resolve_int(resolved, "hybrid_k", cls.DEFAULT_HYBRID_K),
            hybrid_bm25_k=_resolve_int(
                resolved, "hybrid_bm25_k", cls.DEFAULT_HYBRID_BM25_K
            ),
            hybrid_rrf_k=_resolve_int(
                resolved, "hybrid_rrf_k", cls.DEFAULT_HYBRID_RRF_K
            ),
            default_mode=_resolve_search_mode(
                resolved, "retrieval_mode", cls.DEFAULT_SEARCH_MODE
            ),
        )

    @property
    def vector_store(self) -> Any:
        return self._vector_store

    @property
    def mmr_k(self) -> int:
        return self._mmr_k

    @property
    def mmr_fetch_k(self) -> int:
        return self._mmr_fetch_k

    @property
    def mmr_lambda_mult(self) -> float:
        return self._mmr_lambda_mult

    @property
    def hybrid_k(self) -> int:
        return self._hybrid_k

    @property
    def hybrid_bm25_k(self) -> int:
        return self._hybrid_bm25_k

    @property
    def hybrid_rrf_k(self) -> int:
        return self._hybrid_rrf_k

    @property
    def weights(self) -> tuple[float, float]:
        return self._weights

    @property
    def default_mode(self) -> SearchMode:
        return self._default_mode

    @property
    def is_hybrid(self) -> bool:
        return isinstance(self._hybrid_retriever, EnsembleRetriever)

    def _build_dense_retriever(self) -> BaseRetriever:
        return self._vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": self._mmr_k,
                "fetch_k": self._mmr_fetch_k,
                "lambda_mult": self._mmr_lambda_mult,
            },
        )

    def _ensure_dense_unlocked(self) -> BaseRetriever:
        if self._dense_retriever is None:
            self._dense_retriever = self._build_dense_retriever()
        return self._dense_retriever

    def _ensure_lexical_unlocked(self) -> BM25Retriever | None:
        if not self._lexical_initialized:
            docs = _extract_documents_from_vector_store(self._vector_store)
            if docs:
                self._lexical_retriever = _get_cached_bm25_retriever(
                    self._vector_store,
                    docs,
                    k=self._hybrid_bm25_k,
                )
            self._lexical_initialized = True
        return self._lexical_retriever

    def _ensure_hybrid_unlocked(self) -> BaseRetriever:
        if self._hybrid_retriever is not None:
            return self._hybrid_retriever
        dense_retriever = self._ensure_dense_unlocked()
        bm25_retriever = self._ensure_lexical_unlocked()
        if bm25_retriever is None:
            self._hybrid_retriever = dense_retriever
        else:
            self._hybrid_retriever = EnsembleRetriever(
                retrievers=[dense_retriever, bm25_retriever],
                weights=list(self._weights),
                c=self._hybrid_rrf_k,
            )
        return self._hybrid_retriever

    def warmup(self, *, mode: SearchMode | None = None) -> None:
        """Preconstruye los retrievers necesarios según el modo de búsqueda."""
        resolved_mode = self._default_mode if mode is None else _validate_search_mode(mode)
        with self._retriever_lock:
            if resolved_mode == "dense":
                self._ensure_dense_unlocked()
            elif resolved_mode == "lexical":
                self._ensure_lexical_unlocked()
            else:
                self._ensure_hybrid_unlocked()

    def retrieve_dense(self, query: str) -> list[Document]:
        """Recupera documentos usando solo búsqueda densa (FAISS MMR)."""
        logger.info("Recuperando documentos (modo=dense)...")
        with self._retriever_lock:
            retriever = self._ensure_dense_unlocked()
        return retriever.invoke(query)

    def retrieve_lexical(self, query: str) -> list[Document]:
        """Recupera documentos usando solo búsqueda léxica (BM25 español)."""
        logger.info("Recuperando documentos (modo=lexical)...")
        with self._retriever_lock:
            bm25_retriever = self._ensure_lexical_unlocked()
        if bm25_retriever is None:
            logger.warning("Docstore vacío o no disponible para búsqueda léxica.")
            return []
        return bm25_retriever.invoke(query)

    def retrieve_hybrid(self, query: str) -> list[Document]:
        """Recupera documentos combinando búsqueda densa y léxica con RRF."""
        logger.info("Recuperando documentos (modo=hybrid)...")
        with self._retriever_lock:
            retriever = self._ensure_hybrid_unlocked()
        relevant_docs = retriever.invoke(query)
        if isinstance(retriever, EnsembleRetriever):
            return relevant_docs[: self._hybrid_k]
        return relevant_docs

    def retrieve(self, query: str, *, mode: SearchMode | None = None) -> list[Document]:
        """Recupera documentos según el modo especificado o el modo por defecto."""
        resolved_mode = self._default_mode if mode is None else _validate_search_mode(mode)
        if resolved_mode == "dense":
            return self.retrieve_dense(query)
        if resolved_mode == "lexical":
            return self.retrieve_lexical(query)
        return self.retrieve_hybrid(query)
