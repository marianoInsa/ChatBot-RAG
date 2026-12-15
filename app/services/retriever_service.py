from __future__ import annotations

import math
import threading
from typing import Any

from langchain.retrievers import EnsembleRetriever
from langchain_core.retrievers import BaseRetriever

from app.config.config import get_settings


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

        self._retriever: BaseRetriever | None = None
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
    def is_hybrid(self) -> bool:
        return isinstance(self._retriever, EnsembleRetriever)
