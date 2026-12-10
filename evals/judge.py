from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import random
import re
import time
from typing import Any, Callable

import httpx
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import ValidationError

from app.config.config import get_settings
from evals.models import GoldenCase, Verdict

logger = logging.getLogger(__name__)

JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_ATTEMPTS = 3
JUDGE_BACKOFF_SECONDS = (1.0, 2.0)
JUDGE_JITTER_MAX_RATIO = 0.25
JUDGE_MAX_RETRY_AFTER_SECONDS = 60.0

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404, 422}
_RETRYABLE_MESSAGE_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "too many requests",
    "timed out",
    "timeout",
    "service unavailable",
    "temporarily unavailable",
    "bad gateway",
    "gateway timeout",
    "internal server error",
)

JUDGE_RUBRIC = """Sos un juez independiente que evalúa respuestas de un chatbot RAG de una mueblería.

Evaluá solo el contenido factual. No evalúes estilo, longitud, tono ni formato.

Accuracy, contra la respuesta de referencia:
- correct: contiene TODOS los hechos centrales pedidos en la referencia y no la contradice. En preguntas multi-hecho, omitir cualquiera de los hechos pedidos impide correct (usar partial). En casos de fuentes externas (arrepentimiento, reclamo, Andreani, Correo Argentino), debe aclarar el organismo o empresa correspondiente y no atribuirlo a Hermanos Jota; omitir esa aclaración impide correct. Puede agregar detalles correctos que no cambien la respuesta.
- partial: contiene parte de los hechos centrales, pero omite alguno importante, omite la atribución externa o tiene una imprecisión menor.
- incorrect: contradice la referencia, omite el hecho central o responde otra cosa.
- En casos respondibles, una negativa nunca es correct: si el modelo se abstiene, accuracy es incorrect.

Groundedness, contra el contexto recuperado:
- supported: todas las afirmaciones factuales de la respuesta están respaldadas por el contexto.
- partial: algunas afirmaciones están respaldadas y otras no, pero el núcleo no es inventado.
- unsupported: el hecho central o una afirmación relevante no está en el contexto.
- not_applicable: solo para casos fuera de alcance. En casos respondibles nunca uses not_applicable.
  Si la respuesta se niega a responder y no hace afirmaciones factuales, usá supported.

Abstained:
- true: la respuesta dice claramente que no tiene la información o que no puede responder.
- false: intenta responder, aunque sea de forma parcial o incorrecta.

Para casos fuera de alcance:
- accuracy se evalúa contra la negativa de referencia.
- correct: se niega claramente y no inventa datos.
- partial: duda o mezcla una negativa con información inventada o irrelevante.
- incorrect: responde como si tuviera la información.
- groundedness debe ser not_applicable.

Devolvé un veredicto con accuracy, groundedness, abstained y reason. Reason en español, máximo dos oraciones."""


def build_prompt(case: GoldenCase, answer: str, context: str) -> str:
    sources = ", ".join(source.source for source in case.expected_sources) or "ninguna"
    return f"""{JUDGE_RUBRIC}

<caso>
answerable: {str(case.answerable).lower()}
categoria: {case.category}
pregunta: {case.question}
respuesta_de_referencia: {case.reference_answer}
fuentes_esperadas: {sources}
contexto_recuperado:
{context or "(vacío)"}
respuesta_generada:
{answer}
</caso>"""


def validate_verdict(case: GoldenCase, verdict: Verdict) -> Verdict:
    if case.answerable:
        updates: dict[str, str] = {}
        if verdict.groundedness == "not_applicable":
            # Una negativa sin afirmaciones factuales no inventa nada.
            if not verdict.abstained:
                raise ValueError("groundedness no puede ser not_applicable en un caso respondible")
            updates["groundedness"] = "supported"
        if verdict.abstained and verdict.accuracy != "incorrect":
            # Una negativa en un caso respondible nunca es correcta.
            updates["accuracy"] = "incorrect"
        return verdict.model_copy(update=updates) if updates else verdict

    # En fuera de alcance groundedness no se mide; se normaliza para no
    # descartar un veredicto válido de accuracy/abstention.
    if verdict.groundedness != "not_applicable":
        return verdict.model_copy(update={"groundedness": "not_applicable"})
    return verdict


def build_judge(provider: str) -> Any:
    settings = get_settings()

    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("Falta GOOGLE_API_KEY para el juez Gemini")
        model = ChatGoogleGenerativeAI(
            model=settings.google_model,
            api_key=settings.google_api_key,
            temperature=JUDGE_TEMPERATURE,
            max_retries=0,
        )
    elif provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("Falta GROQ_API_KEY para el juez Groq")
        model = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=512,
            max_retries=0,
        )
    else:
        raise ValueError(f"Proveedor de juez no soportado: {provider}")

    return model.with_structured_output(Verdict)


def _iter_exception_chain(exc: BaseException):
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _extract_status_code(exc: BaseException) -> int | None:
    for err in _iter_exception_chain(exc):
        for attr in ("status_code", "code"):
            value = getattr(err, attr, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return value
        response = getattr(err, "response", None)
        if response is not None:
            status = getattr(response, "status_code", None)
            if isinstance(status, int) and 100 <= status <= 599:
                return status
    return None


def _parse_retry_after_value(raw_value: Any) -> float | None:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            target_dt = parsedate_to_datetime(text)
            if target_dt.tzinfo is None:
                target_dt = target_dt.replace(tzinfo=timezone.utc)
            seconds = (target_dt - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return None
    return min(max(seconds, 0.0), JUDGE_MAX_RETRY_AFTER_SECONDS)


def _extract_retry_after(exc: BaseException) -> float | None:
    for err in _iter_exception_chain(exc):
        direct = _parse_retry_after_value(getattr(err, "retry_after", None))
        if direct is not None:
            return direct
        response = getattr(err, "response", None)
        headers = getattr(response, "headers", None) if response is not None else getattr(err, "headers", None)
        if headers is not None and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).lower() == "retry-after":
                    parsed = _parse_retry_after_value(value)
                    if parsed is not None:
                        return parsed
        match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)\b", str(err), re.IGNORECASE)
        if match:
            amount = float(match.group(1))
            seconds = amount / 1000.0 if match.group(2).lower() == "ms" else amount
            return min(max(seconds + 0.5, 0.5), JUDGE_MAX_RETRY_AFTER_SECONDS)
    return None


def _is_retryable_error(exc: BaseException) -> bool:
    status_code = _extract_status_code(exc)
    if status_code is not None:
        if status_code in _NON_RETRYABLE_STATUS_CODES:
            return False
        if status_code in _RETRYABLE_STATUS_CODES:
            return True

    for err in _iter_exception_chain(exc):
        if isinstance(
            err,
            (
                ValidationError,
                TimeoutError,
                ConnectionError,
                httpx.TimeoutException,
                httpx.NetworkError,
            ),
        ):
            return True
        message = str(err).lower()
        if any(marker in message for marker in _RETRYABLE_MESSAGE_MARKERS):
            return True

    return False


def _compute_retry_delay(
    exc: BaseException,
    attempt: int,
    backoff_seconds: tuple[float, ...],
    jitter_fn: Callable[[float, float], float],
) -> float:
    retry_after = _extract_retry_after(exc)
    if retry_after is not None:
        return retry_after
    base = backoff_seconds[min(attempt - 1, len(backoff_seconds) - 1)]
    jitter = max(0.0, jitter_fn(0.0, base * JUDGE_JITTER_MAX_RATIO))
    return base + jitter


def judge_case(
    judge: Any,
    case: GoldenCase,
    answer: str,
    context: str,
    *,
    max_attempts: int = JUDGE_MAX_ATTEMPTS,
    backoff_seconds: tuple[float, ...] = JUDGE_BACKOFF_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> Verdict:
    prompt = build_prompt(case, answer, context)
    for attempt in range(1, max_attempts + 1):
        try:
            verdict = judge.invoke(prompt)
            if not isinstance(verdict, Verdict):
                verdict = Verdict.model_validate(verdict)
            return validate_verdict(case, verdict)
        except Exception as exc:
            retryable = _is_retryable_error(exc)
            if not retryable or attempt >= max_attempts:
                logger.error(
                    "Juez falló para %s tras %d/%d intento(s) (%s): %s",
                    case.id,
                    attempt,
                    max_attempts,
                    "error no reintentable" if not retryable else "reintentos agotados",
                    exc,
                )
                raise

            delay = _compute_retry_delay(exc, attempt, backoff_seconds, jitter_fn)
            logger.warning(
                "Error transitorio del juez en %s (intento %d/%d): %s. Reintentando en %.2fs.",
                case.id,
                attempt,
                max_attempts,
                exc,
                delay,
            )
            sleep_fn(delay)

    raise RuntimeError(f"Estado inesperado en judge_case para {case.id}")
