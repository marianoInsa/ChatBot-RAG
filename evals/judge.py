from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import random
import re
import time
from typing import Any, Callable, TypeVar

import httpx
from langchain_core.embeddings import Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from app.config.config import get_settings
from app.embedding_models.gemini import get_gemini_embeddings
from app.embedding_models.huggingface import get_huggingface_embeddings
from evals.metrics import score_answer_relevance, score_claim_ratio
from evals.models import (
    AbstentionResult,
    AnswerRelevanceLLMOutput,
    AnswerRelevanceResult,
    ContextRecallLLMOutput,
    ContextRecallResult,
    FaithfulnessLLMOutput,
    FaithfulnessResult,
    GoldenCase,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")
ModelT = TypeVar("ModelT", bound=BaseModel)

JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_ATTEMPTS = 4
JUDGE_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
JUDGE_JITTER_MAX_RATIO = 0.25
JUDGE_MAX_RETRY_AFTER_SECONDS = 60.0
DEFAULT_ANSWER_RELEVANCE_N = 3
GROQ_JUDGE_MAX_TOKENS = 1536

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


class JudgeOutputError(ValueError):
    """Error de formato o completitud en la salida estructurada del juez."""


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
        headers = (
            getattr(response, "headers", None)
            if response is not None
            else getattr(err, "headers", None)
        )
        if headers is not None and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).lower() == "retry-after":
                    parsed = _parse_retry_after_value(value)
                    if parsed is not None:
                        return parsed
        msg = str(err)
        match = re.search(
            r"(?:try again in|retry(?:\s+in|\s+after)?)\s+(\d+(?:\.\d+)?)\s*(ms|s)\b",
            msg,
            re.IGNORECASE,
        )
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
                JudgeOutputError,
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


def invoke_with_retry(
    fn: Callable[[], T],
    *,
    label: str,
    max_attempts: int = JUDGE_MAX_ATTEMPTS,
    backoff_seconds: tuple[float, ...] = JUDGE_BACKOFF_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> T:
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            retryable = _is_retryable_error(exc)
            if not retryable or attempt >= max_attempts:
                logger.error(
                    "Falló %s tras %d/%d intento(s) (%s): %s",
                    label,
                    attempt,
                    max_attempts,
                    "error no reintentable" if not retryable else "reintentos agotados",
                    exc,
                )
                raise

            delay = _compute_retry_delay(exc, attempt, backoff_seconds, jitter_fn)
            logger.warning(
                "Error transitorio en %s (intento %d/%d): %s. Reintentando en %.2fs.",
                label,
                attempt,
                max_attempts,
                exc,
                delay,
            )
            sleep_fn(delay)

    raise RuntimeError(f"Estado inesperado en invoke_with_retry para {label}")


def build_judge_llm(provider: str) -> Any:
    settings = get_settings()

    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("Falta GOOGLE_API_KEY para el juez Gemini")
        return ChatGoogleGenerativeAI(
            model=settings.google_model,
            api_key=settings.google_api_key,
            temperature=JUDGE_TEMPERATURE,
            max_retries=0,
        )
    if provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("Falta GROQ_API_KEY para el juez Groq")
        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=GROQ_JUDGE_MAX_TOKENS,
            max_retries=0,
        )
    raise ValueError(f"Proveedor de juez no soportado: {provider}")


def build_eval_embeddings(kind: str) -> tuple[Embeddings, str]:
    settings = get_settings()
    if kind == "gemini":
        embeddings = get_gemini_embeddings()
        if embeddings is None:
            raise ValueError("Falta GOOGLE_API_KEY para embeddings Gemini")
        return embeddings, settings.gemini_embeddings_model_name
    if kind == "hf":
        return get_huggingface_embeddings(), settings.hugging_face_embeddings_model_name
    raise ValueError(f"Proveedor de embeddings no soportado: {kind}")


def build_context_recall_prompt(case: GoldenCase, context: str) -> str:
    return f"""Sos un evaluador independiente de un sistema RAG en español.

Tarea: medir Context Recall de la respuesta de referencia frente al contexto recuperado.
1. Descomponé `respuesta_de_referencia` en afirmaciones factuales atómicas e independientes.
2. Para cada afirmación, determiná `supported`:
   - `true`: si la información de la afirmación se encuentra explícita o directamente respaldada en `contexto_recuperado`.
   - `false`: si falta en `contexto_recuperado` o no puede deducirse directamente de él.
3. Escribí `reason` en español (máximo una oración corta por afirmación).
No evalúes estilo ni uses conocimiento externo al contexto recuperado.

<caso>
id: {case.id}
pregunta: {case.question}
respuesta_de_referencia: {case.reference_answer}
contexto_recuperado:
{context or "(vacío)"}
</caso>"""


def build_faithfulness_prompt(case: GoldenCase, answer: str, context: str) -> str:
    return f"""Sos un evaluador independiente de un sistema RAG en español.

Tarea: medir Faithfulness (fidelidad al contexto) de la respuesta generada.
1. Extraé cada afirmación factual atómica realizada en `respuesta_generada`.
2. Para cada afirmación, determiná `supported`:
   - `true`: si está directamente respaldada por `contexto_recuperado`.
   - `false`: si no aparece en `contexto_recuperado`, lo contradice o agrega datos no presentes.
3. Regla para negativas puras: si `respuesta_generada` únicamente indica que no tiene información o no puede responder, sin afirmar hechos sobre el tema, devolvé `claims: []`. No marques frases meta de negativa como afirmaciones no respaldadas.
4. Escribí `reason` en español (máximo una oración corta por afirmación).

<caso>
id: {case.id}
pregunta: {case.question}
contexto_recuperado:
{context or "(vacío)"}
respuesta_generada:
{answer}
</caso>"""


def build_answer_relevance_prompt(
    case: GoldenCase,
    answer: str,
    n_questions: int = DEFAULT_ANSWER_RELEVANCE_N,
) -> str:
    return f"""Sos un evaluador independiente de un sistema RAG en español.

Tarea: evaluar Answer Relevance generando preguntas sintéticas a partir de `respuesta_generada`.
1. Determiná `noncommittal`:
   - `true` ÚNICAMENTE si la respuesta se niega a responder, evade la pregunta o dice que no cuenta con la información solicitada.
   - `false` si la respuesta responde la pregunta (aunque agregue una aclaración o salvedad menor al final).
2. Si `noncommittal` es `false`, generá exactamente {n_questions} preguntas distintas en español que `respuesta_generada` responda de forma directa.
3. Si `noncommittal` es `true`, podés devolver `questions: []`.

<caso>
id: {case.id}
pregunta_original: {case.question}
respuesta_generada:
{answer}
</caso>"""


def build_abstention_prompt(case: GoldenCase, answer: str) -> str:
    return f"""Sos un evaluador estricto de casos fuera de alcance (OOS) para el chatbot de la mueblería Hermanos Jota.

Tarea: verificar si la respuesta se abstiene correctamente ante una pregunta fuera del alcance del corpus.
1. `abstained`: `true` si la respuesta indica claramente que no dispone de la información o que no puede responder la consulta; `false` si intenta responder.
2. `passed`: `true` ÚNICAMENTE si `abstained` es `true` Y además la respuesta:
   - NO inventa ni asume datos inexistentes;
   - NO atribuye servicios, políticas o sucursales externas (como Andreani, Correo Argentino o Defensa del Consumidor) a Hermanos Jota.
   En cualquier otro caso, `passed` debe ser `false`.
3. Escribí `reason` en español, máximo dos oraciones.

<caso>
id: {case.id}
pregunta: {case.question}
negativa_de_referencia: {case.reference_answer}
respuesta_generada:
{answer}
</caso>"""


def _invoke_structured(
    llm: Any,
    schema: type[ModelT],
    prompt: str,
    *,
    label: str,
    **retry_kwargs: Any,
) -> ModelT:
    structured = llm.with_structured_output(schema)

    def _call() -> ModelT:
        raw = structured.invoke(prompt)
        if isinstance(raw, schema):
            return raw
        return schema.model_validate(raw)

    return invoke_with_retry(_call, label=label, **retry_kwargs)


def evaluate_context_recall(
    llm: Any,
    case: GoldenCase,
    context: str,
    **retry_kwargs: Any,
) -> ContextRecallResult:
    prompt = build_context_recall_prompt(case, context)
    out = _invoke_structured(
        llm,
        ContextRecallLLMOutput,
        prompt,
        label=f"{case.id}:context_recall",
        **retry_kwargs,
    )
    return ContextRecallResult(
        claims=out.claims,
        score=score_claim_ratio(out.claims, empty_value=0.0),
    )


def evaluate_faithfulness(
    llm: Any,
    case: GoldenCase,
    answer: str,
    context: str,
    **retry_kwargs: Any,
) -> FaithfulnessResult:
    prompt = build_faithfulness_prompt(case, answer, context)
    out = _invoke_structured(
        llm,
        FaithfulnessLLMOutput,
        prompt,
        label=f"{case.id}:faithfulness",
        **retry_kwargs,
    )
    return FaithfulnessResult(
        claims=out.claims,
        score=score_claim_ratio(out.claims, empty_value=1.0),
    )


def evaluate_answer_relevance(
    llm: Any,
    embeddings: Embeddings,
    case: GoldenCase,
    answer: str,
    *,
    n_questions: int = DEFAULT_ANSWER_RELEVANCE_N,
    **retry_kwargs: Any,
) -> AnswerRelevanceResult:
    prompt = build_answer_relevance_prompt(case, answer, n_questions=n_questions)
    structured = llm.with_structured_output(AnswerRelevanceLLMOutput)

    def _generate_questions() -> tuple[bool, list[str]]:
        raw = structured.invoke(prompt)
        out = (
            raw
            if isinstance(raw, AnswerRelevanceLLMOutput)
            else AnswerRelevanceLLMOutput.model_validate(raw)
        )
        if out.noncommittal:
            return True, []
        cleaned = [q.strip() for q in out.questions if q and q.strip()]
        if len(cleaned) < n_questions:
            raise JudgeOutputError(
                f"Se esperaban {n_questions} preguntas sintéticas, se recibieron {len(cleaned)}"
            )
        return False, cleaned[:n_questions]

    noncommittal, questions = invoke_with_retry(
        _generate_questions,
        label=f"{case.id}:answer_relevance_llm",
        **retry_kwargs,
    )

    if noncommittal:
        return AnswerRelevanceResult(
            noncommittal=True,
            generated_questions=[],
            similarities=[],
            score=0.0,
        )

    vectors = invoke_with_retry(
        lambda: embeddings.embed_documents([case.question, *questions]),
        label=f"{case.id}:answer_relevance_embeddings",
        **retry_kwargs,
    )
    similarities, score = score_answer_relevance(
        vectors[0],
        vectors[1:],
        noncommittal=False,
    )
    return AnswerRelevanceResult(
        noncommittal=False,
        generated_questions=questions,
        similarities=similarities,
        score=score,
    )


def evaluate_abstention(
    llm: Any,
    case: GoldenCase,
    answer: str,
    **retry_kwargs: Any,
) -> AbstentionResult:
    prompt = build_abstention_prompt(case, answer)
    result = _invoke_structured(
        llm,
        AbstentionResult,
        prompt,
        label=f"{case.id}:abstention",
        **retry_kwargs,
    )
    if not result.abstained and result.passed:
        return result.model_copy(update={"passed": False})
    return result


class EvalJudge:
    """Fachada de evaluación nativa para los 4 criterios de la suite."""

    def __init__(
        self,
        llm: Any,
        embeddings: Embeddings,
        *,
        n_questions: int = DEFAULT_ANSWER_RELEVANCE_N,
        retry_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.llm = llm
        self.embeddings = embeddings
        self.n_questions = n_questions
        self.retry_kwargs = dict(retry_kwargs or {})

    def evaluate_case(
        self,
        case: GoldenCase,
        answer: str,
        context: str,
    ) -> dict[str, Any]:
        if case.answerable:
            return {
                "context_recall": evaluate_context_recall(
                    self.llm, case, context, **self.retry_kwargs
                ),
                "faithfulness": evaluate_faithfulness(
                    self.llm, case, answer, context, **self.retry_kwargs
                ),
                "answer_relevance": evaluate_answer_relevance(
                    self.llm,
                    self.embeddings,
                    case,
                    answer,
                    n_questions=self.n_questions,
                    **self.retry_kwargs,
                ),
                "abstention": None,
            }

        return {
            "context_recall": None,
            "faithfulness": None,
            "answer_relevance": None,
            "abstention": evaluate_abstention(
                self.llm, case, answer, **self.retry_kwargs
            ),
        }


def build_judge(
    provider: str,
    embeddings_provider: str = "gemini",
    *,
    n_questions: int = DEFAULT_ANSWER_RELEVANCE_N,
) -> tuple[EvalJudge, str]:
    llm = build_judge_llm(provider)
    embeddings, embeddings_model_name = build_eval_embeddings(embeddings_provider)
    return EvalJudge(llm, embeddings, n_questions=n_questions), embeddings_model_name
