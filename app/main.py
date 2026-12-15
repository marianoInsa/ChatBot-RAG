import asyncio
from contextlib import asynccontextmanager
import hmac
import logging
import re
from typing import Any, Literal, Sequence

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langchain_core.runnables import RunnableLambda
from langserve import add_routes
import uvicorn

from app.config.config import get_settings
from app.embedding_models.factory import get_embeddings
from app.llms.factory import get_auto_chat_models, get_chat_model
from app.models.chat_models import (
    MAX_QUESTION_LENGTH,
    ChatHistoryMessage,
    ChatQuestion,
    ChatResponse,
    ProviderName,
)
from app.services.chat_service import AllProvidersFailedError, ChatService, ChatTrace
from app.services.data_service import DataIngestionService
from app.services.rate_limiter import InMemoryRateLimiter
from app.services.retriever_service import RetrieverService

load_dotenv()
settings = get_settings()

# CONFIGURACIÓN DE LOGGER
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# variables globales para el vector store y el servicio de recuperación
vector_store = None
retriever_service: RetrieverService | None = None
rate_limiter = InMemoryRateLimiter(
    window_seconds=settings.rate_limit_window_seconds,
    max_clients=settings.rate_limit_max_clients,
)

_CLIENT_ID_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9._:-]")


def _int_setting(settings_obj: Any, name: str, default: int) -> int:
    value = getattr(settings_obj, name, default)
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _bool_setting(settings_obj: Any, name: str, default: bool) -> bool:
    value = getattr(settings_obj, name, default)
    return value if isinstance(value, bool) else default


def _str_setting(settings_obj: Any, name: str, default: str) -> str:
    value = getattr(settings_obj, name, default)
    return value if isinstance(value, str) else default


def _authenticate_service_request(
    x_service_token: str | None,
    expected_token: str,
) -> bool:
    if x_service_token is None or not x_service_token.strip():
        return False

    configured = expected_token.strip()
    if not configured or not hmac.compare_digest(
        x_service_token.strip().encode("utf-8"),
        configured.encode("utf-8"),
    ):
        logger.warning("Intento rechazado con X-Service-Token inválido.")
        raise HTTPException(status_code=401, detail="Token de servicio inválido.")
    return True


def _extract_client_ip(http_request: Request, *, trust_proxy_headers: bool) -> str:
    if trust_proxy_headers:
        xff = http_request.headers.get("x-forwarded-for", "")
        if xff:
            parts = [part.strip() for part in xff.split(",") if part.strip()]
            if parts:
                return parts[-1]
    if http_request.client and http_request.client.host:
        return http_request.client.host
    return "unknown"


def _enforce_rate_limit(
    http_request: Request,
    is_service_authenticated: bool,
    x_client_id: str | None,
    current_settings: Any,
) -> None:
    if not _bool_setting(current_settings, "rate_limit_enabled", True):
        return

    window = _int_setting(current_settings, "rate_limit_window_seconds", 60)
    rate_limiter.max_clients = _int_setting(current_settings, "rate_limit_max_clients", 10000)

    if is_service_authenticated:
        service_limit = _int_setting(current_settings, "rate_limit_service_requests", 60)
        allowed, retry_after = rate_limiter.check(
            "service:global",
            service_limit,
            window_seconds=window,
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Demasiadas solicitudes. Intentá nuevamente en unos segundos.",
                headers={"Retry-After": str(retry_after)},
            )

        if x_client_id and x_client_id.strip():
            clean_client_id = _CLIENT_ID_SANITIZE_RE.sub("", x_client_id.strip())[:128]
            if clean_client_id:
                client_limit = _int_setting(
                    current_settings, "rate_limit_service_client_requests", 20
                )
                allowed_client, retry_client = rate_limiter.check(
                    f"service:client:{clean_client_id}",
                    client_limit,
                    window_seconds=window,
                )
                if not allowed_client:
                    raise HTTPException(
                        status_code=429,
                        detail="Demasiadas solicitudes. Intentá nuevamente en unos segundos.",
                        headers={"Retry-After": str(retry_client)},
                    )
        return

    trust_proxy = _bool_setting(current_settings, "trust_proxy_headers", True)
    client_ip = _extract_client_ip(http_request, trust_proxy_headers=trust_proxy)
    public_limit = _int_setting(current_settings, "rate_limit_public_requests", 20)
    allowed, retry_after = rate_limiter.check(
        f"public:{client_ip}",
        public_limit,
        window_seconds=window,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Demasiadas solicitudes. Intentá nuevamente en unos segundos.",
            headers={"Retry-After": str(retry_after)},
        )


def _resolve_retriever_service(vs: Any) -> RetrieverService | None:
    if retriever_service is not None and retriever_service.vector_store is vs:
        return retriever_service
    return None


def _execute_single_provider_chat(
    vs: Any,
    chat_model: Any,
    question: str,
    history: Sequence[ChatHistoryMessage],
    provider_name: ProviderName,
) -> ChatTrace:
    chat_service = ChatService(
        vs,
        chat_model,
        retriever_service=_resolve_retriever_service(vs),
    )
    if history:
        return chat_service.chat(question, history=history, provider_name=provider_name)
    try:
        return chat_service.chat(question, provider_name=provider_name)
    except TypeError:
        return chat_service.chat(question)


def _execute_auto_chat(
    vs: Any,
    candidates: Sequence[tuple[Literal["groq", "gemini"], Any]],
    question: str,
    history: Sequence[ChatHistoryMessage],
) -> ChatTrace:
    chat_service = ChatService(
        vs,
        candidates[0][1],
        retriever_service=_resolve_retriever_service(vs),
    )
    return chat_service.chat_with_fallback(
        question,
        candidates,
        history=history or None,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # INICIALIZACIÓN DE SERVICIOS
    global vector_store, retriever_service
    try:
        current_settings = get_settings()
        embeddings = get_embeddings()
        if embeddings is None:
            raise ValueError("Modelo de embeddings no soportado.")
        data_service = DataIngestionService(embeddings)
        vector_store = data_service.load_vector_store()
        retriever_service = RetrieverService.from_settings(vector_store, current_settings)
        retriever_service.warmup()

        logger.info("Vector store cargado correctamente.")
    except Exception as e:
        vector_store = None
        retriever_service = None
        logger.error(f"Error al cargar los servicios: {type(e).__name__}")
        raise

    yield


app = FastAPI(
    title="Chatbot RAG Server",
    version="1.0",
    description="Chatbot RAG usando LangChain",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    # X-Service-Token y X-Client-Id se excluyen intencionalmente: son solo servidor-a-servidor.
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/", response_class=JSONResponse)
async def root_status():
    return {"status": "ok", "service": "ChatBot RAG API"}


@app.get("/health", response_class=JSONResponse)
async def health_check():
    chunks = getattr(getattr(vector_store, "index", None), "ntotal", 0)
    if vector_store is not None and isinstance(chunks, int) and chunks > 0:
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "service": "ChatBot RAG API",
                "vector_store": "loaded",
                "chunks": chunks,
            },
        )
    return JSONResponse(
        status_code=503,
        content={
            "status": "degraded",
            "service": "ChatBot RAG API",
            "vector_store": "unavailable",
            "chunks": 0,
        },
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatQuestion,
    http_request: Request,
    x_service_token: str | None = Header(default=None, alias="X-Service-Token"),
    x_client_id: str | None = Header(default=None, alias="X-Client-Id"),
):
    current_settings = get_settings()
    is_service_authenticated = _authenticate_service_request(
        x_service_token,
        _str_setting(current_settings, "service_api_token", ""),
    )
    _enforce_rate_limit(
        http_request,
        is_service_authenticated,
        x_client_id,
        current_settings,
    )

    if vector_store is None:
        raise HTTPException(
            status_code=503,
            detail="El índice documental no está disponible.",
        )

    if request.model_provider == "auto":
        if not is_service_authenticated:
            raise HTTPException(
                status_code=401,
                detail="El modo 'auto' requiere autenticación de servicio.",
            )
        candidates = get_auto_chat_models()
        if not candidates:
            raise HTTPException(
                status_code=503,
                detail="No hay proveedores de modelos configurados en el servidor.",
            )
        try:
            trace = await asyncio.to_thread(
                _execute_auto_chat,
                vector_store,
                candidates,
                request.question,
                request.history,
            )
            return ChatResponse(
                response=trace.response,
                sources=trace.sources,
                provider_used=trace.provider_used,
            )
        except AllProvidersFailedError:
            raise HTTPException(
                status_code=503,
                detail="Los proveedores de modelos no están disponibles temporalmente.",
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Error inesperado en /api/chat (%s)", type(exc).__name__)
            raise HTTPException(status_code=500, detail="Error interno del servidor.")

    if request.model_provider == "ollama" and not _bool_setting(
        current_settings, "enable_ollama", False
    ):
        raise HTTPException(
            status_code=400,
            detail="Ollama sólo está habilitado localmente.",
        )

    try:
        chat_model = get_chat_model(
            chat_model=request.model_provider,
            user_api_key=request.api_key,
            allow_server_key=is_service_authenticated,
        )
        if chat_model is None:
            raise HTTPException(
                status_code=400,
                detail=f"No se pudo iniciar {request.model_provider}. Verifique su API Key.",
            )

        trace = await asyncio.to_thread(
            _execute_single_provider_chat,
            vector_store,
            chat_model,
            request.question,
            request.history,
            request.model_provider,
        )

        return ChatResponse(
            response=trace.response,
            sources=trace.sources,
            provider_used=trace.provider_used,
        )

    except HTTPException as http_exc:
        raise http_exc

    except Exception as exc:
        logger.error("Error inesperado en /api/chat (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Error interno del servidor.")


# SERVIDOR LANGSERVE
def rag_chain(request: ChatQuestion | dict) -> ChatResponse:
    if vector_store is None:
        raise RuntimeError("Vector store no está disponible. Espera a que la aplicación inicie.")

    if isinstance(request, dict):
        question = str(request.get("question", "")).strip()
        model_provider = request.get("model_provider", "ollama")
        api_key = str(request.get("api_key", "")).strip()
        raw_history = request.get("history") or []
        history = [
            msg if isinstance(msg, ChatHistoryMessage) else ChatHistoryMessage(**msg)
            for msg in raw_history
        ]
    else:
        question = request.question
        model_provider = request.model_provider
        api_key = request.api_key
        history = request.history

    if not question:
        raise ValueError("No se proporcionó una pregunta.")
    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError("La pregunta excede la longitud máxima permitida.")
    if model_provider == "auto":
        raise ValueError("El modo 'auto' solo está disponible vía /api/chat autenticado.")

    chat_model = get_chat_model(
        chat_model=model_provider,
        user_api_key=api_key,
        allow_server_key=False,
    )
    if chat_model is None:
        raise ValueError("Modelo de chat no soportado.")

    chat_service = ChatService(
        vector_store,
        chat_model,
        retriever_service=_resolve_retriever_service(vector_store),
    )
    trace = (
        chat_service.chat(question, history=history, provider_name=model_provider)
        if history
        else chat_service.chat(question, provider_name=model_provider)
    )
    return ChatResponse(
        response=trace.response,
        sources=trace.sources,
        provider_used=trace.provider_used,
    )

rag = RunnableLambda(rag_chain).with_types(
    input_type=ChatQuestion,
    output_type=ChatResponse
)

add_routes(
    app,
    rag,
    path="/rag",
)

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=settings.port, reload=True)