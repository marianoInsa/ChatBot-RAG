from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_QUESTION_LENGTH = 1000
MAX_API_KEY_LENGTH = 256
MAX_HISTORY_MESSAGES = 10
MAX_HISTORY_MESSAGE_LENGTH = 1500
MAX_HISTORY_TOTAL_CHARS = 6000

ProviderName = Literal["ollama", "groq", "gemini"]
ModelProviderInput = Literal["ollama", "groq", "gemini", "auto"]


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=MAX_HISTORY_MESSAGE_LENGTH)

    @field_validator("content", mode="before")
    @classmethod
    def _strip_and_require_content(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("El contenido del mensaje de historial no puede estar vacío.")
            return stripped
        return value


class ChatQuestion(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_LENGTH)
    api_key: str = Field(default="", max_length=MAX_API_KEY_LENGTH)
    model_provider: ModelProviderInput = "ollama"
    history: list[ChatHistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
    )

    @field_validator("question", mode="before")
    @classmethod
    def _strip_and_require_question(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("La pregunta no puede estar vacía.")
            return stripped
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("history")
    @classmethod
    def _validate_history_total_length(
        cls, value: list[ChatHistoryMessage]
    ) -> list[ChatHistoryMessage]:
        total = sum(len(msg.content) for msg in value)
        if total > MAX_HISTORY_TOTAL_CHARS:
            raise ValueError(
                f"El historial supera el máximo permitido de {MAX_HISTORY_TOTAL_CHARS} caracteres."
            )
        return value


class SourceReference(BaseModel):
    source: str
    source_type: Literal["pdf", "markdown", "web", "unknown"] = "unknown"
    page: int | None = None
    title: str = ""


class ChatResponse(BaseModel):
    response: str
    sources: list[SourceReference] = Field(default_factory=list)
    provider_used: ProviderName | None = None
