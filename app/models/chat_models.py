from typing import Literal

from pydantic import BaseModel, Field


class ChatQuestion(BaseModel):
    question: str
    api_key: str = ""
    model_provider: Literal["ollama", "groq", "gemini"] = "ollama"


class SourceReference(BaseModel):
    source: str
    source_type: Literal["pdf", "markdown", "web", "unknown"] = "unknown"
    page: int | None = None
    title: str = ""


class ChatResponse(BaseModel):
    response: str
    sources: list[SourceReference] = Field(default_factory=list)
