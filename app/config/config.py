from functools import lru_cache
import json
from pathlib import Path
from typing import Annotated, Any, List, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama2"
    enable_ollama: bool = False

    groq_model: str = "openai/gpt-oss-20b"
    google_model: str = "gemini-flash-lite-latest"

    groq_api_key: str = ""
    google_api_key: str = ""
    service_api_token: str = ""
    user_agent: str = "ChatBot-RAG"

    llm_request_timeout_seconds: float = 25.0
    llm_max_retries: int = 1

    max_history_messages: int = 10
    max_history_chars: int = 3000
    max_retrieval_query_chars: int = 400

    rate_limit_enabled: bool = True
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    rate_limit_public_requests: int = Field(default=20, ge=1)
    rate_limit_service_requests: int = Field(default=60, ge=1)
    rate_limit_service_client_requests: int = Field(default=20, ge=1)
    rate_limit_max_clients: int = Field(default=10000, ge=1)
    trust_proxy_headers: bool = True

    chunk_size: int = 900
    chunk_overlap: int = 200
    markdown_chunk_size: int = 1400
    markdown_chunk_overlap: int = 150
    dedup_similarity_threshold: float = 0.85

    hugging_face_embeddings_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    gemini_embeddings_model_name: str = "models/gemini-embedding-001"
    hf_local_files_only: bool = True

    persist_path_huggingface: Path = BASE_DIR / "vector_store/huggingface"
    persist_path_gemini: Path = BASE_DIR / "vector_store/gemini"

    urls: Annotated[List[str], NoDecode] = [
        "https://www.argentina.gob.ar/justicia/derechofacil/leysimple/boton-arrepentimiento",
        "https://www.argentina.gob.ar/servicio/iniciar-un-reclamo-ante-defensa-del-consumidor",
        "https://www.andreani.com/preguntas-frecuentes",
        "https://www.correoargentino.com.ar/atencion-al-cliente/preguntas-frecuentes",
    ]
    web_wait_time: int = 20
    web_max_retries: int = 3
    web_retry_backoff_seconds: float = 2.0
    web_request_delay_seconds: float = 1.0

    file_path: Path = BASE_DIR / "corpus"

    mmr_k: int = 20  # chunks a devolver
    mmr_fetch_k: int = 50  # chunks candidatos
    mmr_lambda_mult: float = 0.5  # balance entre similarity y diversity

    retrieval_mode: Literal["dense", "lexical", "hybrid"] = "hybrid"
    hybrid_k: int = 14
    hybrid_bm25_k: int = 30
    hybrid_rrf_k: int = 60

    max_context_length: int = 12000

    port: int = 8000
    cors_origins: str = (
        "https://chatbot-rag-ui.streamlit.app,http://localhost:8501,http://127.0.0.1:8501"
    )

    @field_validator("urls", mode="before")
    @classmethod
    def _parse_urls(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                return json.loads(stripped)
            return [item.strip() for item in stripped.replace("\n", ",").split(",") if item.strip()]
        return value

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()
