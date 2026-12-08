import logging
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from textwrap import dedent
import unicodedata
from typing import Any, List, Literal

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

from app.chat_models.response_utils import clean_model_response, extract_text_content
from app.config.config import get_settings
from app.loaders.normalizer import sanitize_source
from app.models.chat_models import SourceReference
from app.services.hybrid_retriever import (
    HybridRRFRetriever,
    extract_documents_from_vector_store,
    get_cached_bm25_index,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatTrace:
    response: str
    documents: List[Document]
    context: str
    sources: List[SourceReference] = field(default_factory=list)


class ChatService:
    def __init__(self, vector_store: FAISS, chat_model: BaseChatModel):
        self.settings = get_settings()
        self.vector_store: FAISS = vector_store
        self.chat_model: BaseChatModel = chat_model
        self.retriever: BaseRetriever = self._build_retriever()
        self.prompt: ChatPromptTemplate = self._build_prompt()

    def _int_setting(self, name: str, default: int) -> int:
        value = getattr(self.settings, name, default)
        return value if isinstance(value, int) and not isinstance(value, bool) else default

    def _build_retriever(self) -> BaseRetriever:
        docs = extract_documents_from_vector_store(self.vector_store)
        if not docs:
            return self.vector_store.as_retriever(
                search_type="mmr",  # Maximal Marginal Relevance
                search_kwargs={
                    "k": self.settings.mmr_k,
                    "fetch_k": self.settings.mmr_fetch_k,
                    "lambda_mult": self.settings.mmr_lambda_mult,
                },
            )

        dense_k = self._int_setting("hybrid_dense_k", 30)
        bm25_k = self._int_setting("hybrid_bm25_k", 30)
        final_k = self._int_setting("hybrid_k", 14)
        rrf_k = self._int_setting("hybrid_rrf_k", 60)

        dense_retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": dense_k},
        )
        bm25_index = get_cached_bm25_index(self.vector_store, docs)
        return HybridRRFRetriever(
            dense_retriever=dense_retriever,
            bm25_index=bm25_index,
            k=final_k,
            bm25_k=bm25_k,
            rrf_k=rrf_k,
        )

    def retrieve(self, query: str) -> List[Document]:
        logger.info("Recuperando documentos...")
        relevant_docs = self.retriever.invoke(query)
        return relevant_docs

    def _build_prompt(self) -> ChatPromptTemplate:
        system_template = dedent("""
        Eres un Asistente Virtual experto de la mueblería "Hermanos Jota".
        Tu trabajo es responder en español a preguntas sobre la mueblería de manera profesional y comercial.

        Instrucciones:
        1. Usa SOLO el contexto proporcionado abajo para responder. No inventes información ni deduzcas datos que no estén escritos explícitamente.
        2. Abstención estricta: si el producto, servicio, sucursal o tema consultado NO está mencionado explícitamente en el contexto, NO respondas negando por deducción (por ejemplo "No vendemos..." o "No reparamos...") ni afirmes servicios propios que no figuren en el contexto. Responde únicamente con una negativa clara y breve en una sola oración indicando que no tienes información sobre ese tema (por ejemplo: "No tengo información disponible sobre ese tema."), sin agregar etiquetas de fuente ni sugerencias adicionales.
        3. Sé breve, conciso y completo con los datos clave del contexto (cantidades, plazos y condiciones). Evita introducciones largas como "Basado en el contexto...". Ve al grano.
        4. Mantené un tono cálido pero no empalagoso, conocedor pero no pretencioso, sofisticado pero accesible. Hablá como asesor de confianza.
        5. Separación de marca y fuentes externas: cada fragmento indica entre corchetes si es "Fuente interna: Hermanos Jota" o "Fuente externa". NO copies las etiquetas entre corchetes ni escribas líneas como "Fuente interna:" o "Fuente externa:" en tu respuesta. Si la consulta trata sobre arrepentimiento, reclamos ante Defensa del Consumidor o envíos por correo (Andreani o Correo Argentino), respondé con los datos del contexto y terminá SIEMPRE con una oración explícita aclarando el organismo oficial (Argentina.gob.ar / Defensa del Consumidor) o la empresa de correos (Andreani / Correo Argentino) correspondiente y que esa política no pertenece a Hermanos Jota. No atribuyas políticas ni sucursales externas a Hermanos Jota.

        Instrucciones de Formato:
        1. Tu respuesta debe ser TEXTO PLANO PURO.
        2. PROHIBIDO usar sintaxis Markdown.
        3. NO uses asteriscos (**negrita**), guiones para listas (- item), backticks ni almohadillas (# títulos).

        <context>
        {context}
        </context>

        Pregunta del cliente: {question}
        """)

        return ChatPromptTemplate.from_template(system_template)

    @staticmethod
    def describe_source(metadata: dict[str, Any] | None) -> str | None:
        if not metadata:
            return None
        raw_source = metadata.get("source")
        if not raw_source or not isinstance(raw_source, str):
            return None
        normalized = raw_source.strip().replace("\\", "/")
        lower = normalized.lower()
        if lower.startswith(("http://", "https://")):
            clean_url = normalized.rstrip("/")
            if "argentina.gob.ar" in lower:
                return "Fuente externa: Defensa del Consumidor / Argentina.gob.ar (organismo oficial)"
            if "andreani.com" in lower:
                return "Fuente externa: Andreani (empresa de correos)"
            if "correoargentino.com.ar" in lower:
                return "Fuente externa: Correo Argentino (empresa de correos)"
            return f"Fuente externa: {clean_url}"
        basename = PurePosixPath(normalized).name
        if not basename:
            return None
        return f"Fuente interna: Hermanos Jota ({basename})"

    @staticmethod
    def format_docs(docs: List[Document]) -> str:
        formatted: list[str] = []
        for doc in docs:
            if not doc.page_content:
                continue
            label = ChatService.describe_source(doc.metadata)
            if label:
                formatted.append(f"[{label}]\n{doc.page_content}")
            else:
                formatted.append(doc.page_content)
        return "\n\n".join(formatted)

    def generate_response(self, question: str, context: str) -> str:
        messages = self.prompt.format_messages(context=context, question=question)
        response = self.chat_model.invoke(messages)
        return extract_text_content(response.content)

    @staticmethod
    def format_response(response: Any) -> str:
        # eliminar bloques <think> y normalizar listas de bloques
        return clean_model_response(response)

    @staticmethod
    def is_abstention_response(response: str) -> bool:
        if not response or not response.strip():
            return True
        decomposed = unicodedata.normalize("NFKD", response.lower())
        plain = " ".join(
            "".join(ch for ch in decomposed if not unicodedata.combining(ch)).split()
        )
        markers = (
            "no tengo informacion",
            "no cuento con informacion",
            "no dispongo de informacion",
            "no tengo esa informacion",
            "no cuento con esa informacion",
            "no dispongo de esa informacion",
            "lo siento, no tengo informacion",
            "no puedo responder",
            "no se encuentra en el contexto",
        )
        return any(marker in plain for marker in markers)

    @staticmethod
    def _infer_source_type(
        raw_type: Any, source: str
    ) -> Literal["pdf", "markdown", "web", "unknown"]:
        if raw_type in {"pdf", "markdown", "web", "unknown"}:
            return raw_type
        lower = source.lower()
        if lower.startswith(("http://", "https://")):
            return "web"
        if lower.endswith(".pdf"):
            return "pdf"
        if lower.endswith(".md"):
            return "markdown"
        return "unknown"

    @staticmethod
    def extract_sources(
        documents: List[Document],
        *,
        max_sources: int = 5,
    ) -> List[SourceReference]:
        sources: List[SourceReference] = []
        seen: set[tuple[str, int | None]] = set()
        for doc in documents:
            clean_source = sanitize_source(doc.metadata.get("source"))
            if not clean_source:
                continue
            raw_page = doc.metadata.get("page")
            page = (
                raw_page + 1
                if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 0
                else None
            )
            key = (clean_source, page)
            if key in seen:
                continue
            seen.add(key)
            source_type = ChatService._infer_source_type(
                doc.metadata.get("source_type"), clean_source
            )
            raw_title = doc.metadata.get("title")
            title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else clean_source
            sources.append(
                SourceReference(
                    source=clean_source,
                    source_type=source_type,
                    page=page,
                    title=title,
                )
            )
            if len(sources) >= max_sources:
                break
        return sources

    def chat(self, question: str) -> ChatTrace:
        logger.info("Procesando la pregunta...")

        relevant_docs = self.retrieve(question)
        if not relevant_docs:
            return ChatTrace(
                response="Lo siento, no tengo información disponible para responder a su pregunta.",
                documents=[],
                context="",
                sources=[],
            )

        context = self.format_docs(relevant_docs)
        if len(context) > self.settings.max_context_length:
            context = context[: self.settings.max_context_length]
            logger.info("Contexto truncado a la longitud máxima.")

        response = self.generate_response(question, context)
        response = self.format_response(response)
        if not response.strip():
            logger.warning("El modelo devolvió respuesta vacía; aplicando abstención segura.")
            response = "No tengo información disponible para responder a su pregunta."
        sources = (
            []
            if self.is_abstention_response(response)
            else self.extract_sources(relevant_docs, max_sources=5)
        )
        return ChatTrace(
            response=response,
            documents=relevant_docs,
            context=context,
            sources=sources,
        )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    from app.chat_models.groq import get_groq
    from app.embedding_models.huggingface import get_huggingface_embeddings
    from app.services.data_service import DataIngestionService

    data_service = DataIngestionService(get_huggingface_embeddings())
    vector_store = data_service.load_vector_store()

    chat_service = ChatService(vector_store=vector_store, chat_model=get_groq())
    query = "Hola, cuáles son los productos más vendidos?"

    response = chat_service.chat(query)
    print(response.response)
