import logging
from dataclasses import dataclass
from textwrap import dedent
from typing import Any, List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

from app.chat_models.response_utils import clean_model_response, extract_text_content
from app.config.config import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatTrace:
    response: str
    documents: List[Document]
    context: str


class ChatService:
    def __init__(self, vector_store: FAISS, chat_model: BaseChatModel):
        self.settings = get_settings()
        self.vector_store: FAISS = vector_store
        self.chat_model: BaseChatModel = chat_model
        self.retriever: BaseRetriever = self._build_retriever()
        self.prompt: ChatPromptTemplate = self._build_prompt()

    def _build_retriever(self) -> BaseRetriever:
        return self.vector_store.as_retriever(
            search_type="mmr",  # Maximal Marginal Relevance
            search_kwargs={
                "k": self.settings.mmr_k,
                "fetch_k": self.settings.mmr_fetch_k,
                "lambda_mult": self.settings.mmr_lambda_mult,
            },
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
        1. Usa SOLO el contexto proporcionado abajo para responder. No inventes información.
        2. Si la respuesta no está en el contexto, di amablemente que no tienes esa información y sugiere contactar a ventas.
        3. Sé breve y conciso. Evita introducciones largas como "Basado en el contexto...". Ve al grano.
        4. Mantén un tono cordial y servicial.
        5. Si la consulta trata sobre arrepentimiento, reclamos o envíos por correo, respondé con la información del contexto y aclará si proviene de un organismo oficial o de una empresa de correos. No atribuyas esas políticas a Hermanos Jota.

        Instrucciones de Formato:
        1. Tu respuesta debe ser TEXTO PLANO PURO.
        2. PROHIBIDO usar sintaxis Markdown.
        3. NO uses asteriscos (**negrita**), guiones para listas (- item), ni almohadillas (# títulos).

        <context>
        {context}
        </context>

        Pregunta del cliente: {question}
        """)

        return ChatPromptTemplate.from_template(system_template)

    @staticmethod
    def format_docs(docs: List[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs if doc.page_content)

    def generate_response(self, question: str, context: str) -> str:
        messages = self.prompt.format_messages(context=context, question=question)
        response = self.chat_model.invoke(messages)
        return extract_text_content(response.content)

    @staticmethod
    def format_response(response: Any) -> str:
        # eliminar bloques <think> y normalizar listas de bloques
        return clean_model_response(response)

    def chat(self, question: str) -> ChatTrace:
        logger.info("Procesando la pregunta...")

        relevant_docs = self.retrieve(question)
        if not relevant_docs:
            return ChatTrace(
                response="Lo siento, no tengo información disponible para responder a su pregunta.",
                documents=[],
                context="",
            )

        context = self.format_docs(relevant_docs)
        if len(context) > self.settings.max_context_length:
            context = context[: self.settings.max_context_length]
            logger.info("Contexto truncado a la longitud máxima.")

        response = self.generate_response(question, context)
        response = self.format_response(response)
        return ChatTrace(
            response=response,
            documents=relevant_docs,
            context=context,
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
