"""Tests para app/services/chat_service.py"""

from unittest.mock import MagicMock, patch
from langchain_core.documents import Document


class TestChatService:
    """Tests para la clase ChatService."""

    def _create_service(self, mock_vector_store, mock_chat_model):
        """Helper para crear un ChatService con mocks."""
        with patch("app.services.chat_service.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.mmr_k = 5
            mock_settings.mmr_fetch_k = 20
            mock_settings.mmr_lambda_mult = 0.5
            mock_settings.max_context_length = 500
            mock_get_settings.return_value = mock_settings

            from app.services.chat_service import ChatService

            return ChatService(
                vector_store=mock_vector_store, chat_model=mock_chat_model
            )

    def test_prompt_incluye_fuentes_externas(self):
        """Debe indicar cómo responder sobre organismos y correos."""
        service = self._create_service(MagicMock(), MagicMock())
        prompt_text = service.prompt.messages[0].prompt.template

        assert "arrepentimiento" in prompt_text
        assert "organismo oficial" in prompt_text
        assert "No atribuyas" in prompt_text

    def test_format_docs(self):
        """Debe concatenar page_content de los documentos con doble salto de línea."""
        from app.services.chat_service import ChatService

        docs = [
            Document(page_content="Primer doc", metadata={}),
            Document(page_content="Segundo doc", metadata={}),
            Document(page_content="", metadata={}),  # vacío, se filtra
        ]
        result = ChatService.format_docs(docs)

        assert "Primer doc" in result
        assert "Segundo doc" in result
        assert result == "Primer doc\n\nSegundo doc"

    def test_format_response_elimina_think_tags(self):
        """Debe eliminar bloques <think>...</think> de la respuesta."""
        from app.services.chat_service import ChatService

        text = "<think>Pensando...</think>Respuesta limpia."
        result = ChatService.format_response(text)

        assert result == "Respuesta limpia."
        assert "<think>" not in result

    def test_format_response_sin_think_tags(self):
        """No debe modificar texto sin bloques <think>."""
        from app.services.chat_service import ChatService

        text = "Respuesta normal sin bloques think."
        result = ChatService.format_response(text)

        assert result == text

    def test_chat_con_documentos(self):
        """Flujo completo: retrieval → format → generate → format response."""
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            Document(page_content="Somos una mueblería", metadata={})
        ]
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Hermanos Jota es una mueblería."
        mock_model.invoke.return_value = mock_response

        service = self._create_service(mock_vs, mock_model)
        result = service.chat("¿Qué es Hermanos Jota?").response

        assert result == "Hermanos Jota es una mueblería."
        mock_retriever.invoke.assert_called_once_with("¿Qué es Hermanos Jota?")
        mock_model.invoke.assert_called_once()

    def test_chat_sin_documentos(self):
        """Debe retornar mensaje por defecto si no hay documentos relevantes."""
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()

        service = self._create_service(mock_vs, mock_model)
        result = service.chat("Pregunta sin contexto").response

        assert "no tengo información disponible" in result.lower()
        mock_model.invoke.assert_not_called()

    def test_chat_captura_documentos_y_contexto(self):
        """Debe exponer la respuesta, los documentos y el contexto exacto."""
        docs = [
            Document(
                page_content="Somos una mueblería",
                metadata={"source": "doc.pdf", "page": 0},
            )
        ]
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = docs
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Hermanos Jota es una mueblería."
        mock_model.invoke.return_value = mock_response

        service = self._create_service(mock_vs, mock_model)
        trace = service.chat("¿Qué es Hermanos Jota?")

        assert trace.response == "Hermanos Jota es una mueblería."
        assert trace.documents == docs
        assert trace.context == "Somos una mueblería"
        mock_retriever.invoke.assert_called_once_with("¿Qué es Hermanos Jota?")

    def test_chat_contexto_truncado(self):
        """El contexto capturado debe ser el mismo que vio el generador."""
        docs = [Document(page_content="A" * 600, metadata={})]
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = docs
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Respuesta."
        mock_model.invoke.return_value = mock_response

        service = self._create_service(mock_vs, mock_model)
        trace = service.chat("Pregunta con contexto largo")

        assert trace.context == "A" * 500
        assert trace.response == "Respuesta."

    def test_chat_sin_documentos_captura_trace(self):
        """Debe capturar el caso sin documentos sin invocar al generador."""
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()

        service = self._create_service(mock_vs, mock_model)
        trace = service.chat("Pregunta sin contexto")

        assert "no tengo información disponible" in trace.response.lower()
        assert trace.documents == []
        assert trace.context == ""
        mock_model.invoke.assert_not_called()

    def test_chat_trunca_contexto_largo(self):
        """Debe truncar el contexto si excede max_context_length."""
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        # Generar documentos con contenido largo
        mock_retriever.invoke.return_value = [
            Document(page_content="A" * 600, metadata={})
        ]
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Respuesta."
        mock_model.invoke.return_value = mock_response

        service = self._create_service(mock_vs, mock_model)
        result = service.chat("Pregunta con contexto largo").response

        # Verificar que el modelo fue invocado (el contexto se truncó internamente)
        mock_model.invoke.assert_called_once()
        # Verificar que el contexto pasado al prompt no exceda 500 caracteres
        call_args = mock_model.invoke.call_args[0][0]
        prompt_text = str(call_args)
        assert "A" * 500 in prompt_text
        assert "A" * 501 not in prompt_text
        assert result == "Respuesta."

    def test_format_response_normaliza_lista_de_bloques(self):
        """Debe extraer texto y omitir bloques de pensamiento si el modelo devuelve una lista."""
        from app.services.chat_service import ChatService

        blocks = [
            {"type": "thinking", "thinking": "Razonamiento interno"},
            {"type": "text", "text": "Respuesta válida."},
        ]
        assert ChatService.format_response(blocks) == "Respuesta válida."

    def test_chat_con_respuesta_en_bloques_de_lista(self):
        """chat() debe manejar AIMessage.content como lista de bloques sin fallar."""
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            Document(page_content="Catálogo de muebles", metadata={})
        ]
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [{"type": "text", "text": "Ofrecemos sofás y mesas."}]
        mock_model.invoke.return_value = mock_response

        service = self._create_service(mock_vs, mock_model)
        trace = service.chat("¿Qué productos tienen?")

        assert trace.response == "Ofrecemos sofás y mesas."
