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

    def test_prompt_incluye_voz_de_marca(self):
        """Debe conservar el tono de marca sin depender del corpus."""
        service = self._create_service(MagicMock(), MagicMock())
        prompt_text = service.prompt.messages[0].prompt.template

        assert "cálido pero no empalagoso" in prompt_text
        assert "asesor de confianza" in prompt_text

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
        assert trace.context == "[Fuente interna: Hermanos Jota (doc.pdf)]\nSomos una mueblería"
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

    def test_format_docs_etiqueta_fuentes_internas_y_externas_sin_paths_absolutos(self):
        """Debe etiquetar origen interno/externo sin exponer rutas locales absolutas."""
        from app.services.chat_service import ChatService

        docs = [
            Document(
                page_content="Butaca Mendoza.",
                metadata={"source": r"D:\CODE\ChatBot-RAG\corpus\catalogo.md"},
            ),
            Document(
                page_content="10 días corridos.",
                metadata={"source": "https://www.argentina.gob.ar/justicia/derechofacil/leysimple/boton-arrepentimiento"},
            ),
            Document(
                page_content="Guarda de 3 días.",
                metadata={"source": "https://www.andreani.com/preguntas-frecuentes"},
            ),
            Document(
                page_content="2 visitas.",
                metadata={"source": "https://www.correoargentino.com.ar/atencion-al-cliente/preguntas-frecuentes"},
            ),
            Document(page_content="Sin metadata.", metadata={}),
        ]

        formatted = ChatService.format_docs(docs)

        assert "[Fuente interna: Hermanos Jota (catalogo.md)]" in formatted
        assert "D:\\" not in formatted
        assert "CODE" not in formatted
        assert "[Fuente externa: Defensa del Consumidor / Argentina.gob.ar (organismo oficial)]" in formatted
        assert "[Fuente externa: Andreani (empresa de correos)]" in formatted
        assert "[Fuente externa: Correo Argentino (empresa de correos)]" in formatted
        assert "Sin metadata." in formatted

    def test_prompt_exige_abstencion_estricta_en_temas_ausentes(self):
        """El prompt debe prohibir negar por deducción y exigir separación de marca."""
        service = self._create_service(MagicMock(), MagicMock())
        prompt_text = service.prompt.messages[0].prompt.template

        assert "Abstención estricta" in prompt_text
        assert "NO respondas negando por deducción" in prompt_text
        assert "Fuente interna:" in prompt_text
        assert "Fuente externa:" in prompt_text
        assert "Andreani" in prompt_text
        assert "Correo Argentino" in prompt_text

    def test_format_response_elimina_markdown_y_preserva_simbolos_de_dominio(self):
        """Debe limpiar Markdown y <think> sin romper colores HEX, precios ni teléfonos."""
        from app.services.chat_service import ChatService

        raw = (
            "<think>razonamiento</think>"
            "# Título\n"
            "- **Verde Salvia:** `#87A96B` a `$250.000` (36,6%).\n"
            "- Contacto: ventas@hermanosjota.com.ar o (54-11) 3910-1010.\n"
            "* Más info en [Defensa](https://www.argentina.gob.ar)."
        )
        cleaned = ChatService.format_response(raw)

        assert "<think>" not in cleaned
        assert "**" not in cleaned
        assert "`" not in cleaned
        assert "# Título" not in cleaned
        assert "\n- " not in cleaned
        assert "#87A96B" in cleaned
        assert "$250.000" in cleaned
        assert "36,6%" in cleaned
        assert "ventas@hermanosjota.com.ar" in cleaned
        assert "(54-11) 3910-1010" in cleaned
        assert "https://www.argentina.gob.ar" in cleaned

    def test_chat_con_respuesta_vacia_aplica_fallback_seguro(self):
        """Debe devolver abstención segura si el modelo responde vacío o solo <think>."""
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            Document(page_content="Catálogo", metadata={"source": "catalogo.md"})
        ]
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "<think>solo pensamiento</think>"
        mock_model.invoke.return_value = mock_response

        service = self._create_service(mock_vs, mock_model)
        trace = service.chat("¿Reparan bicicletas?")

        assert trace.response == "No tengo información disponible para responder a su pregunta."
        assert trace.sources == []

    def test_extract_sources_deduplica_convierte_paginas_y_limita_a_5(self):
        """Debe sanitizar paths, convertir página 0-based a 1-based, deduplicar y topar en 5."""
        from app.services.chat_service import ChatService

        docs = [
            Document(page_content="1", metadata={"source": r"D:\CODE\corpus\politica-de-envios.pdf", "source_type": "pdf", "page": 0, "title": "Envíos"}),
            Document(page_content="2", metadata={"source": r"D:\CODE\corpus\politica-de-envios.pdf", "source_type": "pdf", "page": 0, "title": "Envíos"}),
            Document(page_content="3", metadata={"source": "catalogo.md", "source_type": "markdown", "page": None, "title": "Catálogo"}),
            Document(page_content="4", metadata={"source": "https://www.andreani.com/preguntas-frecuentes/", "source_type": "web", "page": None, "title": "Andreani"}),
            Document(page_content="5", metadata={"source": "manual-de-marca.md", "source_type": "markdown", "page": None, "title": "Manual"}),
            Document(page_content="6", metadata={"source": "sustentabilidad-materiales.pdf", "source_type": "pdf", "page": 6, "title": "Sustentabilidad"}),
            Document(page_content="7", metadata={"source": "guia-cuidados-maderas-tapizados.pdf", "source_type": "pdf", "page": 9, "title": "Cuidados"}),
        ]

        sources = ChatService.extract_sources(docs, max_sources=5)

        assert len(sources) == 5
        assert sources[0].source == "politica-de-envios.pdf"
        assert sources[0].page == 1
        assert sources[1].source == "catalogo.md"
        assert sources[1].page is None
        assert sources[2].source == "https://www.andreani.com/preguntas-frecuentes"
        assert all("\\" not in s.source and ":" not in s.source.split("://")[0] for s in sources)

    def test_is_abstention_response_distingue_abstencion_de_respuesta_factual(self):
        from app.services.chat_service import ChatService

        assert ChatService.is_abstention_response("No tengo información disponible sobre ese tema.") is True
        assert ChatService.is_abstention_response("No cuento con esa información.") is True
        assert ChatService.is_abstention_response("No frotar la tela; esta política no pertenece a Hermanos Jota.") is False

    def test_chat_con_respuesta_factual_expone_sources_y_abstencion_vacia(self):
        mock_vs = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            Document(
                page_content="Butaca Mendoza tapizada en bouclé.",
                metadata={"source": "catalogo.md", "source_type": "markdown", "page": None, "title": "catalogo"},
            )
        ]
        mock_vs.as_retriever.return_value = mock_retriever

        mock_model = MagicMock()
        reply_ok = MagicMock()
        reply_ok.content = "Está tapizada en bouclé."
        reply_abs = MagicMock()
        reply_abs.content = "No tengo información disponible sobre ese tema."
        mock_model.invoke.side_effect = [reply_ok, reply_abs]

        service = self._create_service(mock_vs, mock_model)
        trace_ok = service.chat("¿Con qué tela está tapizada la Butaca Mendoza?")
        trace_abs = service.chat("¿Reparan bicicletas?")

        assert len(trace_ok.sources) == 1
        assert trace_ok.sources[0].source == "catalogo.md"
        assert trace_abs.sources == []
