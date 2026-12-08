"""Tests para app/loaders/normalizer.py"""
from langchain_core.documents import Document

from app.loaders.normalizer import normalize_documents


class TestNormalizeDocuments:
    """Tests para la función normalize_documents."""

    def test_filtra_documentos_vacios(self):
        """Debe descartar documentos con contenido vacío."""
        docs = [
            Document(page_content="Contenido válido", metadata={"source": "a"}),
            Document(page_content="", metadata={"source": "b"}),
            Document(page_content="   ", metadata={"source": "c"}),
        ]
        result = normalize_documents(docs)

        assert len(result) == 1
        assert result[0].page_content == "Contenido válido"

    def test_elimina_whitespace(self):
        """Debe limpiar whitespace al inicio y final del contenido."""
        docs = [
            Document(page_content="  texto con espacios  ", metadata={"source": "a"}),
        ]
        result = normalize_documents(docs)

        assert result[0].page_content == "texto con espacios"

    def test_preserva_metadata(self):
        """Debe copiar title, source, page y source_type a la metadata normalizada."""
        docs = [
            Document(
                page_content="Contenido",
                metadata={
                    "title": "Mi Título",
                    "source": "test.pdf",
                    "page": 3,
                    "source_type": "pdf",
                    "extra_field": "ignorado"
                }
            ),
        ]
        result = normalize_documents(docs)

        assert result[0].metadata["title"] == "Mi Título"
        assert result[0].metadata["source"] == "test.pdf"
        assert result[0].metadata["page"] == 3
        assert result[0].metadata["source_type"] == "pdf"
        # extra_field no se incluye en la normalización
        assert "extra_field" not in result[0].metadata

    def test_lista_vacia_retorna_vacia(self):
        """Debe retornar lista vacía si la entrada está vacía."""
        result = normalize_documents([])
        assert result == []

    def test_metadata_parcial(self):
        """Debe manejar metadata incompleta sin errores."""
        docs = [
            Document(page_content="Sin metadata", metadata={}),
        ]
        result = normalize_documents(docs)

        assert len(result) == 1
        assert result[0].metadata["title"] == ""
        assert result[0].metadata["source"] is None
        assert result[0].metadata["page"] is None
        assert result[0].metadata["source_type"] is None

    def test_sanitize_source_elimina_paths_absolutos_y_barra_final(self):
        """Debe normalizar rutas Windows/POSIX a basename y URLs sin barra final."""
        from app.loaders.normalizer import sanitize_source

        assert sanitize_source(r"D:\CODE\ChatBot-RAG\corpus\catalogo.md") == "catalogo.md"
        assert sanitize_source("/app/corpus/politica-de-envios.pdf") == "politica-de-envios.pdf"
        assert sanitize_source("https://www.andreani.com/preguntas-frecuentes/") == "https://www.andreani.com/preguntas-frecuentes"
        assert sanitize_source("   ") is None
        assert sanitize_source(None) is None
