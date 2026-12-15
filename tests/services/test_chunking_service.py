"""Tests unitarios para app/services/chunking_service.py."""
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
import pytest

from app.config.config import Settings


class TestChunkingServiceConfig:
    """Tests de configuración, validación y propiedades de ChunkingService."""

    def test_from_settings_con_settings_real(self):
        from app.services.chunking_service import ChunkingService

        settings = Settings(
            chunk_size=600,
            chunk_overlap=100,
            markdown_chunk_size=1200,
            markdown_chunk_overlap=120,
            dedup_similarity_threshold=0.9,
        )

        service = ChunkingService.from_settings(settings)

        assert service.chunk_size == 600
        assert service.chunk_overlap == 100
        assert service.markdown_chunk_size == 1200
        assert service.markdown_chunk_overlap == 120
        assert service.dedup_similarity_threshold == 0.9

    @patch("app.services.chunking_service.get_settings")
    def test_from_settings_sin_argumentos_usa_get_settings(self, mock_get_settings):
        from app.services.chunking_service import ChunkingService

        mock_get_settings.return_value = Settings(
            chunk_size=750,
            chunk_overlap=150,
            markdown_chunk_size=1300,
            markdown_chunk_overlap=100,
            dedup_similarity_threshold=0.88,
        )

        service = ChunkingService.from_settings()

        mock_get_settings.assert_called_once()
        assert service.chunk_size == 750
        assert service.chunk_overlap == 150
        assert service.markdown_chunk_size == 1300
        assert service.markdown_chunk_overlap == 100
        assert service.dedup_similarity_threshold == 0.88

    def test_from_settings_rechaza_booleans_y_mocks_usando_defaults(self):
        from app.services.chunking_service import ChunkingService

        mock_settings = MagicMock()
        mock_settings.chunk_size = True
        mock_settings.chunk_overlap = False
        mock_settings.markdown_chunk_size = MagicMock()
        mock_settings.markdown_chunk_overlap = True
        mock_settings.dedup_similarity_threshold = True

        service = ChunkingService.from_settings(mock_settings)

        assert service.chunk_size == 900
        assert service.chunk_overlap == 200
        assert service.markdown_chunk_size == 1400
        assert service.markdown_chunk_overlap == 150
        assert service.dedup_similarity_threshold == 0.85

    def test_propiedades_son_solo_lectura(self):
        from app.services.chunking_service import ChunkingService

        service = ChunkingService()

        for attr, value in (
            ("chunk_size", 500),
            ("chunk_overlap", 50),
            ("markdown_chunk_size", 1000),
            ("markdown_chunk_overlap", 100),
            ("dedup_similarity_threshold", 0.5),
        ):
            with pytest.raises(AttributeError):
                setattr(service, attr, value)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"chunk_size": 0},
            {"chunk_size": -10},
            {"chunk_size": True},
            {"chunk_size": False},
            {"chunk_size": "900"},
            {"chunk_overlap": -1},
            {"chunk_overlap": 900},
            {"chunk_overlap": 950},
            {"chunk_overlap": True},
            {"chunk_overlap": False},
            {"markdown_chunk_size": 0},
            {"markdown_chunk_size": -5},
            {"markdown_chunk_size": True},
            {"markdown_chunk_overlap": -1},
            {"markdown_chunk_overlap": 1400},
            {"markdown_chunk_overlap": 1500},
            {"markdown_chunk_overlap": False},
            {"dedup_similarity_threshold": 0},
            {"dedup_similarity_threshold": -0.5},
            {"dedup_similarity_threshold": 1.01},
            {"dedup_similarity_threshold": float("nan")},
            {"dedup_similarity_threshold": float("inf")},
            {"dedup_similarity_threshold": True},
            {"dedup_similarity_threshold": False},
        ],
    )
    def test_validacion_parametros_invalidos_lanza_value_error(self, kwargs):
        from app.services.chunking_service import ChunkingService

        with pytest.raises(ValueError):
            ChunkingService(**kwargs)


class TestChunkingServiceSplitting:
    """Tests de división estructural de documentos Markdown, PDF y Web."""

    def test_markdown_preserva_producto_y_tabla_en_un_chunk(self):
        from app.services.chunking_service import ChunkingService

        catalogo_path = Path(__file__).resolve().parents[2] / "corpus" / "catalogo.md"
        content = catalogo_path.read_text(encoding="utf-8")
        doc = Document(
            page_content=content,
            metadata={"source": "catalogo.md", "source_type": "markdown", "title": "catalogo", "page": None},
        )

        service = ChunkingService(markdown_chunk_size=1400, markdown_chunk_overlap=150)
        chunks = service.chunk_documents([doc])

        uspallata = [
            c for c in chunks
            if "Aparador Uspallata" in c.page_content and "180 x 45 x 75 cm" in c.page_content
        ]
        araucaria = [
            c for c in chunks
            if "Mesa de Centro Araucaria" in c.page_content and "42 kg" in c.page_content
        ]
        belgrano = [
            c for c in chunks
            if "Silla de Trabajo Belgrano" in c.page_content and "EN 1335" in c.page_content
        ]

        assert len(uspallata) >= 1
        assert len(araucaria) >= 1
        assert len(belgrano) >= 1

    def test_markdown_subdivide_secciones_largas_conservando_prefijo(self):
        from app.services.chunking_service import ChunkingService

        long_body = ("Detalle técnico importante. " * 40).strip()
        md = (
            "# Manual de Marca\n\n"
            "## Sección Extensa\n\n"
            "### Subsección A\n"
            f"{long_body}\n"
        )
        doc = Document(
            page_content=md,
            metadata={"source": "manual.md", "source_type": "markdown", "title": "manual", "page": None},
        )

        service = ChunkingService(markdown_chunk_size=400, markdown_chunk_overlap=50)
        chunks = service.chunk_documents([doc])

        assert len(chunks) > 1
        assert all("Sección Extensa" in c.page_content for c in chunks)
        assert all(c.metadata["source"] == "manual.md" for c in chunks)

    def test_pdf_y_web_usan_chunk_size_y_preservan_metadata(self):
        from app.services.chunking_service import ChunkingService

        text = " ".join(
            f"Oración número {i} con información logística de envío al interior."
            for i in range(30)
        )
        doc = Document(
            page_content=text,
            metadata={"source": "politica-de-envios.pdf", "source_type": "pdf", "page": 1},
        )

        service = ChunkingService(chunk_size=500, chunk_overlap=100)
        chunks = service.chunk_documents([doc])

        assert len(chunks) >= 2
        assert all(len(c.page_content) <= 500 for c in chunks)
        assert all(c.metadata["source"] == "politica-de-envios.pdf" for c in chunks)
        assert all(c.metadata["page"] == 1 for c in chunks)

    def test_chunk_documents_entrada_vacia_y_whitespace_retorna_vacio(self):
        from app.services.chunking_service import ChunkingService

        service = ChunkingService()

        assert service.chunk_documents([]) == []
        assert service.chunk_documents([
            Document(page_content="   \n\t ", metadata={"source": "a.md", "source_type": "markdown"}),
            Document(page_content="", metadata={"source": "b.pdf", "source_type": "pdf"}),
        ]) == []

    def test_markdown_sin_encabezados_corto_y_largo(self):
        from app.services.chunking_service import ChunkingService

        service = ChunkingService(markdown_chunk_size=120, markdown_chunk_overlap=20)
        short_doc = Document(
            page_content="Texto corto sin encabezados sobre envíos.",
            metadata={"source": "nota.md", "source_type": "markdown"},
        )
        long_text = " ".join(f"Párrafo informativo número {i} sin títulos." for i in range(20))
        long_doc = Document(
            page_content=long_text,
            metadata={"source": "extenso.md", "source_type": "markdown"},
        )

        short_chunks = service.chunk_documents([short_doc])
        long_chunks = service.chunk_documents([long_doc])

        assert len(short_chunks) == 1
        assert short_chunks[0].metadata["source"] == "nota.md"
        assert "section" not in short_chunks[0].metadata

        assert len(long_chunks) >= 2
        assert all(len(c.page_content) <= 120 for c in long_chunks)
        assert all(c.metadata["source"] == "extenso.md" for c in long_chunks)
        assert all("section" not in c.metadata for c in long_chunks)

    def test_splitters_se_instancian_una_vez_y_se_reutilizan(self):
        from app.services.chunking_service import ChunkingService

        service = ChunkingService(chunk_size=200, chunk_overlap=20, markdown_chunk_size=200, markdown_chunk_overlap=20)
        docs = [
            Document(page_content="# Título\n\nContenido breve.", metadata={"source": "a.md", "source_type": "markdown"}),
            Document(page_content="# Otro\n\nContenido diferente.", metadata={"source": "b.md", "source_type": "markdown"}),
            Document(page_content="Documento PDF con texto suficiente.", metadata={"source": "c.pdf", "source_type": "pdf"}),
        ]

        with patch("app.services.chunking_service.MarkdownHeaderTextSplitter", side_effect=AssertionError("no recrear")), \
             patch("app.services.chunking_service.RecursiveCharacterTextSplitter", side_effect=AssertionError("no recrear")):
            chunks = service.chunk_documents(docs)

        assert len(chunks) == 3


class TestChunkingServiceDeduplication:
    """Tests de deduplicación y casos borde en ChunkingService."""

    def test_deduplicate_chunks_elimina_duplicados_y_preserva_al_menos_uno_por_fuente(self):
        from app.services.chunking_service import ChunkingService

        c1 = Document(
            page_content="La garantía extendida Herencia Viva cubre 10 años en estructura y 5 años en acabados.",
            metadata={"source": "manual-de-marca.md"},
        )
        c2 = Document(
            page_content="La garantía extendida Herencia Viva cubre 10 años en estructura y 5 años en acabados.",
            metadata={"source": "sustentabilidad-materiales.pdf"},
        )
        c3 = Document(
            page_content="La garantía extendida Herencia Viva cubre 10 años en estructura y 5 años en acabados, además de restauración.",
            metadata={"source": "sustentabilidad-materiales.pdf"},
        )

        deduped = ChunkingService(dedup_similarity_threshold=0.85).deduplicate_chunks([c1, c2, c3])

        sources = {c.metadata["source"] for c in deduped}
        assert sources == {"manual-de-marca.md", "sustentabilidad-materiales.pdf"}
        assert len(deduped) == 2
        assert any("restauración" in c.page_content for c in deduped)

    def test_deduplicate_chunks_fuente_con_duplicado_y_chunk_vacio_conserva_un_chunk(self):
        from app.services.chunking_service import ChunkingService

        shared = "La garantía extendida Herencia Viva cubre diez años en estructura."
        c1 = Document(page_content=shared, metadata={"source": "manual.md"})
        c2 = Document(page_content=shared, metadata={"source": "politicas.pdf"})
        c_empty = Document(page_content="   \n\t  ", metadata={"source": "politicas.pdf"})

        deduped = ChunkingService().deduplicate_chunks([c1, c2, c_empty])

        assert len(deduped) == 2
        assert {c.metadata["source"] for c in deduped} == {"manual.md", "politicas.pdf"}
        assert all(c.page_content.strip() for c in deduped)

    def test_deduplicate_chunks_contencion_elimina_subconjunto_corto(self):
        from app.services.chunking_service import ChunkingService

        tokens = [
            "nogal", "roble", "lustrados", "herrajes", "bronce",
            "garantia", "extendida", "certificado", "ensamblaje", "artesanal",
            "cordoba", "mendoza", "envios", "embalaje", "reforzado",
            "mantenimiento", "cera", "natural", "humedad", "proteccion",
        ]
        long_doc = Document(page_content=" ".join(tokens), metadata={"source": "guia.pdf"})
        short_subset = Document(page_content=" ".join(tokens[:10]), metadata={"source": "guia.pdf"})
        unrelated = Document(
            page_content="Política de devoluciones mediante correo postal dentro de treinta días corridos.",
            metadata={"source": "guia.pdf"},
        )

        # Jaccard(20, 10) = 0.50 < 0.85, pero contención = 10/10 = 1.0 >= 0.92
        deduped = ChunkingService(dedup_similarity_threshold=0.85).deduplicate_chunks(
            [long_doc, short_subset, unrelated]
        )

        assert len(deduped) == 2
        assert long_doc in deduped
        assert unrelated in deduped
        assert short_subset not in deduped

    def test_deduplicate_chunks_entradas_vacias_y_solo_whitespace(self):
        from app.services.chunking_service import ChunkingService

        service = ChunkingService()

        assert service.deduplicate_chunks([]) == []
        assert service.deduplicate_chunks([
            Document(page_content="   \n\t ", metadata={"source": "x.pdf"}),
            Document(page_content="", metadata={"source": "y.md"}),
        ]) == []

    def test_deduplicate_chunks_tokeniza_una_vez_y_no_retokeniza_duplicado_exacto(self):
        from app.services import chunking_service as mod

        service = mod.ChunkingService()
        c1 = Document(
            page_content="Mesas de roble macizo con terminación natural al aceite.",
            metadata={"source": "a.md"},
        )
        c2 = Document(
            page_content="Sillas ergonómicas tapizadas en lino gris resistente.",
            metadata={"source": "a.md"},
        )
        c_exact_other_src = Document(
            page_content="Mesas de roble macizo con terminación natural al aceite.",
            metadata={"source": "b.pdf"},
        )

        with patch.object(mod, "_dedup_tokens", wraps=mod._dedup_tokens) as spy_tokens:
            deduped = service.deduplicate_chunks([c1, c2, c_exact_other_src])

        assert len(deduped) == 3
        assert spy_tokens.call_count == 2

    @pytest.mark.parametrize("bad_threshold", [0, -0.2, 1.2, float("nan"), True])
    def test_deduplicate_chunks_threshold_invalido_lanza_value_error(self, bad_threshold):
        from app.services.chunking_service import ChunkingService

        service = ChunkingService()
        doc = Document(page_content="Texto válido.", metadata={"source": "a.md"})

        with pytest.raises(ValueError):
            service.deduplicate_chunks([doc], similarity_threshold=bad_threshold)

    def test_chunk_documents_aplica_deduplicacion(self):
        from app.services.chunking_service import ChunkingService

        service = ChunkingService(chunk_size=500, chunk_overlap=50)
        docs = [
            Document(page_content="Texto repetido exactamente igual para ambos documentos.", metadata={"source": "a.pdf", "source_type": "pdf"}),
            Document(page_content="Texto repetido exactamente igual para ambos documentos.", metadata={"source": "a.pdf", "source_type": "pdf"}),
        ]

        chunks = service.chunk_documents(docs)

        assert len(chunks) == 1


