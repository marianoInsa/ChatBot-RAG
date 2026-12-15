"""Tests para app/services/data_service.py"""
from unittest.mock import patch, MagicMock
from pathlib import Path
from langchain_core.documents import Document
import pytest


class TestDataIngestionService:
    """Tests para la clase DataIngestionService."""

    @patch("app.services.data_service.get_settings")
    def test_persist_path_huggingface(self, mock_get_settings):
        """Debe asignar el path de persistencia correcto para HuggingFace."""
        from langchain_huggingface import HuggingFaceEmbeddings

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = Path("/tmp/vs/hf")
        mock_settings.persist_path_gemini = Path("/tmp/vs/gemini")
        mock_settings.chunk_size = 200
        mock_settings.chunk_overlap = 50
        mock_get_settings.return_value = mock_settings

        mock_embeddings = MagicMock(spec=HuggingFaceEmbeddings)

        from app.services.data_service import DataIngestionService
        service = DataIngestionService(embeddings=mock_embeddings)

        assert service._persist_path == Path("/tmp/vs/hf")

    @patch("app.services.data_service.get_settings")
    def test_persist_path_gemini(self, mock_get_settings):
        """Debe asignar el path de persistencia correcto para Gemini."""
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = Path("/tmp/vs/hf")
        mock_settings.persist_path_gemini = Path("/tmp/vs/gemini")
        mock_settings.chunk_size = 200
        mock_settings.chunk_overlap = 50
        mock_get_settings.return_value = mock_settings

        mock_embeddings = MagicMock(spec=GoogleGenerativeAIEmbeddings)

        from app.services.data_service import DataIngestionService
        service = DataIngestionService(embeddings=mock_embeddings)

        assert service._persist_path == Path("/tmp/vs/gemini")

    @patch("app.services.data_service.get_settings")
    def test_persist_path_no_soportado_lanza_error(self, mock_get_settings):
        """Debe lanzar excepción para tipo de embeddings no soportado."""
        mock_settings = MagicMock()
        mock_settings.chunk_size = 200
        mock_settings.chunk_overlap = 50
        mock_get_settings.return_value = mock_settings

        mock_embeddings = MagicMock()  # sin spec = no es HuggingFace ni Gemini

        from app.services.data_service import DataIngestionService
        with pytest.raises(Exception):
            DataIngestionService(embeddings=mock_embeddings)

    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_load_and_chunk(self, mock_get_settings, mock_load_docs):
        """Debe retornar documentos cargados y chunks."""
        from langchain_huggingface import HuggingFaceEmbeddings

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = Path("/tmp/vs/hf")
        mock_settings.chunk_size = 200
        mock_settings.chunk_overlap = 50
        mock_settings.file_path = Path("/tmp/corpus")
        mock_get_settings.return_value = mock_settings

        mock_load_docs.return_value = [
            Document(page_content="Texto largo " * 50, metadata={"source": "test.pdf"})
        ]

        mock_embeddings = MagicMock(spec=HuggingFaceEmbeddings)

        from app.services.data_service import DataIngestionService
        service = DataIngestionService(embeddings=mock_embeddings)
        all_docs, chunks = service.load_and_chunk()

        assert len(all_docs) == 1
        assert len(chunks) >= 1  # debería generarse al menos un chunk

    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_load_and_chunk_preserva_estructura_markdown(self, mock_get_settings, mock_load_docs):
        """Debe usar chunking estructurado para documentos Markdown."""
        from langchain_huggingface import HuggingFaceEmbeddings

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = Path("/tmp/vs/hf")
        mock_settings.chunk_size = 900
        mock_settings.chunk_overlap = 200
        mock_settings.markdown_chunk_size = 1400
        mock_settings.markdown_chunk_overlap = 150
        mock_settings.file_path = Path("/tmp/corpus")
        mock_get_settings.return_value = mock_settings

        mock_load_docs.return_value = [
            Document(
                page_content="# Catálogo\n\n## 01. Aparador\nMedidas: 180 x 45 x 75 cm\n\n## 02. Silla\nMedidas: 60 x 60 cm",
                metadata={"source": "catalogo.md", "source_type": "markdown"},
            )
        ]

        mock_embeddings = MagicMock(spec=HuggingFaceEmbeddings)

        from app.services.data_service import DataIngestionService
        service = DataIngestionService(embeddings=mock_embeddings)
        all_docs, chunks = service.load_and_chunk()

        assert len(all_docs) == 1
        assert any("Aparador" in c.page_content and "180 x 45 x 75 cm" in c.page_content for c in chunks)

    @patch("app.services.data_service.get_settings")
    def test_load_vector_store_desde_cache(self, mock_get_settings):
        """Debe retornar el vector store si ya está en memoria."""
        from langchain_huggingface import HuggingFaceEmbeddings

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = Path("/tmp/vs/hf")
        mock_settings.chunk_size = 200
        mock_settings.chunk_overlap = 50
        mock_get_settings.return_value = mock_settings

        mock_embeddings = MagicMock(spec=HuggingFaceEmbeddings)

        from app.services.data_service import DataIngestionService
        service = DataIngestionService(embeddings=mock_embeddings)

        mock_vs = MagicMock()
        service._vector_store = mock_vs

        result = service.load_vector_store()
        assert result == mock_vs

    @patch("app.services.data_service.FAISS")
    @patch("app.services.data_service.get_settings")
    def test_load_vector_store_desde_disco(self, mock_get_settings, mock_faiss, tmp_path):
        """Debe cargar el vector store desde disco si existen index.faiss e index.pkl."""
        from langchain_huggingface import HuggingFaceEmbeddings

        persist_dir = tmp_path / "vs" / "hf"
        persist_dir.mkdir(parents=True)
        (persist_dir / "index.faiss").write_bytes(b"FAISS")
        (persist_dir / "index.pkl").write_bytes(b"PKL")

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_settings.chunk_size = 200
        mock_settings.chunk_overlap = 50
        mock_get_settings.return_value = mock_settings

        mock_vs = MagicMock()
        mock_vs.index = MagicMock()
        mock_vs.index.ntotal = 10
        mock_vs.index.d = 384
        mock_faiss.load_local.return_value = mock_vs

        mock_embeddings = MagicMock(spec=HuggingFaceEmbeddings)

        from app.services.data_service import DataIngestionService
        service = DataIngestionService(embeddings=mock_embeddings)
        result = service.load_vector_store()

        mock_faiss.load_local.assert_called_once()
        assert result == mock_vs

    @patch("app.services.data_service.get_settings")
    def test_print_info_sin_vector_store(self, mock_get_settings):
        """Debe loggear warning si el vector store no fue inicializado."""
        from langchain_huggingface import HuggingFaceEmbeddings

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = Path("/tmp/vs/hf")
        mock_settings.chunk_size = 200
        mock_settings.chunk_overlap = 50
        mock_get_settings.return_value = mock_settings

        mock_embeddings = MagicMock(spec=HuggingFaceEmbeddings)

        from app.services.data_service import DataIngestionService
        service = DataIngestionService(embeddings=mock_embeddings)

        # No debería lanzar error
        service.print_vector_store_info()


class TestDataIngestionAtomicity:
    """Tests de rebuild atómico fail-closed sobre disco temporal."""

    def _seed_existing_index(self, persist_dir: Path) -> tuple[str, str]:
        import hashlib

        persist_dir.mkdir(parents=True, exist_ok=True)
        faiss_file = persist_dir / "index.faiss"
        pkl_file = persist_dir / "index.pkl"
        faiss_file.write_bytes(b"OLD_FAISS_INDEX")
        pkl_file.write_bytes(b"OLD_PKL_INDEX")
        return (
            hashlib.sha256(faiss_file.read_bytes()).hexdigest(),
            hashlib.sha256(pkl_file.read_bytes()).hexdigest(),
        )

    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_fallo_web_parcial_preserva_indice_anterior_intacto(self, mock_get_settings, mock_load_docs, tmp_path):
        import hashlib
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        (corpus_dir / "catalogo.md").write_text("# Catálogo\n\nProducto A", encoding="utf-8")

        persist_dir = tmp_path / "vs" / "hf"
        old_hashes = self._seed_existing_index(persist_dir)

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_settings.file_path = corpus_dir
        mock_settings.urls = ["https://example.com/1", "https://example.com/2"]
        mock_settings.chunk_size = 900
        mock_settings.chunk_overlap = 200
        mock_settings.markdown_chunk_size = 1400
        mock_settings.markdown_chunk_overlap = 150
        mock_settings.dedup_similarity_threshold = 0.85
        mock_get_settings.return_value = mock_settings

        # Simula fallo web parcial: solo llegó 1 de las 2 URLs
        mock_load_docs.return_value = [
            Document(page_content="# Catálogo\n\nProducto A", metadata={"source": "catalogo.md", "source_type": "markdown"}),
            Document(page_content="Contenido URL 1", metadata={"source": "https://example.com/1", "source_type": "web"}),
        ]

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        with pytest.raises(RuntimeError, match="Ingesta incompleta"):
            service.vectorize(include_web=True)

        assert hashlib.sha256((persist_dir / "index.faiss").read_bytes()).hexdigest() == old_hashes[0]
        assert hashlib.sha256((persist_dir / "index.pkl").read_bytes()).hexdigest() == old_hashes[1]

    @patch("app.services.data_service.FAISS")
    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_fallo_faiss_preserva_indice_y_limpia_staging(self, mock_get_settings, mock_load_docs, mock_faiss, tmp_path):
        import hashlib
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        (corpus_dir / "catalogo.md").write_text("# Catálogo\n\nProducto A", encoding="utf-8")

        persist_dir = tmp_path / "vs" / "hf"
        old_hashes = self._seed_existing_index(persist_dir)

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_settings.file_path = corpus_dir
        mock_settings.urls = []
        mock_settings.chunk_size = 900
        mock_settings.chunk_overlap = 200
        mock_settings.markdown_chunk_size = 1400
        mock_settings.markdown_chunk_overlap = 150
        mock_settings.dedup_similarity_threshold = 0.85
        mock_get_settings.return_value = mock_settings

        mock_load_docs.return_value = [
            Document(page_content="# Catálogo\n\nProducto A", metadata={"source": "catalogo.md", "source_type": "markdown"}),
        ]
        mock_faiss.from_documents.side_effect = RuntimeError("error embeddings")

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        with pytest.raises(RuntimeError, match="error embeddings"):
            service.vectorize(include_web=False)

        assert hashlib.sha256((persist_dir / "index.faiss").read_bytes()).hexdigest() == old_hashes[0]
        assert hashlib.sha256((persist_dir / "index.pkl").read_bytes()).hexdigest() == old_hashes[1]
        assert not any(p.name.startswith(".hf.staging-") for p in persist_dir.parent.iterdir())

    @patch("app.services.data_service.FAISS")
    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_rebuild_exitoso_reemplaza_atomico_sin_basura(self, mock_get_settings, mock_load_docs, mock_faiss, tmp_path):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        (corpus_dir / "catalogo.md").write_text("# Catálogo\n\nProducto A", encoding="utf-8")

        persist_dir = tmp_path / "vs" / "hf"
        self._seed_existing_index(persist_dir)

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_settings.file_path = corpus_dir
        mock_settings.urls = []
        mock_settings.chunk_size = 900
        mock_settings.chunk_overlap = 200
        mock_settings.markdown_chunk_size = 1400
        mock_settings.markdown_chunk_overlap = 150
        mock_settings.dedup_similarity_threshold = 0.85
        mock_get_settings.return_value = mock_settings

        mock_load_docs.return_value = [
            Document(page_content="# Catálogo\n\nProducto A", metadata={"source": "catalogo.md", "source_type": "markdown"}),
        ]

        def fake_save_local(folder):
            out = Path(folder)
            (out / "index.faiss").write_bytes(b"NEW_FAISS")
            (out / "index.pkl").write_bytes(b"NEW_PKL")

        mock_candidate = MagicMock()
        mock_candidate.save_local.side_effect = fake_save_local
        mock_faiss.from_documents.return_value = mock_candidate

        mock_loaded = MagicMock()
        mock_loaded.index = MagicMock()
        mock_loaded.index.ntotal = 1
        mock_loaded.index.d = 384
        mock_faiss.load_local.return_value = mock_loaded

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        result = service.vectorize(include_web=False)

        assert result is mock_loaded
        mock_faiss.load_local.assert_called_once()
        assert (persist_dir / "index.faiss").read_bytes() == b"NEW_FAISS"
        assert (persist_dir / "index.pkl").read_bytes() == b"NEW_PKL"
        assert not any(p.name.startswith(".hf.") for p in persist_dir.parent.iterdir())


class TestDataIngestionDecouplingAndEdgeCases:
    """Tests de desacoplamiento con ChunkingService y edge cases de persistencia."""

    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_inyectar_chunking_service_personalizado(self, mock_get_settings, mock_load_docs):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.chunking_service import ChunkingService
        from app.services.data_service import DataIngestionService

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = Path("/tmp/vs/hf")
        mock_settings.file_path = Path("/tmp/corpus")
        mock_get_settings.return_value = mock_settings

        mock_load_docs.return_value = [
            Document(
                page_content=" ".join(f"Palabra_{i}" for i in range(40)),
                metadata={"source": "doc.pdf", "source_type": "pdf"},
            )
        ]

        custom_chunker = ChunkingService(chunk_size=120, chunk_overlap=20)
        with patch.object(ChunkingService, "from_settings") as mock_from_settings:
            service = DataIngestionService(
                embeddings=MagicMock(spec=HuggingFaceEmbeddings),
                chunking_service=custom_chunker,
            )
            docs, chunks = service.load_and_chunk(include_web=False)

        mock_from_settings.assert_not_called()
        assert service.chunking_service is custom_chunker
        assert len(docs) == 1
        assert len(chunks) >= 2
        assert all(len(c.page_content) <= 120 for c in chunks)

    @patch("app.services.data_service.FAISS")
    @patch("app.services.data_service.get_settings")
    def test_inicializacion_lazy_chunking_service_en_load_vector_store(
        self, mock_get_settings, mock_faiss, tmp_path
    ):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.chunking_service import ChunkingService
        from app.services.data_service import DataIngestionService

        persist_dir = tmp_path / "vs" / "hf"
        persist_dir.mkdir(parents=True)
        (persist_dir / "index.faiss").write_bytes(b"FAISS")
        (persist_dir / "index.pkl").write_bytes(b"PKL")

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_settings.chunk_size = 900
        mock_settings.chunk_overlap = 200
        mock_settings.markdown_chunk_size = 1400
        mock_settings.markdown_chunk_overlap = 150
        mock_settings.dedup_similarity_threshold = 0.85
        mock_get_settings.return_value = mock_settings

        mock_vs = MagicMock()
        mock_vs.index.ntotal = 5
        mock_vs.index.d = 384
        mock_faiss.load_local.return_value = mock_vs

        with patch.object(
            ChunkingService, "from_settings", wraps=ChunkingService.from_settings
        ) as spy_from_settings:
            service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
            service.load_vector_store()

            spy_from_settings.assert_not_called()
            assert not hasattr(service, "_text_splitter")

            first = service.chunking_service
            second = service.chunking_service

            spy_from_settings.assert_called_once_with(mock_settings)
            assert first is second

    @pytest.mark.parametrize("existing_files", [[], ["index.faiss"], ["index.pkl"]])
    @patch("app.services.data_service.FAISS")
    @patch("app.services.data_service.get_settings")
    def test_load_vector_store_directorio_vacio_o_incompleto_dispara_vectorize(
        self, mock_get_settings, mock_faiss, tmp_path, existing_files
    ):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        persist_dir = tmp_path / "vs" / "hf"
        persist_dir.mkdir(parents=True)
        for name in existing_files:
            (persist_dir / name).write_bytes(b"PARTIAL")

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_get_settings.return_value = mock_settings

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        expected_vs = MagicMock()
        with patch.object(service, "vectorize", return_value=expected_vs) as mock_vectorize:
            result = service.load_vector_store()

        mock_faiss.load_local.assert_not_called()
        mock_vectorize.assert_called_once_with()
        assert result is expected_vs

    @patch("app.services.data_service.get_settings")
    def test_swap_atomico_rollback_restaura_indice_si_falla_move_de_staging(
        self, mock_get_settings, tmp_path
    ):
        import shutil
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        persist_dir = tmp_path / "vs" / "hf"
        persist_dir.mkdir(parents=True)
        (persist_dir / "index.faiss").write_bytes(b"OLD_FAISS")
        (persist_dir / "index.pkl").write_bytes(b"OLD_PKL")

        staging_dir = tmp_path / "vs" / ".hf.staging-test"
        staging_dir.mkdir(parents=True)
        (staging_dir / "index.faiss").write_bytes(b"NEW_FAISS")
        (staging_dir / "index.pkl").write_bytes(b"NEW_PKL")

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_get_settings.return_value = mock_settings

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))

        real_move = shutil.move
        move_calls = 0

        def flaky_move(src, dst):
            nonlocal move_calls
            move_calls += 1
            if move_calls == 2:
                raise OSError("disk full")
            return real_move(src, dst)

        with patch("app.services.data_service.shutil.move", side_effect=flaky_move):
            with pytest.raises(OSError, match="disk full"):
                service._swap_directory_atomic(staging_dir)

        assert (persist_dir / "index.faiss").read_bytes() == b"OLD_FAISS"
        assert (persist_dir / "index.pkl").read_bytes() == b"OLD_PKL"
        assert not any(p.name.startswith(".hf.backup-") for p in persist_dir.parent.iterdir())

    @patch("app.services.data_service.load_documents", return_value=[])
    @patch("app.services.data_service.get_settings")
    def test_vectorize_sin_documentos_lanza_value_error(self, mock_get_settings, mock_load_docs, tmp_path):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = tmp_path / "vs" / "hf"
        mock_settings.file_path = tmp_path / "corpus"
        mock_get_settings.return_value = mock_settings

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        with pytest.raises(ValueError, match="No se cargaron documentos"):
            service.vectorize(include_web=False)

    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_vectorize_sin_chunks_lanza_value_error(self, mock_get_settings, mock_load_docs, tmp_path):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = tmp_path / "vs" / "hf"
        mock_settings.file_path = tmp_path / "corpus"
        mock_settings.chunk_size = 900
        mock_settings.chunk_overlap = 200
        mock_settings.markdown_chunk_size = 1400
        mock_settings.markdown_chunk_overlap = 150
        mock_settings.dedup_similarity_threshold = 0.85
        mock_get_settings.return_value = mock_settings

        mock_load_docs.return_value = [
            Document(page_content="   \n\t ", metadata={"source": "vacio.md", "source_type": "markdown"})
        ]

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        with pytest.raises(ValueError, match="No se cargaron documentos"):
            service.vectorize(include_web=False)

    @patch("app.services.data_service.FAISS")
    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_vectorize_staging_sin_archivos_de_indice_lanza_runtime_error_y_limpia(
        self, mock_get_settings, mock_load_docs, mock_faiss, tmp_path
    ):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        (corpus_dir / "catalogo.md").write_text("# Catálogo\n\nProducto A", encoding="utf-8")

        persist_dir = tmp_path / "vs" / "hf"
        persist_dir.mkdir(parents=True)
        (persist_dir / "index.faiss").write_bytes(b"OLD_FAISS")
        (persist_dir / "index.pkl").write_bytes(b"OLD_PKL")

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_settings.file_path = corpus_dir
        mock_settings.urls = []
        mock_settings.chunk_size = 900
        mock_settings.chunk_overlap = 200
        mock_settings.markdown_chunk_size = 1400
        mock_settings.markdown_chunk_overlap = 150
        mock_settings.dedup_similarity_threshold = 0.85
        mock_get_settings.return_value = mock_settings

        mock_load_docs.return_value = [
            Document(page_content="# Catálogo\n\nProducto A", metadata={"source": "catalogo.md", "source_type": "markdown"})
        ]
        mock_faiss.from_documents.return_value = MagicMock()

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        with pytest.raises(RuntimeError, match="staging"):
            service.vectorize(include_web=False)

        assert (persist_dir / "index.faiss").read_bytes() == b"OLD_FAISS"
        assert not any(p.name.startswith(".hf.staging-") for p in persist_dir.parent.iterdir())

    @patch("app.services.data_service.FAISS")
    @patch("app.services.data_service.load_documents")
    @patch("app.services.data_service.get_settings")
    def test_vectorize_indice_cero_vectores_lanza_runtime_error_y_limpia(
        self, mock_get_settings, mock_load_docs, mock_faiss, tmp_path
    ):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        (corpus_dir / "catalogo.md").write_text("# Catálogo\n\nProducto A", encoding="utf-8")

        persist_dir = tmp_path / "vs" / "hf"
        persist_dir.mkdir(parents=True)
        (persist_dir / "index.faiss").write_bytes(b"OLD_FAISS")
        (persist_dir / "index.pkl").write_bytes(b"OLD_PKL")

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = persist_dir
        mock_settings.file_path = corpus_dir
        mock_settings.urls = []
        mock_settings.chunk_size = 900
        mock_settings.chunk_overlap = 200
        mock_settings.markdown_chunk_size = 1400
        mock_settings.markdown_chunk_overlap = 150
        mock_settings.dedup_similarity_threshold = 0.85
        mock_get_settings.return_value = mock_settings

        mock_load_docs.return_value = [
            Document(page_content="# Catálogo\n\nProducto A", metadata={"source": "catalogo.md", "source_type": "markdown"})
        ]

        def fake_save_local(folder):
            out = Path(folder)
            (out / "index.faiss").write_bytes(b"EMPTY_FAISS")
            (out / "index.pkl").write_bytes(b"EMPTY_PKL")

        mock_candidate = MagicMock()
        mock_candidate.save_local.side_effect = fake_save_local
        mock_faiss.from_documents.return_value = mock_candidate

        mock_empty_vs = MagicMock()
        mock_empty_vs.index.ntotal = 0
        mock_faiss.load_local.return_value = mock_empty_vs

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        with pytest.raises(RuntimeError, match="vacío"):
            service.vectorize(include_web=False)

        assert (persist_dir / "index.faiss").read_bytes() == b"OLD_FAISS"
        assert not any(p.name.startswith(".hf.staging-") for p in persist_dir.parent.iterdir())

    @patch("app.services.data_service.get_settings")
    def test_expected_sources_reutiliza_extensiones_soportadas(self, mock_get_settings, tmp_path):
        from langchain_huggingface import HuggingFaceEmbeddings
        from app.services.data_service import DataIngestionService

        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        (corpus_dir / "a.md").write_text("# A", encoding="utf-8")
        (corpus_dir / "b.PDF").write_bytes(b"%PDF")
        (corpus_dir / "ignorado.txt").write_text("txt", encoding="utf-8")

        mock_settings = MagicMock()
        mock_settings.persist_path_huggingface = tmp_path / "vs" / "hf"
        mock_settings.file_path = corpus_dir
        mock_get_settings.return_value = mock_settings

        service = DataIngestionService(embeddings=MagicMock(spec=HuggingFaceEmbeddings))
        assert service._expected_sources(include_web=False) == {"a.md", "b.PDF"}

        mock_settings.file_path = corpus_dir / "ignorado.txt"
        assert service._expected_sources(include_web=False) == set()

