import logging
from pathlib import Path
import shutil
from typing import List, Tuple
from uuid import uuid4

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config.config import get_settings
from app.loaders.loader import load_documents
from app.loaders.normalizer import sanitize_source
from app.services.chunking import split_documents_structured

logger = logging.getLogger(__name__)


class DataIngestionService:
    def __init__(self, embeddings: Embeddings):
        self.settings = get_settings()
        self._embeddings: Embeddings = embeddings
        self._persist_path = self._set_persist_path()
        self._chunk_size = (
            self.settings.chunk_size
            if isinstance(self.settings.chunk_size, int)
            else 900
        )
        self._chunk_overlap = (
            self.settings.chunk_overlap
            if isinstance(self.settings.chunk_overlap, int)
            else 200
        )
        raw_md_size = getattr(self.settings, "markdown_chunk_size", None)
        self._markdown_chunk_size = (
            raw_md_size
            if isinstance(raw_md_size, int)
            else max(self._chunk_size, 1400)
        )
        raw_md_overlap = getattr(self.settings, "markdown_chunk_overlap", None)
        self._markdown_chunk_overlap = (
            raw_md_overlap
            if isinstance(raw_md_overlap, int)
            else min(self._chunk_overlap, 150)
        )
        raw_dedup = getattr(self.settings, "dedup_similarity_threshold", None)
        self._dedup_similarity_threshold = (
            float(raw_dedup) if isinstance(raw_dedup, (int, float)) else 0.85
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", " ", ""],
        )
        self._vector_store = None

    def _set_persist_path(self) -> Path:
        if isinstance(self._embeddings, HuggingFaceEmbeddings):
            return self.settings.persist_path_huggingface
        if isinstance(self._embeddings, GoogleGenerativeAIEmbeddings):
            return self.settings.persist_path_gemini
        logger.error("Tipo de embeddings no soportado para persistencia.")
        raise ValueError("Tipo de embeddings no soportado para persistencia.")

    def load_and_chunk(self, *, include_web: bool = True) -> Tuple[List[Document], List[Document]]:
        all_docs = load_documents(self.settings.file_path, include_web=include_web)
        chunks = split_documents_structured(
            all_docs,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            markdown_chunk_size=self._markdown_chunk_size,
            markdown_chunk_overlap=self._markdown_chunk_overlap,
            dedup_similarity_threshold=self._dedup_similarity_threshold,
        )
        return all_docs, chunks

    def _expected_sources(self, *, include_web: bool) -> set[str]:
        expected: set[str] = set()
        file_path = Path(self.settings.file_path)
        if file_path.exists():
            if file_path.is_dir():
                for candidate in file_path.glob("**/*"):
                    if candidate.is_file() and candidate.suffix.lower() in {".pdf", ".md"}:
                        expected.add(candidate.name)
            elif file_path.is_file() and file_path.suffix.lower() in {".pdf", ".md"}:
                expected.add(file_path.name)

        if include_web:
            urls = getattr(self.settings, "urls", None)
            if isinstance(urls, list):
                for url in urls:
                    clean = sanitize_source(url)
                    if clean:
                        expected.add(clean)
        return expected

    def _validate_ingested_sources(self, chunks: List[Document], *, include_web: bool) -> None:
        expected = self._expected_sources(include_web=include_web)
        if not expected:
            return
        actual = {
            src
            for chunk in chunks
            if (src := sanitize_source(chunk.metadata.get("source"))) is not None
        }
        missing = sorted(expected - actual)
        if missing:
            raise RuntimeError(
                f"Ingesta incompleta; faltan fuentes esperadas ({len(missing)}): {missing}"
            )

    def _swap_directory_atomic(self, staging_dir: Path) -> None:
        target = Path(self._persist_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        backup_dir = target.parent / f".{target.name}.backup-{uuid4().hex}"

        if target.exists():
            shutil.move(str(target), str(backup_dir))
        try:
            shutil.move(str(staging_dir), str(target))
        except Exception:
            if backup_dir.exists() and not target.exists():
                shutil.move(str(backup_dir), str(target))
            raise
        else:
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

    def vectorize(self, *, include_web: bool = True) -> FAISS:
        loaded_docs, chunks = self.load_and_chunk(include_web=include_web)
        if not loaded_docs or not chunks:
            logger.warning("No se cargaron documentos.")
            raise ValueError("No se cargaron documentos para vectorizar.")

        self._validate_ingested_sources(chunks, include_web=include_web)

        logger.info("Documentos cargados: %d", len(loaded_docs))
        logger.info("Chunks generados: %d", len(chunks))

        target = Path(self._persist_path)
        staging_dir = target.parent / f".{target.name}.staging-{uuid4().hex}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            ids = [str(uuid4()) for _ in chunks]
            candidate_store = FAISS.from_documents(
                documents=chunks,
                embedding=self._embeddings,
                ids=ids,
            )
            candidate_store.save_local(str(staging_dir))

            if not (staging_dir / "index.faiss").exists() or not (staging_dir / "index.pkl").exists():
                raise RuntimeError("Faltan archivos index.faiss o index.pkl en staging.")

            verified_store = FAISS.load_local(
                str(staging_dir),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            if not verified_store or verified_store.index.ntotal == 0:
                logger.warning("El vector store generado está vacío.")
                raise RuntimeError("El vector store generado está vacío.")

            self._swap_directory_atomic(staging_dir)
            self._vector_store = FAISS.load_local(
                str(target),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            self.print_vector_store_info()
            return self._vector_store
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    def print_vector_store_info(self):
        if self._vector_store is None:
            logger.warning("El vector store no ha sido inicializado.")
            return
        logger.info("--- INFORMACIÓN DEL VECTOR STORE ---")
        logger.info(f"Modelo de Embeddings:\t{type(self._embeddings).__name__}")
        logger.info(f"Almacenamiento:\t{self._persist_path}")
        logger.info(f"Índice:\t\t{self._vector_store.index.ntotal}")
        logger.info(f"Dimensión:\t{self._vector_store.index.d}")
        logger.info("-------------------------------------")

    def load_vector_store(self) -> FAISS:
        if self._vector_store is not None:
            return self._vector_store

        if self._persist_path.exists():
            logger.info(f"Cargando vector store desde: {self._persist_path}")
            self._vector_store = FAISS.load_local(
                self._persist_path,
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            self.print_vector_store_info()
            return self._vector_store

        logger.info("El vector store aún no ha sido creado. Iniciando vectorización...")
        return self.vectorize()


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    from app.embedding_models.huggingface import get_huggingface_embeddings

    data_service = DataIngestionService(embeddings=get_huggingface_embeddings())
    vector_store = data_service.vectorize()
    print("--- INFORMACION DEL PIPELINE ---")
    print(f"Fuente de datos          : {data_service.settings.file_path}")
    print(f"Chunks generados         : {vector_store.index.ntotal}")
    print(f"Tamaño de chunk          : {data_service._chunk_size}")
    print(f"Overlap de chunk         : {data_service._chunk_overlap}")
    print(f"Modelo de embeddings     : {data_service._embeddings}")
    print(f"Dimensión de embeddings  : {vector_store.index.d}")
