"""Tests unitarios para app/services/hybrid_retriever.py."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.services.hybrid_retriever import (
    BM25Index,
    HybridRRFRetriever,
    extract_documents_from_vector_store,
    get_cached_bm25_index,
    tokenize_spanish,
)


def test_tokenize_spanish_elimina_stopwords_y_preserva_terminos_tecnicos():
    tokens = tokenize_spanish("¿Cuánto cuesta el Escritorio Costa ($250.000) o la Silla EN 1335? #87A96B 36,6% ventas@hermanosjota.com.ar")

    assert "el" not in tokens
    assert "la" not in tokens
    assert "cuanto" not in tokens
    assert "escritorio" in tokens
    assert "costa" in tokens
    assert "$250.000" in tokens
    assert "1335" in tokens
    assert "#87a96b" in tokens
    assert "36,6%" in tokens
    assert "ventas@hermanosjota.com.ar" in tokens


def test_bm25_index_recupera_documento_con_termino_exacto():
    docs = [
        Document(page_content="Sofá Patagonia tapizado en lino.", metadata={"source": "a.md", "page": None}),
        Document(page_content="Silla de Trabajo Belgrano con certificación EN 1335.", metadata={"source": "b.md", "page": None}),
        Document(page_content="Mesa de Noche Aconcagua de roble.", metadata={"source": "c.md", "page": None}),
    ]
    index = BM25Index(docs)

    results = index.search("¿Qué certificación tiene la Silla Belgrano?", k=2)

    assert len(results) >= 1
    assert "EN 1335" in results[0].page_content


def test_hybrid_rrf_retriever_fusiona_y_deduplica():
    doc_a = Document(page_content="Sofa Patagonia", metadata={"source": "a.md", "page": None})
    doc_b = Document(page_content="Butaca Mendoza", metadata={"source": "b.md", "page": None})
    doc_c = Document(page_content="Silla Belgrano", metadata={"source": "c.md", "page": None})

    dense = MagicMock()
    dense.invoke.return_value = [doc_a, doc_b]
    bm25 = BM25Index([doc_c, doc_b, doc_a])

    retriever = HybridRRFRetriever(dense_retriever=dense, bm25_index=bm25, k=2, bm25_k=3, rrf_k=60)
    results = retriever.invoke("Butaca Mendoza")

    assert len(results) == 2
    assert results[0] == doc_b


def test_hybrid_rrf_retriever_cae_a_dense_si_bm25_esta_vacio():
    doc_a = Document(page_content="Doc A", metadata={"source": "a.md", "page": None})
    dense = MagicMock()
    dense.invoke.return_value = [doc_a]

    retriever = HybridRRFRetriever(dense_retriever=dense, bm25_index=None, k=5)
    assert retriever.invoke("hola") == [doc_a]


def test_extract_documents_ignora_mocks_y_cachea_bm25():
    assert extract_documents_from_vector_store(MagicMock()) == []

    class FakeVectorStore:
        def __init__(self, docstore):
            self.docstore = docstore

    docs = [Document(page_content="Texto", metadata={"source": "a.md"})]
    vs = FakeVectorStore(SimpleNamespace(_dict={"1": docs[0]}))
    extracted = extract_documents_from_vector_store(vs)
    assert extracted == docs

    idx1 = get_cached_bm25_index(vs, extracted)
    idx2 = get_cached_bm25_index(vs, extracted)
    assert idx1 is idx2
