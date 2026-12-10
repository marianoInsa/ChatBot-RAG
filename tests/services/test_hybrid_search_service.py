"""Tests unitarios para app/services/hybrid_search_service.py."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.services.hybrid_search_service import (
    build_hybrid_retriever,
    extract_documents_from_vector_store,
    get_cached_bm25_retriever,
    preprocess_es,
)


def test_preprocess_es_elimina_stopwords_y_aplica_stemming():
    tokens = preprocess_es("Los perros corren rápido por el parque y la plaza")

    assert "los" not in tokens
    assert "el" not in tokens
    assert "por" not in tokens
    assert "y" not in tokens
    assert "perr" in tokens
    assert "corr" in tokens
    assert "parqu" in tokens


class _FakeVectorStore:
    def __init__(self, docs: list[Document]):
        self.docstore = SimpleNamespace(_dict={str(i): d for i, d in enumerate(docs)})


def test_get_cached_bm25_retriever_recupera_y_cachea_por_doc_count_y_k():
    docs = [
        Document(page_content="Sofá Patagonia tapizado en lino.", metadata={"source": "a.md"}),
        Document(page_content="Silla de Trabajo Belgrano con certificación EN 1335.", metadata={"source": "b.md"}),
        Document(page_content="Mesa de Noche Aconcagua de roble.", metadata={"source": "c.md"}),
    ]
    vs = _FakeVectorStore(docs)

    assert get_cached_bm25_retriever(vs, [], k=2) is None
    assert get_cached_bm25_retriever(vs, docs, k=0) is None

    r1 = get_cached_bm25_retriever(vs, docs, k=2)
    r2 = get_cached_bm25_retriever(vs, docs, k=2)
    r3 = get_cached_bm25_retriever(vs, docs, k=3)

    assert isinstance(r1, BM25Retriever)
    assert r1 is r2
    assert r3 is not r1

    results = r1.invoke("¿Qué certificación tiene la Silla Belgrano?")
    assert len(results) == 2
    assert "EN 1335" in results[0].page_content


def test_build_hybrid_retriever_usa_ensemble_y_deduplica():
    doc_a = Document(page_content="Sofa Patagonia", metadata={"source": "a.md"})
    doc_b = Document(page_content="Butaca Mendoza", metadata={"source": "b.md"})
    doc_c = Document(page_content="Silla Belgrano", metadata={"source": "c.md"})
    docs = [doc_c, doc_b, doc_a]
    vs = _FakeVectorStore(docs)
    dense = RunnableLambda(lambda _q: [doc_c, doc_b])

    retriever = build_hybrid_retriever(vs, dense, docs, bm25_k=3, rrf_k=60)

    assert isinstance(retriever, EnsembleRetriever)
    assert retriever.weights == [0.5, 0.5]
    assert retriever.c == 60
    results = retriever.invoke("Butaca Mendoza")
    assert results[0] == doc_b
    assert len({d.page_content for d in results}) == len(results)


def test_build_hybrid_retriever_cae_a_dense_si_no_hay_docs():
    vs = MagicMock()
    dense = RunnableLambda(lambda _q: [Document(page_content="Doc A")])

    retriever = build_hybrid_retriever(vs, dense, [])
    assert retriever is dense


def test_extract_documents_ignora_mocks():
    assert extract_documents_from_vector_store(MagicMock()) == []

    doc = Document(page_content="Texto", metadata={"source": "a.md"})
    vs = SimpleNamespace(docstore=SimpleNamespace(_dict={"1": doc}))
    assert extract_documents_from_vector_store(vs) == [doc]
