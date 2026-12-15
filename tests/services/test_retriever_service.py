"""Tests unitarios para app/services/retriever_service.py."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
import pytest

from app.config.config import Settings


class TestRetrieverServiceConfig:
    """Tests de configuración, validación y propiedades de RetrieverService."""

    def test_from_settings_con_settings_real(self):
        from app.services.retriever_service import RetrieverService

        vs = MagicMock()
        settings = Settings(
            mmr_k=10,
            mmr_fetch_k=25,
            mmr_lambda_mult=0.7,
            hybrid_k=8,
            hybrid_bm25_k=15,
            hybrid_rrf_k=40,
            retrieval_mode="lexical",
        )

        service = RetrieverService.from_settings(vs, settings)

        assert service.vector_store is vs
        assert service.mmr_k == 10
        assert service.mmr_fetch_k == 25
        assert service.mmr_lambda_mult == 0.7
        assert service.hybrid_k == 8
        assert service.hybrid_bm25_k == 15
        assert service.hybrid_rrf_k == 40
        assert service.weights == (0.5, 0.5)
        assert service.default_mode == "lexical"

    @patch("app.services.retriever_service.get_settings")
    def test_from_settings_sin_argumentos_usa_get_settings(self, mock_get_settings):
        from app.services.retriever_service import RetrieverService

        vs = MagicMock()
        mock_get_settings.return_value = Settings(
            mmr_k=12,
            mmr_fetch_k=30,
            mmr_lambda_mult=0.6,
            hybrid_k=9,
            hybrid_bm25_k=18,
            hybrid_rrf_k=50,
        )

        service = RetrieverService.from_settings(vs)

        mock_get_settings.assert_called_once()
        assert service.mmr_k == 12
        assert service.mmr_fetch_k == 30
        assert service.mmr_lambda_mult == 0.6
        assert service.hybrid_k == 9
        assert service.hybrid_bm25_k == 18
        assert service.hybrid_rrf_k == 50

    def test_from_settings_rechaza_booleans_y_mocks_usando_defaults(self):
        from app.services.retriever_service import RetrieverService

        vs = MagicMock()
        mock_settings = MagicMock()
        mock_settings.mmr_k = True
        mock_settings.mmr_fetch_k = False
        mock_settings.mmr_lambda_mult = True
        mock_settings.hybrid_k = MagicMock()
        mock_settings.hybrid_bm25_k = "30"
        mock_settings.hybrid_rrf_k = False
        mock_settings.retrieval_mode = True

        service = RetrieverService.from_settings(vs, mock_settings)

        assert service.mmr_k == 20
        assert service.mmr_fetch_k == 50
        assert service.mmr_lambda_mult == 0.5
        assert service.hybrid_k == 14
        assert service.hybrid_bm25_k == 30
        assert service.hybrid_rrf_k == 60
        assert service.default_mode == "hybrid"

    def test_from_settings_rechaza_rangos_numericos_invalidos(self):
        from app.services.retriever_service import RetrieverService

        vs = MagicMock()
        with pytest.raises(ValueError):
            RetrieverService.from_settings(vs, Settings(mmr_k=60, mmr_fetch_k=50))
        with pytest.raises(ValueError):
            RetrieverService.from_settings(vs, Settings(mmr_k=0))
        with pytest.raises(ValueError):
            RetrieverService.from_settings(vs, SimpleNamespace(retrieval_mode="invalid"))

    def test_propiedades_son_solo_lectura(self):
        from app.services.retriever_service import RetrieverService

        service = RetrieverService(MagicMock())

        for attr, value in (
            ("vector_store", MagicMock()),
            ("mmr_k", 5),
            ("mmr_fetch_k", 10),
            ("mmr_lambda_mult", 0.2),
            ("hybrid_k", 7),
            ("hybrid_bm25_k", 15),
            ("hybrid_rrf_k", 30),
            ("weights", (0.7, 0.3)),
            ("default_mode", "dense"),
            ("is_hybrid", True),
        ):
            with pytest.raises(AttributeError):
                setattr(service, attr, value)

    def test_init_es_lazy_sin_efectos_secundarios(self):
        from app.services.retriever_service import RetrieverService

        mock_vs = MagicMock()
        service = RetrieverService(mock_vs)

        mock_vs.as_retriever.assert_not_called()
        assert service.is_hybrid is False

    def test_acepta_limites_validos_de_configuracion(self):
        from app.services.retriever_service import RetrieverService

        vs = MagicMock()
        s1 = RetrieverService(
            vs, mmr_k=10, mmr_fetch_k=10, mmr_lambda_mult=0.0, weights=(1.0, 0.0), default_mode="dense"
        )
        s2 = RetrieverService(
            vs, mmr_k=10, mmr_fetch_k=10, mmr_lambda_mult=1.0, weights=(0.0, 1.0), default_mode="lexical"
        )
        s3 = RetrieverService(vs, default_mode="hybrid")

        assert s1.mmr_fetch_k == 10
        assert s1.mmr_lambda_mult == 0.0
        assert s1.weights == (1.0, 0.0)
        assert s1.default_mode == "dense"
        assert s2.mmr_lambda_mult == 1.0
        assert s2.weights == (0.0, 1.0)
        assert s2.default_mode == "lexical"
        assert s3.default_mode == "hybrid"

    @pytest.mark.parametrize(
        "use_none_vs,kwargs",
        [
            (True, {}),
            (False, {"mmr_k": 0}),
            (False, {"mmr_k": -1}),
            (False, {"mmr_k": True}),
            (False, {"mmr_k": False}),
            (False, {"mmr_k": "20"}),
            (False, {"mmr_k": 1.5}),
            (False, {"mmr_fetch_k": 0}),
            (False, {"mmr_fetch_k": -5}),
            (False, {"mmr_fetch_k": 19}),
            (False, {"mmr_fetch_k": True}),
            (False, {"mmr_fetch_k": False}),
            (False, {"mmr_fetch_k": "50"}),
            (False, {"mmr_lambda_mult": -0.01}),
            (False, {"mmr_lambda_mult": 1.01}),
            (False, {"mmr_lambda_mult": float("nan")}),
            (False, {"mmr_lambda_mult": float("inf")}),
            (False, {"mmr_lambda_mult": float("-inf")}),
            (False, {"mmr_lambda_mult": True}),
            (False, {"mmr_lambda_mult": False}),
            (False, {"mmr_lambda_mult": "0.5"}),
            (False, {"hybrid_k": 0}),
            (False, {"hybrid_k": -1}),
            (False, {"hybrid_k": True}),
            (False, {"hybrid_k": False}),
            (False, {"hybrid_k": "14"}),
            (False, {"hybrid_bm25_k": 0}),
            (False, {"hybrid_bm25_k": -1}),
            (False, {"hybrid_bm25_k": True}),
            (False, {"hybrid_bm25_k": False}),
            (False, {"hybrid_bm25_k": "30"}),
            (False, {"hybrid_rrf_k": 0}),
            (False, {"hybrid_rrf_k": -1}),
            (False, {"hybrid_rrf_k": True}),
            (False, {"hybrid_rrf_k": False}),
            (False, {"hybrid_rrf_k": "60"}),
            (False, {"weights": ()}),
            (False, {"weights": (0.5,)}),
            (False, {"weights": (0.5, 0.3, 0.2)}),
            (False, {"weights": (0.0, 0.0)}),
            (False, {"weights": (-0.1, 0.5)}),
            (False, {"weights": (0.5, float("nan"))}),
            (False, {"weights": (0.5, float("inf"))}),
            (False, {"weights": (True, 0.5)}),
            (False, {"weights": ("0.5", 0.5)}),
            (False, {"default_mode": ""}),
            (False, {"default_mode": "DENSE"}),
            (False, {"default_mode": "bm25"}),
            (False, {"default_mode": None}),
            (False, {"default_mode": True}),
            (False, {"default_mode": 123}),
        ],
    )
    def test_validacion_parametros_invalidos_lanza_value_error(self, use_none_vs, kwargs):
        from app.services.retriever_service import RetrieverService

        vs = None if use_none_vs else MagicMock()
        with pytest.raises(ValueError):
            RetrieverService(vs, **kwargs)


class TestRetrieverServicePreprocessingAndFallback:
    """Tests para preprocesamiento español, docstore y fallback denso."""

    def test_preprocess_es_elimina_stopwords_y_aplica_stemming(self):
        from app.services.retriever_service import preprocess_es

        assert preprocess_es("") == []
        tokens = preprocess_es("Los perros corren rápido por el parque y la plaza")
        assert "los" not in tokens
        assert "el" not in tokens
        assert "por" not in tokens
        assert "y" not in tokens
        assert "perr" in tokens
        assert "corr" in tokens
        assert "parqu" in tokens

    def test_preprocess_es_descarga_stopwords_si_falta_recurso_nltk(self):
        from app.services.retriever_service import _get_spanish_stopwords, preprocess_es

        _get_spanish_stopwords.cache_clear()
        try:
            with patch("app.services.retriever_service.stopwords.words") as mock_words, \
                 patch("app.services.retriever_service.nltk.download") as mock_download:
                mock_words.side_effect = [LookupError("missing"), ["los", "de"]]
                tokens = preprocess_es("Los muebles de roble")

            mock_download.assert_called_once_with("stopwords", quiet=True)
            assert "los" not in tokens
            assert "de" not in tokens
            assert "muebl" in tokens
        finally:
            _get_spanish_stopwords.cache_clear()

    def test_extract_documents_ignora_mocks_y_entradas_no_document(self):
        from app.services.retriever_service import _extract_documents_from_vector_store

        assert _extract_documents_from_vector_store(MagicMock()) == []
        empty_vs = SimpleNamespace(docstore=SimpleNamespace(_dict={}))
        assert _extract_documents_from_vector_store(empty_vs) == []

        doc = Document(page_content="Texto", metadata={"source": "a.md"})
        mixed_vs = SimpleNamespace(
            docstore=SimpleNamespace(_dict={"1": doc, "2": "no-doc", "3": 123})
        )
        assert _extract_documents_from_vector_store(mixed_vs) == [doc]

    def test_retrieve_fallback_denso_en_mock_o_docstore_vacio_sin_truncar_a_hybrid_k(self):
        from app.services.retriever_service import RetrieverService

        dense_docs = [
            Document(page_content=f"Doc {i}", metadata={"source": f"{i}.md"})
            for i in range(4)
        ]
        mock_vs = MagicMock()
        mock_vs.as_retriever.return_value = RunnableLambda(lambda _q: dense_docs)

        service = RetrieverService(
            mock_vs,
            mmr_k=4,
            mmr_fetch_k=12,
            mmr_lambda_mult=0.4,
            hybrid_k=2,
        )
        with patch("app.services.retriever_service.BM25Retriever.from_documents") as mock_bm25:
            results = service.retrieve("consulta")

        mock_vs.as_retriever.assert_called_once_with(
            search_type="mmr",
            search_kwargs={"k": 4, "fetch_k": 12, "lambda_mult": 0.4},
        )
        mock_bm25.assert_not_called()
        assert service.is_hybrid is False
        assert results == dense_docs


class _FakeVectorStore:
    def __init__(self, docs: list[Document], dense_fn=None):
        self.docstore = SimpleNamespace(_dict={str(i): d for i, d in enumerate(docs)})
        self._dense_fn = dense_fn or (lambda _q: docs)
        self.as_retriever_calls = 0

    def as_retriever(self, **_kwargs):
        self.as_retriever_calls += 1
        return RunnableLambda(self._dense_fn)


class _UnhashableFakeVectorStore(_FakeVectorStore):
    __hash__ = None  # type: ignore[assignment]


class TestRetrieverServiceHybridAndWarmup:
    """Tests para fusión híbrida RRF, caché BM25, truncado hybrid_k y warmup()."""

    def test_retrieve_hibrido_fusiona_con_rrf_deduplica_y_trunca_a_hybrid_k(self):
        from app.services.retriever_service import RetrieverService

        doc_a = Document(page_content="Sofa Patagonia", metadata={"source": "a.md"})
        doc_b = Document(page_content="Butaca Mendoza", metadata={"source": "b.md"})
        doc_c = Document(page_content="Silla Belgrano", metadata={"source": "c.md"})
        doc_d = Document(page_content="Mesa Aconcagua", metadata={"source": "d.md"})
        doc_e = Document(page_content="Aparador Uspallata", metadata={"source": "e.md"})
        docs = [doc_c, doc_b, doc_a, doc_d, doc_e]

        vs_full = _FakeVectorStore(docs[:3], dense_fn=lambda _q: [doc_c, doc_b])
        svc_full = RetrieverService(
            vs_full,
            mmr_k=3,
            mmr_fetch_k=10,
            hybrid_k=10,
            hybrid_bm25_k=3,
            hybrid_rrf_k=60,
            weights=(0.6, 0.4),
        )
        results_full = svc_full.retrieve("Butaca Mendoza")

        assert svc_full.is_hybrid is True
        assert results_full[0] == doc_b
        assert len({d.page_content for d in results_full}) == len(results_full)
        assert svc_full._hybrid_retriever.weights == [0.6, 0.4]
        assert svc_full._hybrid_retriever.c == 60

        vs_trunc = _FakeVectorStore(docs, dense_fn=lambda _q: docs)
        svc_trunc = RetrieverService(
            vs_trunc,
            mmr_k=5,
            mmr_fetch_k=10,
            hybrid_k=2,
            hybrid_bm25_k=4,
            hybrid_rrf_k=60,
        )
        results_trunc = svc_trunc.retrieve("Butaca Mendoza")
        assert svc_trunc.is_hybrid is True
        assert len(results_trunc) == 2

    def test_retrieve_hibrido_aplica_stemming_espanol_en_bm25(self):
        from app.services.retriever_service import RetrieverService

        doc_silla = Document(
            page_content="Silla de Trabajo Belgrano con certificación EN 1335.",
            metadata={"source": "b.md"},
        )
        doc_sofa = Document(
            page_content="Sofá Patagonia tapizado en lino.",
            metadata={"source": "a.md"},
        )
        vs = _FakeVectorStore([doc_sofa, doc_silla], dense_fn=lambda _q: [doc_sofa])
        service = RetrieverService(vs, mmr_k=2, mmr_fetch_k=5, hybrid_k=2, hybrid_bm25_k=2)

        results = service.retrieve("¿Qué certificaciones tiene la Silla Belgrano?")

        assert any("EN 1335" in d.page_content for d in results)

    def test_cache_bm25_reutiliza_por_vector_store_doc_count_y_k(self):
        from app.services.retriever_service import RetrieverService

        docs = [
            Document(page_content="Sofá Patagonia tapizado en lino.", metadata={"source": "a.md"}),
            Document(page_content="Silla Belgrano certificada.", metadata={"source": "b.md"}),
            Document(page_content="Mesa Aconcagua de roble.", metadata={"source": "c.md"}),
        ]
        vs = _FakeVectorStore(docs)

        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_bm25:
            s1 = RetrieverService(vs, mmr_k=2, mmr_fetch_k=5, hybrid_bm25_k=2)
            s2 = RetrieverService(vs, mmr_k=2, mmr_fetch_k=5, hybrid_bm25_k=2)
            s3 = RetrieverService(vs, mmr_k=2, mmr_fetch_k=5, hybrid_bm25_k=3)

            s1.warmup()
            s2.warmup()
            assert spy_bm25.call_count == 1

            s3.warmup()
            assert spy_bm25.call_count == 2

            vs.docstore._dict["3"] = Document(
                page_content="Escritorio Costa.",
                metadata={"source": "d.md"},
            )
            s4 = RetrieverService(vs, mmr_k=2, mmr_fetch_k=5, hybrid_bm25_k=2)
            s4.warmup()
            assert spy_bm25.call_count == 3

    def test_cache_bm25_soporta_vector_store_no_hasheable(self):
        from app.services.retriever_service import RetrieverService

        docs = [
            Document(page_content="Sofá Patagonia.", metadata={"source": "a.md"}),
            Document(page_content="Butaca Mendoza.", metadata={"source": "b.md"}),
        ]
        vs = _UnhashableFakeVectorStore(docs, dense_fn=lambda _q: [docs[1], docs[0]])
        service = RetrieverService(vs, mmr_k=2, mmr_fetch_k=4, hybrid_k=2, hybrid_bm25_k=2)

        results = service.retrieve("Butaca Mendoza")

        assert service.is_hybrid is True
        assert results[0].page_content == "Butaca Mendoza."

    def test_warmup_preconstruye_retriever_de_forma_idempotente_y_thread_safe(self):
        from app.services.retriever_service import RetrieverService

        docs = [
            Document(page_content="Sofá Patagonia.", metadata={"source": "a.md"}),
            Document(page_content="Butaca Mendoza.", metadata={"source": "b.md"}),
        ]
        vs = _FakeVectorStore(docs)

        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_bm25:
            service = RetrieverService(vs, mmr_k=2, mmr_fetch_k=4, hybrid_k=2, hybrid_bm25_k=2)
            assert vs.as_retriever_calls == 0
            assert spy_bm25.call_count == 0

            service.warmup()
            service.warmup()
            r1 = service.retrieve("Butaca Mendoza")
            r2 = service.retrieve("Butaca Mendoza")

            assert service.is_hybrid is True
            assert vs.as_retriever_calls == 1
            assert spy_bm25.call_count == 1
            assert r1 == r2

        vs_concurrent = _FakeVectorStore(docs)
        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_concurrent:
            concurrent_service = RetrieverService(
                vs_concurrent, mmr_k=2, mmr_fetch_k=4, hybrid_k=2, hybrid_bm25_k=2
            )

            def worker(idx: int):
                if idx % 2 == 0:
                    concurrent_service.warmup()
                return concurrent_service.retrieve("Butaca Mendoza")

            with ThreadPoolExecutor(max_workers=6) as pool:
                outcomes = list(pool.map(worker, range(6)))

            assert vs_concurrent.as_retriever_calls == 1
            assert spy_concurrent.call_count == 1
            assert all(item == outcomes[0] for item in outcomes)


class TestRetrieverServiceSearchModes:
    """Tests para modos independientes: retrieve_dense, retrieve_lexical y retrieve_hybrid."""

    def test_retrieve_dense_solo_usa_mmr_sin_bm25_ni_truncado_hybrid_k(self):
        from app.services.retriever_service import RetrieverService

        docs = [
            Document(page_content=f"Doc {i}", metadata={"source": f"{i}.md"})
            for i in range(4)
        ]
        vs = _FakeVectorStore(docs, dense_fn=lambda _q: docs)
        service = RetrieverService(vs, mmr_k=4, mmr_fetch_k=10, hybrid_k=2)

        with patch("app.services.retriever_service.BM25Retriever.from_documents") as mock_bm25:
            results = service.retrieve_dense("consulta")

        mock_bm25.assert_not_called()
        assert vs.as_retriever_calls == 1
        assert service.is_hybrid is False
        assert results == docs

    def test_retrieve_lexical_solo_usa_bm25_con_stemming_sin_llamar_as_retriever(self):
        from app.services.retriever_service import RetrieverService

        doc_sofa = Document(page_content="Sofá Patagonia tapizado en lino.", metadata={"source": "a.md"})
        doc_silla = Document(
            page_content="Silla de Trabajo Belgrano con certificación EN 1335.",
            metadata={"source": "b.md"},
        )
        vs = _FakeVectorStore([doc_sofa, doc_silla])
        service = RetrieverService(vs, mmr_k=2, mmr_fetch_k=5, hybrid_k=2, hybrid_bm25_k=2)

        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_bm25:
            r1 = service.retrieve_lexical("¿Qué certificaciones tiene la Silla Belgrano?")
            r2 = service.retrieve_lexical("¿Qué certificaciones tiene la Silla Belgrano?")

        assert vs.as_retriever_calls == 0
        assert spy_bm25.call_count == 1
        assert service.is_hybrid is False
        assert "EN 1335" in r1[0].page_content
        assert r1 == r2

    def test_retrieve_lexical_retorna_lista_vacia_en_docstore_vacio_o_mock(self):
        from app.services.retriever_service import RetrieverService

        mock_vs = MagicMock()
        service_mock = RetrieverService(mock_vs)
        assert service_mock.retrieve_lexical("consulta") == []
        assert service_mock.retrieve_lexical("consulta") == []
        mock_vs.as_retriever.assert_not_called()

        empty_vs = SimpleNamespace(docstore=SimpleNamespace(_dict={}), as_retriever=MagicMock())
        service_empty = RetrieverService(empty_vs)
        assert service_empty.retrieve_lexical("consulta") == []
        empty_vs.as_retriever.assert_not_called()

    def test_retrieve_hybrid_reutiliza_slots_denso_y_lexico_ya_construidos(self):
        from app.services.retriever_service import RetrieverService

        doc_a = Document(page_content="Sofá Patagonia.", metadata={"source": "a.md"})
        doc_b = Document(page_content="Butaca Mendoza.", metadata={"source": "b.md"})
        doc_c = Document(page_content="Silla Belgrano.", metadata={"source": "c.md"})
        docs = [doc_a, doc_b, doc_c]
        vs = _FakeVectorStore(docs, dense_fn=lambda _q: [doc_b, doc_a, doc_c])
        service = RetrieverService(vs, mmr_k=3, mmr_fetch_k=5, hybrid_k=2, hybrid_bm25_k=3)

        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_bm25:
            dense_res = service.retrieve_dense("Butaca Mendoza")
            lexical_res = service.retrieve_lexical("Butaca Mendoza")
            hybrid_res = service.retrieve_hybrid("Butaca Mendoza")

        assert len(dense_res) == 3
        assert lexical_res[0] == doc_b
        assert vs.as_retriever_calls == 1
        assert spy_bm25.call_count == 1
        assert service.is_hybrid is True
        assert len(hybrid_res) == 2
        assert len({d.page_content for d in hybrid_res}) == len(hybrid_res)

    def test_retrieve_hybrid_cae_a_denso_en_docstore_vacio_sin_truncar(self):
        from app.services.retriever_service import RetrieverService

        dense_docs = [Document(page_content=f"Doc {i}", metadata={"source": f"{i}.md"}) for i in range(4)]
        mock_vs = MagicMock()
        mock_vs.as_retriever.return_value = RunnableLambda(lambda _q: dense_docs)
        service = RetrieverService(mock_vs, mmr_k=4, mmr_fetch_k=10, hybrid_k=2)

        results = service.retrieve_hybrid("consulta")

        assert service.is_hybrid is False
        assert results == dense_docs

    def test_retrieve_despacha_segun_mode_explicito_y_default_mode(self):
        from app.services.retriever_service import RetrieverService

        doc_sofa = Document(page_content="Sofá Patagonia.", metadata={"source": "a.md"})
        doc_butaca = Document(page_content="Butaca Mendoza.", metadata={"source": "b.md"})
        doc_silla = Document(
            page_content="Silla de Trabajo Belgrano con certificación EN 1335.",
            metadata={"source": "c.md"},
        )
        docs = [doc_sofa, doc_butaca, doc_silla]
        vs = _FakeVectorStore(docs, dense_fn=lambda _q: [doc_sofa, doc_butaca])
        service = RetrieverService(
            vs,
            mmr_k=2,
            mmr_fetch_k=5,
            hybrid_k=1,
            hybrid_bm25_k=2,
            default_mode="lexical",
        )

        lex_res = service.retrieve("¿Qué certificaciones tiene la Silla Belgrano?")
        assert vs.as_retriever_calls == 0
        assert any("EN 1335" in d.page_content for d in lex_res)

        dense_res = service.retrieve("consulta", mode="dense")
        assert vs.as_retriever_calls == 1
        assert dense_res == [doc_sofa, doc_butaca]
        assert service.is_hybrid is False

        hybrid_res = service.retrieve("Butaca Mendoza", mode="hybrid")
        assert service.is_hybrid is True
        assert len(hybrid_res) == 1

    def test_retrieve_y_warmup_rechazan_mode_invalido(self):
        from app.services.retriever_service import RetrieverService

        service = RetrieverService(MagicMock())
        with pytest.raises(ValueError):
            service.retrieve("q", mode="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            service.retrieve("q", mode=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            service.warmup(mode="invalid")  # type: ignore[arg-type]

    def test_warmup_selectivo_solo_construye_componentes_del_modo(self):
        from app.services.retriever_service import RetrieverService

        docs = [
            Document(page_content="Sofá Patagonia.", metadata={"source": "a.md"}),
            Document(page_content="Butaca Mendoza.", metadata={"source": "b.md"}),
        ]

        vs_dense = _FakeVectorStore(docs)
        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_bm25:
            svc_dense = RetrieverService(vs_dense, mmr_k=2, mmr_fetch_k=4, hybrid_bm25_k=2, default_mode="dense")
            svc_dense.warmup()
            assert vs_dense.as_retriever_calls == 1
            assert spy_bm25.call_count == 0
            assert svc_dense.is_hybrid is False

        vs_lex = _FakeVectorStore(docs)
        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_bm25:
            svc_lex = RetrieverService(vs_lex, mmr_k=2, mmr_fetch_k=4, hybrid_bm25_k=2)
            svc_lex.warmup(mode="lexical")
            assert vs_lex.as_retriever_calls == 0
            assert spy_bm25.call_count == 1
            assert svc_lex.is_hybrid is False

        vs_hyb = _FakeVectorStore(docs)
        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_bm25:
            svc_hyb = RetrieverService(vs_hyb, mmr_k=2, mmr_fetch_k=4, hybrid_bm25_k=2)
            svc_hyb.warmup(mode="hybrid")
            assert vs_hyb.as_retriever_calls == 1
            assert spy_bm25.call_count == 1
            assert svc_hyb.is_hybrid is True

    def test_concurrencia_multihilo_mezclando_modos_y_warmup_sin_deadlock(self):
        from app.services.retriever_service import RetrieverService

        docs = [
            Document(page_content="Sofá Patagonia.", metadata={"source": "a.md"}),
            Document(page_content="Butaca Mendoza.", metadata={"source": "b.md"}),
        ]
        vs = _FakeVectorStore(docs)

        with patch(
            "app.services.retriever_service.BM25Retriever.from_documents",
            wraps=BM25Retriever.from_documents,
        ) as spy_bm25:
            service = RetrieverService(vs, mmr_k=2, mmr_fetch_k=4, hybrid_k=2, hybrid_bm25_k=2)

            def worker(idx: int):
                mod = idx % 4
                if mod == 0:
                    service.warmup(mode="hybrid")
                    return service.retrieve("Butaca Mendoza", mode="hybrid")
                if mod == 1:
                    return service.retrieve_dense("Butaca Mendoza")
                if mod == 2:
                    return service.retrieve_lexical("Butaca Mendoza")
                return service.retrieve("Butaca Mendoza")

            with ThreadPoolExecutor(max_workers=9) as pool:
                outcomes = list(pool.map(worker, range(12)))

            assert vs.as_retriever_calls == 1
            assert spy_bm25.call_count == 1
            assert all(len(res) > 0 for res in outcomes)
