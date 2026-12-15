"""Tests unitarios para app/services/retriever_service.py."""
from unittest.mock import MagicMock, patch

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

        service = RetrieverService.from_settings(vs, mock_settings)

        assert service.mmr_k == 20
        assert service.mmr_fetch_k == 50
        assert service.mmr_lambda_mult == 0.5
        assert service.hybrid_k == 14
        assert service.hybrid_bm25_k == 30
        assert service.hybrid_rrf_k == 60

    def test_from_settings_rechaza_rangos_numericos_invalidos(self):
        from app.services.retriever_service import RetrieverService

        vs = MagicMock()
        with pytest.raises(ValueError):
            RetrieverService.from_settings(vs, Settings(mmr_k=60, mmr_fetch_k=50))
        with pytest.raises(ValueError):
            RetrieverService.from_settings(vs, Settings(mmr_k=0))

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
        s1 = RetrieverService(vs, mmr_k=10, mmr_fetch_k=10, mmr_lambda_mult=0.0, weights=(1.0, 0.0))
        s2 = RetrieverService(vs, mmr_k=10, mmr_fetch_k=10, mmr_lambda_mult=1.0, weights=(0.0, 1.0))

        assert s1.mmr_fetch_k == 10
        assert s1.mmr_lambda_mult == 0.0
        assert s1.weights == (1.0, 0.0)
        assert s2.mmr_lambda_mult == 1.0
        assert s2.weights == (0.0, 1.0)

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
        ],
    )
    def test_validacion_parametros_invalidos_lanza_value_error(self, use_none_vs, kwargs):
        from app.services.retriever_service import RetrieverService

        vs = None if use_none_vs else MagicMock()
        with pytest.raises(ValueError):
            RetrieverService(vs, **kwargs)
