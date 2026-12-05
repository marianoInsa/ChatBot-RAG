"""Tests para app/embedding_models/factory.py y huggingface.py."""
from unittest.mock import patch, MagicMock


class TestGetEmbeddings:
    """Tests para la función get_embeddings."""

    @patch("app.embedding_models.factory.get_huggingface_embeddings")
    def test_default_retorna_huggingface(self, mock_get_hf):
        """Debe retornar embeddings de HuggingFace por defecto."""
        mock_instance = MagicMock()
        mock_get_hf.return_value = mock_instance

        from app.embedding_models.factory import get_embeddings
        result = get_embeddings("default")

        mock_get_hf.assert_called_once()
        assert result == mock_instance

    @patch("app.embedding_models.factory.get_gemini_embeddings")
    def test_gemini_retorna_gemini_embeddings(self, mock_get_gemini):
        """Debe retornar embeddings de Gemini cuando se solicita."""
        mock_instance = MagicMock()
        mock_get_gemini.return_value = mock_instance

        from app.embedding_models.factory import get_embeddings
        result = get_embeddings("gemini")

        mock_get_gemini.assert_called_once()
        assert result == mock_instance

    def test_modelo_no_soportado_retorna_none(self):
        """Debe retornar None para un modelo de embeddings no soportado."""
        from app.embedding_models.factory import get_embeddings
        result = get_embeddings("modelo_inexistente")

        assert result is None


class TestGetHuggingFaceEmbeddings:
    """Tests para la inicialización perezosa y cacheada de HuggingFaceEmbeddings."""

    @patch("app.embedding_models.huggingface.HuggingFaceEmbeddings")
    @patch("app.embedding_models.huggingface.get_settings")
    def test_cachea_instancia_en_llamadas_sucesivas(self, mock_get_settings, mock_hf_cls):
        """Debe instanciar HuggingFaceEmbeddings una sola vez y reutilizarla."""
        from app.embedding_models.huggingface import get_huggingface_embeddings

        get_huggingface_embeddings.cache_clear()
        mock_settings = MagicMock()
        mock_settings.hugging_face_embeddings_model_name = "test-hf-model"
        mock_get_settings.return_value = mock_settings
        mock_hf_cls.return_value = MagicMock()

        try:
            first = get_huggingface_embeddings()
            second = get_huggingface_embeddings()

            assert first is second
            mock_hf_cls.assert_called_once_with(model_name="test-hf-model")
        finally:
            get_huggingface_embeddings.cache_clear()
