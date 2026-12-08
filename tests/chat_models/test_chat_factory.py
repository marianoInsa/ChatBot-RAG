"""Tests para app/chat_models/factory.py"""
from unittest.mock import patch, MagicMock


class TestGetChatModel:
    """Tests para la función get_chat_model."""

    @patch("app.chat_models.factory.get_ollama_instance")
    @patch("app.chat_models.factory.get_settings")
    def test_ollama_habilitado(self, mock_get_settings, mock_get_ollama):
        """Debe retornar instancia Ollama cuando está habilitado."""
        mock_settings = MagicMock()
        mock_settings.enable_ollama = True
        mock_get_settings.return_value = mock_settings
        mock_instance = MagicMock()
        mock_get_ollama.return_value = mock_instance

        from app.chat_models.factory import get_chat_model
        result = get_chat_model("ollama")

        mock_get_ollama.assert_called_once()
        assert result == mock_instance

    @patch("app.chat_models.factory.get_settings")
    def test_ollama_deshabilitado(self, mock_get_settings):
        """Debe retornar None cuando Ollama no está habilitado."""
        mock_settings = MagicMock()
        mock_settings.enable_ollama = False
        mock_get_settings.return_value = mock_settings

        from app.chat_models.factory import get_chat_model
        result = get_chat_model("ollama")

        assert result is None

    @patch("app.chat_models.factory.get_gemini")
    @patch("app.chat_models.factory.get_settings")
    def test_gemini_con_key_valida(self, mock_get_settings, mock_get_gemini):
        """Debe retornar instancia Gemini con API key válida."""
        mock_instance = MagicMock()
        mock_get_gemini.return_value = mock_instance

        from app.chat_models.factory import get_chat_model
        result = get_chat_model("gemini", user_api_key="key")

        mock_get_gemini.assert_called_once_with("key", allow_server_key=True)
        assert result == mock_instance

    @patch("app.chat_models.factory.get_gemini")
    @patch("app.chat_models.factory.get_settings")
    def test_gemini_sin_key(self, mock_get_settings, mock_get_gemini):
        """Debe retornar None si Gemini no tiene API key."""
        mock_get_gemini.return_value = None

        from app.chat_models.factory import get_chat_model
        result = get_chat_model("gemini")

        assert result is None

    @patch("app.chat_models.factory.get_groq")
    @patch("app.chat_models.factory.get_settings")
    def test_groq_con_key_valida(self, mock_get_settings, mock_get_groq):
        """Debe retornar instancia Groq con API key válida."""
        mock_instance = MagicMock()
        mock_get_groq.return_value = mock_instance

        from app.chat_models.factory import get_chat_model
        result = get_chat_model("groq", user_api_key="key")

        mock_get_groq.assert_called_once_with("key", allow_server_key=True)
        assert result == mock_instance

    @patch("app.chat_models.factory.get_groq")
    @patch("app.chat_models.factory.get_settings")
    def test_groq_sin_key(self, mock_get_settings, mock_get_groq):
        """Debe retornar None si Groq no tiene API key."""
        mock_get_groq.return_value = None

        from app.chat_models.factory import get_chat_model
        result = get_chat_model("groq")

        assert result is None

    @patch("app.chat_models.factory.get_settings")
    def test_proveedor_desconocido(self, mock_get_settings):
        """Debe retornar None para un modelo no soportado."""
        from app.chat_models.factory import get_chat_model
        result = get_chat_model("modelo_inexistente")

        assert result is None

    @patch("app.chat_models.factory.get_groq")
    @patch("app.chat_models.factory.get_settings")
    def test_propaga_allow_server_key_false(self, mock_get_settings, mock_get_groq):
        """Debe propagar allow_server_key=False a los proveedores."""
        mock_get_groq.return_value = None

        from app.chat_models.factory import get_chat_model
        result = get_chat_model("groq", user_api_key="", allow_server_key=False)

        mock_get_groq.assert_called_once_with("", allow_server_key=False)
        assert result is None


class TestGetAutoChatModels:
    """Tests para la función get_auto_chat_models."""

    @patch("app.chat_models.factory.get_chat_model")
    def test_retorna_groq_antes_que_gemini(self, mock_get_chat_model):
        groq_model = MagicMock()
        gemini_model = MagicMock()
        mock_get_chat_model.side_effect = [groq_model, gemini_model]

        from app.chat_models.factory import get_auto_chat_models
        candidates = get_auto_chat_models()

        assert candidates == [("groq", groq_model), ("gemini", gemini_model)]

    @patch("app.chat_models.factory.get_chat_model")
    def test_retorna_gemini_si_groq_falla_al_inicializar(self, mock_get_chat_model):
        gemini_model = MagicMock()
        mock_get_chat_model.side_effect = [RuntimeError("boom"), gemini_model]

        from app.chat_models.factory import get_auto_chat_models
        candidates = get_auto_chat_models()

        assert candidates == [("gemini", gemini_model)]

    @patch("app.chat_models.factory.get_chat_model")
    def test_retorna_lista_vacia_si_no_hay_proveedores(self, mock_get_chat_model):
        mock_get_chat_model.return_value = None

        from app.chat_models.factory import get_auto_chat_models
        assert get_auto_chat_models() == []
