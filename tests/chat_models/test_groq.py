"""Tests para app/chat_models/groq.py"""
from unittest.mock import patch, MagicMock


class TestGetGroq:
    """Tests para la función get_groq."""

    @patch("app.chat_models.groq.ChatGroq")
    @patch("app.chat_models.groq.get_settings")
    def test_con_api_key_de_usuario(self, mock_get_settings, mock_chat_class):
        """Debe usar la API key del usuario si se proporciona."""
        mock_settings = MagicMock()
        mock_settings.groq_api_key = "settings-key"
        mock_settings.groq_model = "groq-test"
        mock_settings.llm_request_timeout_seconds = 25.0
        mock_settings.llm_max_retries = 1
        mock_get_settings.return_value = mock_settings
        mock_instance = MagicMock()
        mock_chat_class.return_value = mock_instance

        from app.chat_models.groq import get_groq
        result = get_groq(user_api_key="user-key")

        mock_chat_class.assert_called_once_with(
            api_key="user-key",
            model="groq-test",
            temperature=0.1,
            max_tokens=1200,
            request_timeout=25.0,
            max_retries=1,
        )
        assert result == mock_instance

    @patch("app.chat_models.groq.ChatGroq")
    @patch("app.chat_models.groq.get_settings")
    def test_con_api_key_de_settings(self, mock_get_settings, mock_chat_class):
        """Debe usar la API key de settings si no se proporciona user key."""
        mock_settings = MagicMock()
        mock_settings.groq_api_key = "settings-key"
        mock_settings.groq_model = "groq-test"
        mock_settings.llm_request_timeout_seconds = 25.0
        mock_settings.llm_max_retries = 1
        mock_get_settings.return_value = mock_settings
        mock_instance = MagicMock()
        mock_chat_class.return_value = mock_instance

        from app.chat_models.groq import get_groq
        result = get_groq(user_api_key=None)

        mock_chat_class.assert_called_once_with(
            api_key="settings-key",
            model="groq-test",
            temperature=0.1,
            max_tokens=1200,
            request_timeout=25.0,
            max_retries=1,
        )
        assert result == mock_instance

    @patch("app.chat_models.groq.get_settings")
    def test_sin_api_key_retorna_none(self, mock_get_settings):
        """Debe retornar None si no hay API key disponible."""
        mock_settings = MagicMock()
        mock_settings.groq_api_key = ""
        mock_get_settings.return_value = mock_settings

        from app.chat_models.groq import get_groq
        result = get_groq(user_api_key=None)

        assert result is None

    @patch("app.chat_models.groq.get_settings")
    def test_allow_server_key_false_ignora_key_de_settings(self, mock_get_settings):
        """Con allow_server_key=False no debe usar la key configurada en el servidor."""
        mock_settings = MagicMock()
        mock_settings.groq_api_key = "settings-secret-key"
        mock_get_settings.return_value = mock_settings

        from app.chat_models.groq import get_groq
        result = get_groq(user_api_key="", allow_server_key=False)

        assert result is None
