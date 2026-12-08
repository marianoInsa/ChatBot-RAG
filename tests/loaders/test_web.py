"""Tests para app/loaders/web.py"""
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document


class TestSeleniumURLLoaderWithWait:
    """Tests para SeleniumURLLoaderWithWait."""

    @patch("app.loaders.web.webdriver.Chrome")
    @patch("app.loaders.web.webdriver.ChromeOptions")
    def test_carga_url_con_contenido(self, mock_options_class, mock_chrome_class):
        """Debe extraer contenido de una URL y generar un Document."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<html><body><p>Texto de prueba</p></body></html>"
        mock_driver.title = "Página de Prueba"
        mock_chrome_class.return_value = mock_driver

        from app.loaders.web import SeleniumURLLoaderWithWait
        loader = SeleniumURLLoaderWithWait(
            urls=["https://example.com"],
            headless=True
        )
        docs = loader.load()

        assert len(docs) == 1
        assert "Texto de prueba" in docs[0].page_content
        assert docs[0].metadata["source"] == "https://example.com"
        assert docs[0].metadata["source_type"] == "web"
        assert docs[0].metadata["title"] == "Página de Prueba"
        mock_driver.quit.assert_called_once()

    @patch("app.loaders.web.webdriver.Chrome")
    @patch("app.loaders.web.webdriver.ChromeOptions")
    def test_prefiere_contenido_de_main(self, mock_options_class, mock_chrome_class):
        """Debe extraer <main> y descartar navegación y footer."""
        mock_driver = MagicMock()
        mock_driver.page_source = (
            "<html><body>"
            "<nav>Menú</nav>"
            "<main><p>Contenido principal</p></main>"
            "<footer>Pie</footer>"
            "</body></html>"
        )
        mock_driver.title = "Principal"
        mock_chrome_class.return_value = mock_driver

        from app.loaders.web import SeleniumURLLoaderWithWait

        docs = SeleniumURLLoaderWithWait(urls=["https://example.com"]).load()

        assert len(docs) == 1
        assert docs[0].page_content == "Contenido principal"

    @patch("app.loaders.web.webdriver.Chrome")
    @patch("app.loaders.web.webdriver.ChromeOptions")
    def test_contenido_vacio_no_genera_documento(self, mock_options_class, mock_chrome_class):
        """No debe generar documentos si la página no tiene texto."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<html><body><script>var x=1;</script></body></html>"
        mock_driver.title = "Vacía"
        mock_chrome_class.return_value = mock_driver

        from app.loaders.web import SeleniumURLLoaderWithWait
        loader = SeleniumURLLoaderWithWait(urls=["https://example.com"])
        docs = loader.load()

        assert len(docs) == 0
        mock_driver.quit.assert_called_once()

    @patch("app.loaders.web.webdriver.Chrome")
    @patch("app.loaders.web.webdriver.ChromeOptions")
    def test_error_en_url_continua(self, mock_options_class, mock_chrome_class):
        """Debe continuar con las demás URLs si una falla tras agotar reintentos."""
        mock_driver = MagicMock()
        mock_driver.get.side_effect = [
            Exception("Error en URL 1"),
            None,  # segunda URL OK
        ]
        mock_driver.page_source = "<html><body><p>Contenido OK</p></body></html>"
        mock_driver.title = "OK"
        mock_chrome_class.return_value = mock_driver

        from app.loaders.web import SeleniumURLLoaderWithWait
        loader = SeleniumURLLoaderWithWait(
            urls=["https://fail.com", "https://ok.com"],
            max_retries=1,
            request_delay_seconds=0.0,
        )
        docs = loader.load()

        # La primera URL falla, la segunda se carga
        assert len(docs) == 1
        mock_driver.quit.assert_called_once()

    @patch("app.loaders.web.webdriver.Chrome")
    @patch("app.loaders.web.webdriver.ChromeOptions")
    def test_reintenta_pagina_429_con_backoff_y_pausa_entre_urls(self, mock_options_class, mock_chrome_class):
        """Debe detectar HTTP 429 en página, reintentar con backoff y aplicar delay entre URLs."""
        mock_driver = MagicMock()
        mock_driver.title = "429 Too Many Requests"
        mock_driver.page_source = "<html><body><p>429 Too Many Requests</p></body></html>"
        mock_chrome_class.return_value = mock_driver

        def set_ok_on_second_call(url):
            if url == "https://a.com" and mock_driver.get.call_count >= 2:
                mock_driver.title = "OK A"
                mock_driver.page_source = "<html><body><main><p>Contenido A</p></main></body></html>"
            elif url == "https://b.com":
                mock_driver.title = "OK B"
                mock_driver.page_source = "<html><body><main><p>Contenido B</p></main></body></html>"

        mock_driver.get.side_effect = set_ok_on_second_call
        sleeps: list[float] = []

        from app.loaders.web import SeleniumURLLoaderWithWait
        loader = SeleniumURLLoaderWithWait(
            urls=["https://a.com", "https://b.com"],
            max_retries=2,
            retry_backoff_seconds=2.0,
            request_delay_seconds=1.5,
            sleep_fn=sleeps.append,
        )
        docs = loader.load()

        assert len(docs) == 2
        assert 2.0 in sleeps
        assert 1.5 in sleeps

    @patch("app.loaders.web.webdriver.Chrome")
    @patch("app.loaders.web.webdriver.ChromeOptions")
    def test_espera_selector_wait_map(self, mock_options_class, mock_chrome_class):
        """Debe esperar el selector si la URL está en wait_map."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<html><body><p>Con espera</p></body></html>"
        mock_driver.title = "Wait"
        mock_chrome_class.return_value = mock_driver

        from selenium.webdriver.common.by import By
        from app.loaders.web import SeleniumURLLoaderWithWait

        loader = SeleniumURLLoaderWithWait(
            urls=["https://example.com"],
            wait_map={"https://example.com": (By.TAG_NAME, "body")},
            wait_time=5
        )

        with patch("app.loaders.web.WebDriverWait") as mock_wait:
            mock_wait_instance = MagicMock()
            mock_wait.return_value = mock_wait_instance
            docs = loader.load()

        assert len(docs) == 1
        mock_wait.assert_called_once()

    @patch("app.loaders.web.time.sleep")
    @patch("app.loaders.web.webdriver.Chrome")
    @patch("app.loaders.web.webdriver.ChromeOptions")
    def test_expande_selectores_configurados(
        self, mock_options_class, mock_chrome_class, mock_sleep
    ):
        """Debe expandir los selectores configurados antes de parsear."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<html><body><main><p>Contenido</p></main></body></html>"
        mock_driver.title = "Expandida"
        mock_chrome_class.return_value = mock_driver

        from app.loaders.web import SeleniumURLLoaderWithWait

        loader = SeleniumURLLoaderWithWait(
            urls=["https://www.andreani.com/preguntas-frecuentes"],
            expand_map={
                "https://www.andreani.com/preguntas-frecuentes": "main h4"
            },
            sleep_fn=mock_sleep,
        )
        docs = loader.load()

        assert len(docs) == 1
        mock_driver.execute_script.assert_called_once()
        script, selector = mock_driver.execute_script.call_args.args
        assert "click" in script
        assert selector == "main h4"


class TestWebLoader:
    """Tests para WebLoader."""

    @patch("app.loaders.web.SeleniumURLLoaderWithWait")
    def test_delega_a_selenium_loader(self, mock_selenium_class):
        """WebLoader debe delegar la carga a SeleniumURLLoaderWithWait."""
        mock_loader = MagicMock()
        expected_docs = [Document(page_content="Web", metadata={"source": "url"})]
        mock_loader.load.return_value = expected_docs
        mock_selenium_class.return_value = mock_loader

        from app.loaders.web import WebLoader
        loader = WebLoader(urls=["https://example.com/1", "https://example.com/2"])
        docs = loader.load()

        mock_selenium_class.assert_called_once()
        assert docs == expected_docs

    @patch("app.loaders.web.SeleniumURLLoaderWithWait")
    def test_configura_expansion_solo_para_andreani(self, mock_selenium_class):
        """WebLoader debe expandir Andreani y dejar el resto sin cambios."""
        mock_loader = MagicMock()
        mock_loader.load.return_value = []
        mock_selenium_class.return_value = mock_loader

        from app.loaders.web import WebLoader

        urls = [
            "https://www.andreani.com/preguntas-frecuentes",
            "https://example.com",
        ]
        WebLoader(urls).load()

        expand_map = mock_selenium_class.call_args.kwargs["expand_map"]
        assert expand_map == {
            "https://www.andreani.com/preguntas-frecuentes": "main h4"
        }
