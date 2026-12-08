import logging
import time
from typing import Callable, List
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from langchain_core.documents import Document
from app.config.config import get_settings
from app.loaders.base import BaseLoader

logger = logging.getLogger(__name__)


def _is_rate_limited_page(title: str, text: str) -> bool:
    combined = f"{title}\n{text}".lower()
    if "429 too many requests" in combined or "http 429" in combined or "error 429" in combined:
        return True
    if "rate limit exceeded" in combined and len(text) < 500:
        return True
    return False


class SeleniumURLLoaderWithWait:
    def __init__(
        self,
        urls: List[str],
        wait_map: dict[str, tuple] | None = None,
        expand_map: dict[str, str] | None = None,
        wait_time: int = 10,
        headless: bool = True,
        arguments: List[str] | None = None,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2.0,
        request_delay_seconds: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.urls = urls
        self.wait_map = wait_map or {}
        self.expand_map = expand_map or {}
        self.wait_time = wait_time
        self.headless = headless
        self.arguments = arguments or []
        self.max_retries = max(1, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self.request_delay_seconds = max(0.0, request_delay_seconds)
        self.sleep_fn = sleep_fn

    def _get_driver(self):
        options = webdriver.ChromeOptions()
        
        if self.headless:
            options.add_argument("--headless=new")
        
        # User-Agent real para evitar bloqueos
        options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option("useAutomationExtension", False)

        for arg in self.arguments:
            options.add_argument(arg)

        driver = webdriver.Chrome(options=options)
        
        driver.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument",
            {
                "source": """
                    Object.defineProperty(navigator, 'webdriver', {
                        get: () => undefined
                    })
                """
            },
        )
        return driver

    def load(self) -> List[Document]:
        documents = []
        driver = None

        try:
            driver = self._get_driver()

            for url_idx, url in enumerate(self.urls):
                if url_idx > 0 and self.request_delay_seconds > 0:
                    self.sleep_fn(self.request_delay_seconds)

                logger.info(f"Cargando URL: {url}")
                for attempt in range(1, self.max_retries + 1):
                    try:
                        driver.get(url)

                        wait_selector = self.wait_map.get(url)

                        if wait_selector:
                            # Espera extra para React
                            logger.info(f"Esperando selector {wait_selector}...")
                            WebDriverWait(driver, self.wait_time).until(
                                EC.presence_of_element_located(wait_selector)
                            )
                            self.sleep_fn(2)
                        else:
                            # Espera mínima para carga básica
                            logger.info("No se requiere espera")
                            driver.implicitly_wait(2)

                        expand_selector = self.expand_map.get(url)
                        if expand_selector:
                            logger.info(f"Expandiendo {expand_selector} en {url}...")
                            driver.execute_script(
                                "document.querySelectorAll(arguments[0]).forEach(el => el.click())",
                                expand_selector,
                            )
                            self.sleep_fn(2)

                        # Parseo manual
                        page_source = driver.page_source
                        soup = BeautifulSoup(page_source, "html.parser")

                        # Eliminar scripts y estilos que meten ruido
                        for script in soup(["script", "style", "noscript", "svg"]):
                            script.extract()

                        container = soup.find("main") or soup.body or soup
                        text = container.get_text(separator="\n", strip=True)
                        title = driver.title or ""

                        if _is_rate_limited_page(title, text):
                            raise RuntimeError(f"Rate limit 429 detectado en {url}")

                        if text:
                            metadata = {
                                "source": url,
                                "title": title,
                                "source_type": "web",
                                "language": "es",
                            }
                            documents.append(Document(page_content=text, metadata=metadata))
                            logger.info(f"Contenido de {url} extraído.")
                        else:
                            logger.warning(f"Contenido vacío en {url}")
                        break

                    except Exception as e:
                        if attempt < self.max_retries:
                            delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
                            logger.warning(
                                f"Error en {url} (intento {attempt}/{self.max_retries}): "
                                f"{type(e).__name__}: {e}. Reintentando en {delay:.1f}s."
                            )
                            self.sleep_fn(delay)
                        else:
                            logger.error(
                                f"Error en {url} tras {self.max_retries} intentos: "
                                f"{type(e).__name__}: {e}"
                            )

        finally:
            if driver:
                driver.quit()

        return documents

class WebLoader(BaseLoader):
    def __init__(self, urls: List[str]):
        self.urls = urls

    def load(self) -> List[Document]:
        settings = get_settings()
        wait_map = {
            url: (By.TAG_NAME, "body")
            for url in self.urls[:2]
        }
        expand_map = {
            url: "main h4" for url in self.urls if "andreani.com" in url
        }
        wait_time = settings.web_wait_time if isinstance(getattr(settings, "web_wait_time", None), int) else 20
        max_retries = settings.web_max_retries if isinstance(getattr(settings, "web_max_retries", None), int) else 3
        backoff = (
            float(settings.web_retry_backoff_seconds)
            if isinstance(getattr(settings, "web_retry_backoff_seconds", None), (int, float))
            else 2.0
        )
        delay = (
            float(settings.web_request_delay_seconds)
            if isinstance(getattr(settings, "web_request_delay_seconds", None), (int, float))
            else 1.0
        )

        loader = SeleniumURLLoaderWithWait(
            urls=self.urls,
            wait_time=wait_time,
            wait_map=wait_map,
            expand_map=expand_map,
            headless=True,
            max_retries=max_retries,
            retry_backoff_seconds=backoff,
            request_delay_seconds=delay,
            arguments=[
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--window-size=1920,1080",
                "--ignore-certificate-errors"
            ]
        )
        return loader.load()

if __name__ == "__main__":
    from app.config.config import get_settings
    settings = get_settings()

    if settings.urls:
        web_loader = WebLoader(settings.urls)
        docs = web_loader.load()
        print("--- RESUMEN ---")
        for doc in docs:
            print(f"Fuente: {doc.metadata.get('source')}") 
            print(f"Contenido: {doc.page_content.replace(chr(10), ' ')}...\n")