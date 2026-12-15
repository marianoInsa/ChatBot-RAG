"""Tests para app/services/rate_limit_service.py."""
import ast
from pathlib import Path

from app.config.config import Settings
from app.services.rate_limit_service import InMemoryRateLimiter, RateLimitService


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_rate_limiter_permite_hasta_el_limite_y_bloquea_despues():
    clock = FakeClock()
    limiter = InMemoryRateLimiter(window_seconds=60, clock=clock)

    assert limiter.check("public:1.2.3.4", limit=2) == (True, 0)
    clock.advance(10)
    assert limiter.check("public:1.2.3.4", limit=2) == (True, 0)

    allowed, retry_after = limiter.check("public:1.2.3.4", limit=2)
    assert allowed is False
    assert retry_after == 50


def test_rate_limiter_reabre_cuota_al_expirar_ventana():
    clock = FakeClock()
    limiter = InMemoryRateLimiter(window_seconds=60, clock=clock)

    assert limiter.check("public:1.2.3.4", limit=1) == (True, 0)
    assert limiter.check("public:1.2.3.4", limit=1)[0] is False

    clock.advance(60.1)
    assert limiter.check("public:1.2.3.4", limit=1) == (True, 0)


def test_rate_limiter_aisla_claves_independientes():
    clock = FakeClock()
    limiter = InMemoryRateLimiter(window_seconds=60, clock=clock)

    assert limiter.check("public:ip1", limit=1) == (True, 0)
    assert limiter.check("public:ip1", limit=1)[0] is False
    assert limiter.check("public:ip2", limit=1) == (True, 0)
    assert limiter.check("service:global", limit=1) == (True, 0)


def test_rate_limiter_respeta_max_clients_evictando_antiguos():
    clock = FakeClock()
    limiter = InMemoryRateLimiter(window_seconds=60, max_clients=2, clock=clock)

    assert limiter.check("k1", limit=5) == (True, 0)
    clock.advance(5)
    assert limiter.check("k2", limit=5) == (True, 0)
    clock.advance(5)
    assert limiter.check("k3", limit=5) == (True, 0)

    assert len(limiter._buckets) <= 2
    assert "k3" in limiter._buckets


def test_rate_limiter_evicta_buckets_expirados_antes_que_activos():
    clock = FakeClock()
    limiter = InMemoryRateLimiter(window_seconds=60, max_clients=2, clock=clock)

    assert limiter.check("k1", limit=1) == (True, 0)
    clock.advance(50)
    assert limiter.check("k2", limit=1) == (True, 0)
    clock.advance(15)

    assert limiter.check("k3", limit=1) == (True, 0)
    assert "k1" not in limiter._buckets
    assert "k2" in limiter._buckets
    assert "k3" in limiter._buckets
    assert limiter.check("k2", limit=1)[0] is False


def test_rate_limiter_rechaza_limite_no_positivo_y_reset_limpia_estado():
    clock = FakeClock()
    limiter = InMemoryRateLimiter(window_seconds=60, clock=clock)

    assert limiter.check("k", limit=0, window_seconds=30) == (False, 30)
    assert limiter.check("k", limit=1) == (True, 0)
    assert limiter.check("k", limit=1)[0] is False

    limiter.reset()
    assert limiter.check("k", limit=1) == (True, 0)


def test_service_cliente_abusivo_no_agota_cuota_global_para_otros_clientes():
    clock = FakeClock()
    service = RateLimitService(clock=clock)
    settings = Settings(
        _env_file=None,
        rate_limit_service_requests=60,
        rate_limit_service_client_requests=20,
        rate_limit_window_seconds=60,
    )

    resultados_abusivo = [
        service.check_service("abusive", settings=settings) for _ in range(100)
    ]
    assert all(r is None for r in resultados_abusivo[:20])
    assert all(isinstance(r, int) and r >= 1 for r in resultados_abusivo[20:])

    # Un cliente legítimo no debe quedar bloqueado por el tráfico rechazado del cliente abusivo.
    assert service.check_service("well-behaved", settings=settings) is None

    # La cuota global de 60 requests aceptadas sigue protegiendo el servicio:
    # ya van 21 aceptadas (20 de abusive + 1 de well-behaved); faltan 39.
    for idx in range(39):
        client = "c2" if idx < 20 else "c3"
        assert service.check_service(client, settings=settings) is None

    retry_after = service.check_service("c4", settings=settings)
    assert isinstance(retry_after, int) and retry_after >= 1


def test_service_deshabilitado_permite_trafico_sin_registrar_consumo():
    clock = FakeClock()
    service = RateLimitService(clock=clock)
    disabled_settings = Settings(
        _env_file=None,
        rate_limit_enabled=False,
        rate_limit_public_requests=1,
        rate_limit_service_requests=1,
        rate_limit_service_client_requests=1,
    )

    for _ in range(5):
        assert (
            service.check_request(
                is_service_authenticated=False,
                client_ip="1.2.3.4",
                settings=disabled_settings,
            )
            is None
        )
        assert (
            service.check_request(
                is_service_authenticated=True,
                client_id="client-a",
                settings=disabled_settings,
            )
            is None
        )

    enabled_settings = disabled_settings.model_copy(update={"rate_limit_enabled": True})
    assert (
        service.check_request(
            is_service_authenticated=False,
            client_ip="1.2.3.4",
            settings=enabled_settings,
        )
        is None
    )
    assert (
        service.check_request(
            is_service_authenticated=False,
            client_ip="1.2.3.4",
            settings=enabled_settings,
        )
        == 60
    )


def test_service_sanitiza_y_trunca_client_id():
    clock = FakeClock()
    service = RateLimitService(clock=clock)
    settings = Settings(
        _env_file=None,
        rate_limit_service_requests=5,
        rate_limit_service_client_requests=1,
        rate_limit_window_seconds=60,
    )

    assert service.sanitize_client_id("  sess/a?x=1  ") == "sessax1"
    assert service.check_service("sess/a?x=1", settings=settings) is None
    assert isinstance(service.check_service("sessax1", settings=settings), int)

    # IDs vacíos o con solo caracteres inválidos omiten el bucket por cliente y van directo al global.
    service.reset()
    empty_settings = Settings(
        _env_file=None,
        rate_limit_service_requests=2,
        rate_limit_service_client_requests=1,
        rate_limit_window_seconds=60,
    )
    assert service.check_service(None, settings=empty_settings) is None
    assert service.check_service("   ", settings=empty_settings) is None
    assert isinstance(service.check_service("///???", settings=empty_settings), int)

    # Truncado a 128 caracteres: dos IDs con mismo prefijo de 128 chars comparten bucket.
    service.reset()
    prefix = "a" * 128
    assert service.check_service(f"{prefix}-one", settings=settings) is None
    assert isinstance(service.check_service(f"{prefix}-two", settings=settings), int)


def test_service_cuota_publica_por_ip_y_ventana():
    clock = FakeClock()
    service = RateLimitService(clock=clock)
    settings = Settings(
        _env_file=None,
        rate_limit_public_requests=2,
        rate_limit_window_seconds=30,
    )

    assert service.check_public("203.0.113.10", settings=settings) is None
    assert service.check_public("203.0.113.10", settings=settings) is None
    assert service.check_public("203.0.113.10", settings=settings) == 30
    assert service.check_public("203.0.113.11", settings=settings) is None

    clock.advance(30.1)
    assert service.check_public("203.0.113.10", settings=settings) is None


def test_service_no_muta_max_clients_en_tiempo_de_request():
    clock = FakeClock()
    service = RateLimitService(max_clients=2, clock=clock)
    settings = Settings(_env_file=None, rate_limit_max_clients=500)

    service.check_public("1.1.1.1", settings=settings)
    assert service._limiter.max_clients == 2


def test_modulo_rate_limit_service_es_agnostico_de_fastapi():
    source_path = (
        Path(__file__).resolve().parents[2] / "app" / "services" / "rate_limit_service.py"
    )
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert "fastapi" not in imported
    assert "starlette" not in imported
