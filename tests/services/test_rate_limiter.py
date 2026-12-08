"""Tests para app/services/rate_limiter.py."""

from app.services.rate_limiter import InMemoryRateLimiter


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
