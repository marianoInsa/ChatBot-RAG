from __future__ import annotations

from collections import deque
import math
import re
import threading
import time
from typing import Any, Callable

from app.config.config import get_settings

_CLIENT_ID_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9._:-]")
MAX_CLIENT_ID_LENGTH = 128


class InMemoryRateLimiter:
    """Limitador de tasa por ventana deslizante en memoria, seguro para hilos."""

    # shortcut: state is in-memory per process; exact limits require a single replica
    # (multi-replica deployments would need shared state such as Redis).

    def __init__(
        self,
        window_seconds: int = 60,
        max_clients: int = 10000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.window_seconds = max(1, int(window_seconds))
        self.max_clients = max(1, int(max_clients))
        self._clock = clock or time.monotonic
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _evict_if_needed(self, now: float, effective_window: int) -> None:
        # shortcut: eviction scans all buckets linearly when full;
        # O(N) is acceptable well below 10,000 concurrent clients.
        if len(self._buckets) < self.max_clients:
            return

        expired_keys: list[str] = []
        oldest_key: str | None = None
        oldest_ts = float("inf")

        for k, bucket in self._buckets.items():
            while bucket and bucket[0] <= now - effective_window:
                bucket.popleft()
            if not bucket:
                expired_keys.append(k)
            elif bucket[-1] < oldest_ts:
                oldest_ts = bucket[-1]
                oldest_key = k

        for k in expired_keys:
            del self._buckets[k]

        if len(self._buckets) >= self.max_clients and oldest_key is not None:
            self._buckets.pop(oldest_key, None)

    def check(
        self,
        key: str,
        limit: int,
        *,
        window_seconds: int | None = None,
    ) -> tuple[bool, int]:
        effective_window = max(
            1, int(window_seconds if window_seconds is not None else self.window_seconds)
        )
        if limit <= 0:
            return False, effective_window

        now = self._clock()
        cutoff = now - effective_window

        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                self._evict_if_needed(now, effective_window)
                bucket = deque()
                self._buckets[key] = bucket
            else:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, math.ceil(effective_window - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


class RateLimitService:
    """Política de control de tasa independiente de FastAPI sobre ventana deslizante."""

    def __init__(
        self,
        *,
        max_clients: int = 10000,
        clock: Callable[[], float] | None = None,
        limiter: InMemoryRateLimiter | None = None,
    ) -> None:
        self._limiter = limiter or InMemoryRateLimiter(max_clients=max_clients, clock=clock)

    @staticmethod
    def sanitize_client_id(client_id: str | None) -> str:
        if not client_id:
            return ""
        stripped = client_id.strip()
        if not stripped:
            return ""
        return _CLIENT_ID_SANITIZE_RE.sub("", stripped)[:MAX_CLIENT_ID_LENGTH]

    def _check_bucket(self, key: str, limit: int, window_seconds: int) -> int | None:
        allowed, retry_after = self._limiter.check(
            key,
            limit,
            window_seconds=window_seconds,
        )
        return None if allowed else retry_after

    def check_public(self, client_ip: str, settings: Any = None) -> int | None:
        resolved = get_settings() if settings is None else settings
        if not resolved.rate_limit_enabled:
            return None
        return self._check_bucket(
            f"public:{client_ip}",
            resolved.rate_limit_public_requests,
            resolved.rate_limit_window_seconds,
        )

    def check_service(self, client_id: str | None, settings: Any = None) -> int | None:
        resolved = get_settings() if settings is None else settings
        if not resolved.rate_limit_enabled:
            return None

        window = resolved.rate_limit_window_seconds
        clean_client_id = self.sanitize_client_id(client_id)
        if clean_client_id:
            # Se evalúa primero el bucket por cliente para que un cliente abusivo
            # no consuma capacidad de la cuota global compartida con sus rechazos.
            retry_client = self._check_bucket(
                f"service:client:{clean_client_id}",
                resolved.rate_limit_service_client_requests,
                window,
            )
            if retry_client is not None:
                return retry_client

        return self._check_bucket(
            "service:global",
            resolved.rate_limit_service_requests,
            window,
        )

    def check_request(
        self,
        *,
        is_service_authenticated: bool,
        settings: Any = None,
        client_ip: str = "unknown",
        client_id: str | None = None,
    ) -> int | None:
        if is_service_authenticated:
            return self.check_service(client_id, settings=settings)
        return self.check_public(client_ip, settings=settings)

    def reset(self) -> None:
        self._limiter.reset()
