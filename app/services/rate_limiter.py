from __future__ import annotations

from collections import deque
import math
import threading
import time
from typing import Callable


class InMemoryRateLimiter:
    """Limitador de tasa por ventana deslizante en memoria, seguro para hilos."""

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
