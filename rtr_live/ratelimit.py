"""In-process token buckets (per device). Single-process service; use a shared store if you run several workers."""
from __future__ import annotations

import threading
import time


class TokenBucket:
    def __init__(self, rate_per_min: float, burst: float | None = None):
        self.rate = rate_per_min / 60.0
        self.cap = burst if burst is not None else max(rate_per_min / 6.0, 1.0)    # 10 s of burst by default
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, key: str, n: float = 1.0, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, last = self._state.get(key, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            ok = tokens >= n
            self._state[key] = (tokens - n if ok else tokens, now)
            return ok
