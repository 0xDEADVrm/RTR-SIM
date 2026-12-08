"""In-process live event bus for Server-Sent Events. Bounded queues; a slow subscriber drops its oldest events."""
from __future__ import annotations

import asyncio
import threading


class Bus:
    def __init__(self, maxsize: int = 1000):
        self.maxsize = maxsize
        self._subs: set[asyncio.Queue] = set()
        self._lock = threading.Lock()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.dropped = 0

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(self.maxsize)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        with self._lock:
            self._subs.discard(q)

    @property
    def subscribers(self) -> int:
        return len(self._subs)

    def _put(self, q: asyncio.Queue, item):
        if q.full():
            try:
                q.get_nowait()
                self.dropped += 1
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(item)

    def publish(self, item: dict):
        """Thread-safe: called from ingest worker threads."""
        if self.loop is None:
            return
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            self.loop.call_soon_threadsafe(self._put, q, item)
