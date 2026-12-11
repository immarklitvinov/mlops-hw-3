"""Global limit of concurrently running agent requests (budgets.max_concurrency).

A plain counter under a thread lock, polled from async code: it does not bind to an event
loop, so it works the same under uvicorn and in tests that create several loops.
"""
import asyncio
import threading
import time


class Slots:
    def __init__(self):
        self._lock = threading.Lock()
        self.used = 0

    async def acquire(self, limit: int, timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while True:
            with self._lock:
                if self.used < limit:
                    self.used += 1
                    return True
            if time.monotonic() >= end:
                return False
            await asyncio.sleep(0.05)

    def release(self) -> None:
        with self._lock:
            self.used = max(0, self.used - 1)
