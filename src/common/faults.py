"""Controlled fault injection, enabled only with FAULTS_ENABLED=true (never in a normal run).

A fault is armed with a count: each time the code path consults it, one charge is used.
count=-1 keeps it armed until reset. Every service process has its own registry.
"""
import threading

APP_FAULTS = {
    "llm_rate_limit": "LLM answers 429 (Retry-After 0.2 s)",
    "llm_server_error": "LLM answers 503",
    "llm_timeout": "LLM does not answer within the timeout (simulated after 1 s)",
    "llm_stream_cut": "LLM stream breaks after the first text fragment",
    "vector_store_down": "vector search (documents and memory) fails; lexical search must carry on",
    "memory_index_lag": "memory writes are not indexed (stale vectors stay)",
}
DOMAIN_FAULTS = {
    "tool_http_error": "domain answers 503 to GET /v1/account, /v1/services*, /v1/tickets/*",
    "lost_write_response_once": "ticket is created, then the connection closes before the answer",
}


class Faults:
    def __init__(self, known: dict[str, str]):
        self.known = known
        self._armed: dict[str, int] = {}
        self._lock = threading.Lock()

    def arm(self, name: str, count: int = 1) -> None:
        if name not in self.known:
            raise KeyError(name)
        with self._lock:
            self._armed[name] = count

    def reset(self) -> None:
        with self._lock:
            self._armed.clear()

    def take(self, name: str) -> bool:
        """True if the fault fires now (uses one charge)."""
        with self._lock:
            n = self._armed.get(name, 0)
            if n == 0:
                return False
            if n > 0:
                self._armed[name] = n - 1
            return True

    def active(self, name: str) -> bool:
        with self._lock:
            return self._armed.get(name, 0) != 0

    def state(self) -> dict:
        with self._lock:
            return {"armed": dict(self._armed), "known": self.known}
