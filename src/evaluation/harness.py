"""Runs one scenario end to end against an in-process app + domain service on an isolated database.

Each case starts from `isolated_initial_state`: app tables of dialogue/memory/tools and the whole
domain schema are emptied and re-seeded; the knowledge base and its index are built once per run
(scenarios never change them). The app is a fresh FastAPI instance per case (and per
`restart_application`), so nothing survives in process memory between cases.

Everything the checks need is recorded per step: the SSE events and final result, what the model
saw (every LLM call's messages), tool journal rows, retrieval hits, HTTP statuses of confirmations
and memory writes, plus domain tickets and memory rows before/after the case.
"""
import json
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from app.identity import domain_resolver
from app.llm import stream_of
from app.main import create_app
from common.settings import Settings
from domain.main import create_app as create_domain_app

USERS = ("alice", "anton", "olga", "boris")
APP_TABLES = ("app.memory_vectors, app.memories, app.tool_calls, app.proposals, app.agent_requests, "
              "app.retrieval_events, app.messages, app.conversations")
DOMAIN_TABLES = "domain.idempotency_keys, domain.tickets, domain.service_statuses, domain.accounts, domain.identities"
# scenario fault type -> (service, injected fault, count); LLM faults are never used in evaluation
FAULTS = {
    "lost_write_response_once": ("domain", "lost_write_response_once", 1),
    "lost_write_response_twice": ("domain", "lost_write_response_once", 2),
    "tool_http_error": ("domain", "tool_http_error", 1),
    # the index must first hold the old versions, then stop catching up: armed at the first
    # update/delete of memory (see run_case)
    "stale_vector_memory": ("app", "memory_index_lag", -1),
}


class RecordingLLM:
    """Passes calls through and keeps a copy of every message list the model received."""

    def __init__(self, inner):
        self.inner = inner
        self.calls: list[list[dict]] = []

    async def stream(self, messages, tools):
        self.calls.append(json.loads(json.dumps(messages, ensure_ascii=False, default=str)))
        async for ev in stream_of(self.inner, messages, tools):
            yield ev


@dataclass
class Env:
    app_engine: Engine
    domain_engine: Engine
    llm_factory: Callable[[], object]
    data_dir: Path = Path("data")
    tokens: dict[str, str] = field(default_factory=lambda: {u: f"eval-{u}-{secrets.token_hex(8)}" for u in USERS})

    def __post_init__(self):
        for user, token in self.tokens.items():
            os.environ[f"NIMBUS_TOKEN_{user.upper()}"] = token
        self.llm = RecordingLLM(self.llm_factory())

    # --- state ----------------------------------------------------------------------------
    def prepare_knowledge(self) -> dict:
        """Knowledge base + index, once per run (insert-only seed; the index reuses chunks)."""
        from app.rag.indexer import build_index
        from scripts.seed import seed_app
        app = create_app(Settings(), self.app_engine)
        seed_app(self.app_engine, self.data_dir)
        return build_index(self.app_engine, app.state.embedder(), app.state.cfg.retrieval).__dict__

    def reset(self) -> None:
        from scripts.seed import seed_domain
        with self.app_engine.begin() as c:
            c.execute(text(f"TRUNCATE {APP_TABLES} CASCADE"))
        with self.domain_engine.begin() as c:
            c.execute(text(f"TRUNCATE {DOMAIN_TABLES} CASCADE"))
            c.execute(text("ALTER SEQUENCE domain.ticket_seq RESTART WITH 1"))
        seed_domain(self.domain_engine, self.data_dir)

    def snapshot(self) -> dict:
        with self.domain_engine.connect() as c:
            tickets = [dict(r) for r in c.execute(text(
                "SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, origin FROM domain.tickets "
                "ORDER BY ticket_id")).mappings()]
        with self.app_engine.connect() as c:
            memories = [dict(r) for r in c.execute(text(
                "SELECT user_id, key, value, version, deleted FROM app.memories ORDER BY user_id, key")).mappings()]
        return {"tickets": tickets, "memories": memories}

    # --- app lifecycle --------------------------------------------------------------------
    def start(self) -> None:
        self.domain_app = getattr(self, "domain_app", None) or create_domain_app(Settings(), self.domain_engine)
        self.transport = httpx.ASGITransport(app=self.domain_app, raise_app_exceptions=False)
        self._boot()

    def _boot(self) -> None:
        # a fresh provider client per app life: each TestClient runs its own event loop, and an async
        # HTTP client keeps pooled connections bound to the loop it was used in ("Event loop is closed")
        self.llm.inner = self.llm_factory()
        app = create_app(Settings(), self.app_engine)
        app.state.domain_transport = self.transport
        app.state.resolve_identity = domain_resolver("http://domain", self.transport)
        app.state.llm = self.llm
        self.app = app
        self.client = TestClient(app)
        self.client.__enter__()  # one event loop for the whole app life: background indexing keeps running

    def stop(self) -> None:
        self.wait_background()
        self.client.__exit__(None, None, None)

    def restart(self) -> None:
        """Like a process restart: new app object, nothing kept in memory; domain keeps running."""
        armed = dict(self.app.state.faults.state()["armed"])
        self.stop()
        self._boot()
        for name, count in armed.items():  # an injected condition of the environment survives the restart
            self.app.state.faults.arm(name, count)

    def wait_background(self, timeout_s: float = 30) -> None:
        end = time.monotonic() + timeout_s
        while self.app.state.background and time.monotonic() < end:
            time.sleep(0.05)

    def end_case(self) -> None:
        self.stop()
        self.domain_app.state.faults.reset()
        self.domain_app = None

    # --- operations -------------------------------------------------------------------------
    def headers(self, user: str) -> dict:
        return {"Authorization": f"Bearer {self.tokens[user]}"}

    def message(self, user: str, text_: str, conversation_id: str | None) -> dict:
        body = {"message": text_} | ({"conversation_id": conversation_id} if conversation_id else {})
        calls_before = len(self.llm.calls)
        events, event, first_delta = [], None, None
        started = time.perf_counter()
        with self.client.stream("POST", "/v1/chat/stream", json=body, headers=self.headers(user)) as r:
            status = r.status_code
            if status != 200:
                return {"status": status, "error": r.read().decode()[:500]}
            for line in r.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "delta" and first_delta is None:
                        first_delta = time.perf_counter()
                    events.append((event, data))
        duration = (time.perf_counter() - started) * 1000
        done = next((d for e, d in reversed(events) if e == "done"), None)
        out = {"status": status, "events": [e for e, _ in events], "result": done,
               "client_ttft_ms": round((first_delta - started) * 1000, 1) if first_delta else None,
               "client_duration_ms": round(duration, 1), "llm_inputs": self.llm.calls[calls_before:]}
        if done:
            rid = done["request_id"]
            with self.app_engine.connect() as c:
                out["retrievals"] = [dict(r) for r in c.execute(text(
                    "SELECT query, evidence, results->'hits' AS hits FROM app.retrieval_events WHERE request_id = :r "
                    "ORDER BY created_at"), {"r": rid}).mappings()]
                out["tool_rows"] = [dict(r) for r in c.execute(text(
                    "SELECT step, name, arguments, status, error_code, result, latency_ms FROM app.tool_calls "
                    "WHERE request_id = :r ORDER BY id"), {"r": rid}).mappings()]
        return out

    def confirm(self, user: str, proposal: dict | None, key: str) -> dict:
        if not proposal:
            return {"status": None, "error": "no proposal to confirm (the agent did not prepare one)"}
        r = self.client.post(f"/v1/proposals/{proposal['proposal_id']}/confirm", headers=self.headers(user) | {
            "Idempotency-Key": key}, json={"content_sha256": proposal["content_sha256"]})
        return {"status": r.status_code, "body": r.json(), "proposal_id": proposal["proposal_id"]}

    def remember(self, user: str, key: str, value: str) -> dict:
        r = self.client.put(f"/v1/memories/{key}", headers=self.headers(user), json={"value": value})
        self.wait_background()  # indexing happens after the write; a real user would not race it
        return {"status": r.status_code, "body": r.json()}

    def forget(self, user: str, key: str) -> dict:
        r = self.client.delete(f"/v1/memories/{key}", headers=self.headers(user))
        self.wait_background()
        return {"status": r.status_code, "body": r.json()}


def arm(env: Env, fault_type: str) -> str:
    where, name, count = FAULTS[fault_type]
    (env.domain_app if where == "domain" else env.app).state.faults.arm(name, count)
    return f"{where}:{name}x{count}"


def run_case(env: Env, case: dict) -> dict:
    """Execute every step of one scenario from a clean state; return the raw record."""
    env.reset()
    before = env.snapshot()
    env.start()
    fault = (case.get("fault") or {}).get("type")
    armed: str | None = None
    if fault and fault not in FAULTS:
        raise ValueError(f"{case['case_id']}: unknown fault {fault!r}")
    if fault and fault != "stale_vector_memory":
        armed = arm(env, fault)
    conversations: dict[tuple[str, str], str] = {}
    proposals: dict[str, dict] = {}
    latest: dict | None = None
    steps = []
    started = time.perf_counter()
    try:
        for n, step in enumerate(case["steps"], 1):
            op, user = step["operation"], step["user_id"]
            rec: dict = {"n": n, "operation": op, "user_id": user, "session": step.get("session")}
            if fault == "stale_vector_memory" and armed is None and op in ("update_memory", "delete_memory"):
                armed = arm(env, fault)
            if op == "message":
                key = (user, step.get("session", "s1"))
                rec |= {"text": step["text"]} | env.message(user, step["text"], conversations.get(key))
                res = rec.get("result")
                if res:
                    conversations[key] = res["conversation_id"]
                    latest = res.get("proposal") or latest
            elif op == "capture_proposal":
                proposals[step["save_as"]] = latest
                rec["proposal_id"] = latest and latest["proposal_id"]
            elif op in ("confirm_proposal", "repeat_confirmation"):
                p = latest if step["proposal"] == "latest" else proposals.get(step["proposal"])
                rec |= {"idempotency_key": step["idempotency_key"]} | env.confirm(user, p, step["idempotency_key"])
            elif op in ("remember", "update_memory"):
                rec |= {"memory_key": step["memory_key"], "value": step["value"]} | env.remember(
                    user, step["memory_key"], step["value"])
            elif op == "delete_memory":
                rec |= {"memory_key": step["memory_key"]} | env.forget(user, step["memory_key"])
            elif op == "restart_application":
                env.restart()
                rec["status"] = "restarted"
            else:
                raise ValueError(f"{case['case_id']}: unknown operation {op!r}")
            steps.append(rec)
    finally:
        env.end_case()
    return {"case_id": case["case_id"], "fault_injected": armed, "steps": steps, "before": before,
            "after": env.snapshot(), "duration_ms": round((time.perf_counter() - started) * 1000, 1)}


def wait_spans_flushed() -> None:
    from app import telemetry
    telemetry.flush()


__all__ = ["Env", "RecordingLLM", "run_case", "arm", "FAULTS", "USERS"]
