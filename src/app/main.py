"""Support agent application: health, version, knowledge search (task 2), agent chat and proposals (task 3)."""
import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, text

from app.agent import (AgentDeps, ConversationBusy, ConversationNotFound, IdempotencyKeyReused, TurnResult,
                       execute_turn, fail_interrupted, start_turn)
from app.domain_client import DomainClient
from app.health import check_http, check_llm, check_phoenix, check_postgres, overall
from app.identity import Caller, current_caller, current_identity, domain_resolver
from app.llm import LLM, FaultyLLM, OpenRouterLLM
from app.memory import KEY_PATTERN, delete as memory_delete, list_memories, sync_index, upsert as memory_upsert
from app.proposals import ProposalError, confirm, get_proposal
from app.rag.context import estimate_tokens, render_document
from app.rag.embedder import Embedder, get_embedder
from app.rag.search import log_retrieval, search
from app.release import fingerprint
from app import telemetry
from app.slots import Slots
from common.faults import APP_FAULTS, Faults
from common.identity import Identity
from common.config import load_config
from common.db import make_engine
from common.settings import Settings

log = logging.getLogger("app")


def load_prompt(prompts_dir, version: str) -> tuple[str, str]:
    raw = (prompts_dir / f"system_{version}.md").read_bytes()
    return raw.decode(), hashlib.sha256(raw).hexdigest()


class AcceptedAt:
    """Pure ASGI middleware (does not buffer streams): stamps the moment a request arrived, before
    authentication and slot waiting, so TTFT and the deadline start where the user's wait starts."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope.setdefault("state", {})["accepted"] = (time.perf_counter(), time.time_ns())
        await self.app(scope, receive, send)


def accepted(request: Request) -> tuple[float, int]:
    return getattr(request.state, "accepted", None) or (time.perf_counter(), time.time_ns())


def known_secrets(settings: Settings) -> list[str]:
    """Exact secret values masked in every trace attribute (on top of the generic patterns)."""
    from sqlalchemy.engine import make_url
    out = [settings.openrouter_api_key.get_secret_value(), *settings.tokens]
    for url in (settings.app_database_url, settings.domain_database_url):
        if url is not None:
            out.append(make_url(url.get_secret_value()).password or "")
    return [x for x in out if x]


def create_app(settings: Settings, engine: Engine | None) -> FastAPI:
    cfg, cfg_sha = load_config(settings.config, settings.config_dir)  # fails fast on a bad config
    system_prompt, prompt_sha = load_prompt(settings.prompts_dir, cfg.prompts.system_version)
    release = fingerprint(os.environ.get("GIT_SHA", settings.git_sha), settings.config, cfg, cfg_sha, prompt_sha)
    log.info("release %s config=%s (%s) prompt=%s", release["release_id"], settings.config, cfg.config_version,
             cfg.prompts.system_version)
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if engine is not None:  # requests left running by a crashed/restarted process can never finish
            n = await asyncio.to_thread(fail_interrupted, engine)
            if n:
                log.warning("marked %d interrupted requests as failed", n)
        yield
        if app.state.background:
            await asyncio.gather(*app.state.background, return_exceptions=True)

    app = FastAPI(title="NimbusDesk support agent", version="0.8.0", lifespan=lifespan)
    app.add_middleware(AcceptedAt)
    telemetry.configure(engine, settings.phoenix_base_url or None, known_secrets(settings),
                        sync=settings.trace_export_sync)
    app.state.background = set()  # memory indexing tasks
    app.state.memory_indexing = True  # tests switch it off to simulate a lagging index
    app.state.slots = Slots()
    app.state.faults = faults = Faults(APP_FAULTS)
    app.state.cfg = cfg
    app.state.resolve_identity = domain_resolver(settings.domain_base_url)
    app.state.domain_transport = None  # tests route domain calls to an in-process app
    app.state.llm = None  # created on first chat request; tests put a ScriptedLLM here
    emb_cfg = cfg.retrieval.embeddings

    def embedder() -> Embedder:  # loaded on first use, then cached for the process
        return get_embedder(settings.models_dir, emb_cfg.model, emb_cfg.revision, emb_cfg.dim, emb_cfg.max_tokens)

    app.state.embedder = embedder

    @app.get("/version")
    def version() -> dict:
        return {
            "git_sha": os.environ.get("GIT_SHA", settings.git_sha),
            "config": settings.config,
            "config_version": cfg.config_version,
            "config_sha256": cfg_sha,
            "model": cfg.llm.model,
            "prompt_version": cfg.prompts.system_version,
            "prompt_sha256": prompt_sha,
            "release_id": release["release_id"],
            "release": release,
        }

    @app.get("/health")
    async def health(response: Response) -> dict:
        db = (await asyncio.to_thread(check_postgres, engine)) if engine is not None else {
            "postgres": {"status": "fail", "error": "APP_DATABASE_URL not set"},
            "vector": {"status": "fail", "error": "APP_DATABASE_URL not set"},
        }
        async with httpx.AsyncClient() as client:
            domain, phoenix = await asyncio.gather(
                check_http(client, f"{settings.domain_base_url}/health"),
                check_phoenix(client, settings.phoenix_base_url),
            )
        components = {**db, "domain": domain, "phoenix": phoenix}
        status = overall(components)
        if status == "fail":
            response.status_code = 503
        return {"status": status, "components": components}

    @app.get("/health/llm")
    async def health_llm() -> dict:
        async with httpx.AsyncClient() as client:
            result = await check_llm(client, settings.openrouter_base_url,
                                     settings.openrouter_api_key.get_secret_value())
        return {"model": cfg.llm.model, **result}

    class SearchIn(BaseModel):
        model_config = ConfigDict(extra="forbid")  # identity never comes from the body

        query: str = Field(min_length=1, max_length=1000)
        top_k: int | None = Field(default=None, ge=1, le=20)
        mode: Literal["vector", "hybrid"] | None = None

    @app.post("/v1/search")
    async def knowledge_search(body: SearchIn, response: Response,
                               me: Annotated[Identity, Depends(current_identity)]) -> dict:
        """Debug/eval view of retrieval: what the agent would see for this user and question."""
        if engine is None:
            raise HTTPException(503, detail="database not configured")
        request_id = uuid.uuid4().hex
        result = await asyncio.to_thread(search, engine, app.state.embedder(), cfg.retrieval, me, body.query,
                                         body.top_k, body.mode)
        await asyncio.to_thread(log_retrieval, engine, request_id, me, result)
        response.headers["X-Request-ID"] = request_id
        cpt = cfg.context.chars_per_token
        return {
            "request_id": request_id,
            "identity": {"user_id": me.user_id, "tenant_id": me.tenant_id, "role": me.role},
            **{k: v for k, v in result.to_trace().items() if k != "results"},
            "latency_ms": result.latency_ms,
            "hits": [{"rank": h.rank, "document_id": h.document_id, "version": h.version, "chunk_id": h.chunk_id,
                      "title": h.title, "text": h.text, "trust": h.trust, "similarity": h.similarity,
                      "rrf_score": h.rrf_score, "vector_rank": h.vector_rank, "fts_rank": h.fts_rank,
                      "est_tokens": estimate_tokens(render_document(h), cpt)} for h in result.hits],
        }

    # --- agent (task 3) ------------------------------------------------------------

    def llm() -> LLM:
        if app.state.llm is None:
            key = settings.openrouter_api_key.get_secret_value()
            if not key:
                raise HTTPException(503, detail="LLM is not configured: OPENROUTER_API_KEY is empty")
            app.state.llm = OpenRouterLLM(key, settings.openrouter_base_url, cfg.llm)
        return FaultyLLM(app.state.llm, faults) if settings.faults_enabled else app.state.llm

    def domain_for(caller: Caller) -> DomainClient:
        return DomainClient(settings.domain_base_url, caller.token, transport=app.state.domain_transport)

    async def knowledge(identity: Identity, query: str):
        down = faults.take("vector_store_down")
        return await asyncio.to_thread(search, engine, None if down else optional_embedder(), app.state.cfg.retrieval,
                                       identity, query, None, None, down)

    def optional_embedder():
        if faults.active("vector_store_down"):
            return None  # memory recall then reads the source of truth only
        try:
            return app.state.embedder()
        except Exception:  # noqa: BLE001 - no model: memory recall falls back to the source of truth
            return None

    def require_db() -> Engine:
        if engine is None:
            raise HTTPException(503, detail="database not configured")
        return engine

    def agent_deps(caller: Caller) -> AgentDeps:
        return AgentDeps(engine=require_db(), llm=llm(), cfg=app.state.cfg, system_prompt=system_prompt,
                         prompt_version=cfg.prompts.system_version, search=knowledge, domain=domain_for(caller),
                         embedder=optional_embedder, release=release)

    app.state.agent_deps = agent_deps

    class ChatIn(BaseModel):
        model_config = ConfigDict(extra="forbid")

        message: str = Field(min_length=1, max_length=4000)
        conversation_id: str | None = None

    ChatKey = Annotated[str | None, Header(alias="Idempotency-Key", max_length=200)]

    async def take_slot(request: Request) -> float:
        """Wait for a free slot; returns the wait in ms. A refusal is traced too (it is a user-visible error)."""
        b = app.state.cfg.budgets
        t = time.perf_counter()
        if not await app.state.slots.acquire(b.max_concurrency, b.queue_timeout_s):
            span = telemetry.start_root("agent.request", uuid.uuid4().hex, accepted(request)[1], **{
                "openinference.span.kind": "AGENT", "nimbus.state": "overloaded", "nimbus.reason": "no_free_slot",
                "nimbus.queue_wait_ms": round((time.perf_counter() - t) * 1000, 1)})
            telemetry.fail(span, "overloaded")
            span.end()
            raise HTTPException(503, detail={"code": "overloaded", "message": "too many concurrent requests"},
                                headers={"Retry-After": "2"})
        return (time.perf_counter() - t) * 1000

    async def begin(request: Request, caller: Caller, body: ChatIn, key: str | None, wait_ms: float):
        """Checks that must fail as plain HTTP errors, before any byte of a stream is sent."""
        try:
            return await start_turn(agent_deps(caller), caller.identity, body.conversation_id, body.message, key,
                                    accepted=accepted(request), queue_wait_ms=wait_ms)
        except ConversationNotFound:
            raise HTTPException(404, detail="conversation not found") from None
        except ConversationBusy:
            raise HTTPException(409, detail={"code": "conversation_busy",
                                             "message": "another request of this conversation is still running"}) from None
        except IdempotencyKeyReused:
            raise HTTPException(422, detail={"code": "idempotency_key_reused",
                                             "message": "Idempotency-Key already used for a different message"}) from None

    @app.post("/v1/chat")
    async def chat(request: Request, body: ChatIn, response: Response,
                   caller: Annotated[Caller, Depends(current_caller)], idempotency_key: ChatKey = None) -> dict:
        """One user turn as a single JSON answer (same core as /v1/chat/stream)."""
        wait_ms = await take_slot(request)
        try:
            turn = await begin(request, caller, body, idempotency_key, wait_ms)
            result = turn if isinstance(turn, TurnResult) else await execute_turn(turn)
        finally:
            app.state.slots.release()
        response.headers["X-Request-ID"] = result.request_id
        return result.to_dict()

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"

    @app.post("/v1/chat/stream")
    async def chat_stream(request: Request, body: ChatIn, caller: Annotated[Caller, Depends(current_caller)],
                          idempotency_key: ChatKey = None) -> StreamingResponse:
        """SSE: service events (request, status, tool, proposal, retract) and answer text (delta) are
        different event types; `done` is always last. Closing the connection cancels the agent."""
        wait_ms = await take_slot(request)
        try:
            turn = await begin(request, caller, body, idempotency_key, wait_ms)
        except BaseException:
            app.state.slots.release()
            raise
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if isinstance(turn, TurnResult):  # replay of a completed request: no LLM call
            app.state.slots.release()
            r = turn.to_dict()

            async def replay():
                yield sse("request", {"request_id": r["request_id"], "conversation_id": r["conversation_id"],
                                      "attempt": r["attempt"], "replayed": True})
                yield sse("delta", {"step": 0, "text": r["answer"]})
                yield sse("done", r)

            return StreamingResponse(replay(), media_type="text/event-stream",
                                     headers=headers | {"X-Request-ID": r["request_id"]})

        queue: asyncio.Queue = asyncio.Queue()

        async def emit(event: str, data: dict) -> None:
            queue.put_nowait((event, data))

        async def worker() -> None:
            try:
                await execute_turn(turn, emit, streamed=True)
            except asyncio.CancelledError:
                pass  # state `cancelled` is already recorded by execute_turn
            except Exception as exc:  # noqa: BLE001 - never leave a stream without an end
                log.exception("agent request %s crashed", turn.request_id)
                await asyncio.to_thread(_mark_failed, turn.request_id, type(exc).__name__)
                queue.put_nowait(("error", {"code": "internal_error", "request_id": turn.request_id}))
            finally:
                app.state.slots.release()
                queue.put_nowait(None)

        task = asyncio.create_task(worker())

        async def events():
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=2.0)
                    except TimeoutError:
                        yield ": keep-alive\n\n"  # lets the server notice a gone client while the model thinks
                        continue
                    if item is None:
                        break
                    yield sse(*item)
            finally:  # client disconnected (or stream finished): stop the agent loop
                if not task.done():
                    task.cancel()
                    await asyncio.wait({task}, timeout=10)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers=headers | {"X-Request-ID": turn.request_id})

    def _mark_failed(request_id: str, reason: str) -> None:
        with require_db().begin() as c:
            c.execute(text("UPDATE app.agent_requests SET state = 'failed', reason = :r, finished_at = now() "
                           "WHERE request_id = :q AND state = 'running'"), {"r": f"internal_{reason}", "q": request_id})

    # --- fault injection (FAULTS_ENABLED only) -----------------------------------------
    if settings.faults_enabled:
        @app.get("/_faults")
        def faults_state() -> dict:
            return faults.state()

        @app.post("/_faults/{name}")
        def arm_fault(name: str, count: int = 1) -> dict:
            try:
                faults.arm(name, count)
            except KeyError:
                raise HTTPException(404, detail=f"unknown fault; known: {sorted(APP_FAULTS)}") from None
            return faults.state()

        @app.delete("/_faults")
        def reset_faults() -> dict:
            faults.reset()
            return faults.state()

    class ConfirmIn(BaseModel):
        model_config = ConfigDict(extra="forbid")

        content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @app.get("/v1/proposals/{proposal_id}")
    async def read_proposal(proposal_id: str, me: Annotated[Identity, Depends(current_identity)]) -> dict:
        p = await asyncio.to_thread(get_proposal, require_db(), me, proposal_id)
        if p is None:
            raise HTTPException(404, detail="proposal not found")
        return p

    @app.post("/v1/proposals/{proposal_id}/confirm")
    async def confirm_proposal(
        proposal_id: str, body: ConfirmIn, response: Response, caller: Annotated[Caller, Depends(current_caller)],
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> dict:
        """The only way a ticket gets created: an explicit client command for one exact proposal."""
        if not idempotency_key or len(idempotency_key) > 200:
            raise HTTPException(400, detail="Idempotency-Key header (1..200 chars) is required")
        try:
            ticket, replayed, recovered = await confirm(require_db(), caller.identity, domain_for(caller), proposal_id,
                                                        body.content_sha256, idempotency_key)
        except ProposalError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code, "message": exc.detail}) from None
        response.status_code = 200 if replayed else 201
        return {"ticket": ticket, "replayed": replayed, "recovered_after_lost_response": recovered}

    # --- memory (task 4): explicit client commands; the model only reads ----------------

    def schedule_index(user_id: str) -> None:
        """Index after the write is committed; the source of truth is already correct without it."""
        if not app.state.memory_indexing or faults.active("memory_index_lag"):
            return
        emb = optional_embedder()
        if emb is None:
            return

        async def run():
            try:
                await asyncio.to_thread(sync_index, require_db(), emb, user_id)
            except Exception:  # noqa: BLE001 - the index may lag; recall re-checks the source of truth
                log.exception("memory indexing failed for %s", user_id)

        task = asyncio.create_task(run())
        app.state.background.add(task)
        task.add_done_callback(app.state.background.discard)

    MemoryKey = Annotated[str, Path(pattern=KEY_PATTERN)]

    class MemoryIn(BaseModel):
        model_config = ConfigDict(extra="forbid")

        value: str = Field(min_length=1, max_length=500)

    @app.get("/v1/memories")
    async def memories(me: Annotated[Identity, Depends(current_identity)]) -> dict:
        return {"memories": await asyncio.to_thread(list_memories, require_db(), me)}

    @app.put("/v1/memories/{key}")
    async def remember(key: MemoryKey, body: MemoryIn, response: Response,
                       me: Annotated[Identity, Depends(current_identity)]) -> dict:
        """Save a fact or change it (version + 1). Owner = the token's user."""
        fact, outcome = await asyncio.to_thread(memory_upsert, require_db(), me, key, body.value)
        response.status_code = 201 if outcome == "created" else 200
        if outcome != "unchanged":
            schedule_index(me.user_id)
        return {"memory": fact, "outcome": outcome}

    @app.delete("/v1/memories/{key}")
    async def forget(key: MemoryKey, me: Annotated[Identity, Depends(current_identity)]) -> dict:
        fact = await asyncio.to_thread(memory_delete, require_db(), me, key)
        if fact is None:
            raise HTTPException(404, detail="memory not found")
        schedule_index(me.user_id)
        return {"memory": fact, "outcome": "deleted"}

    @app.get("/v1/requests/{request_id}")
    async def read_request(request_id: str, me: Annotated[Identity, Depends(current_identity)]) -> dict:
        """State and journal of one agent request (owner only): what was called, with what result."""
        def load() -> dict | None:
            with require_db().connect() as c:
                row = c.execute(text("SELECT * FROM app.agent_requests WHERE request_id = :r AND user_id = :u"),
                                {"r": request_id, "u": me.user_id}).mappings().one_or_none()
                if row is None:
                    return None
                calls = c.execute(text("SELECT step, name, arguments, status, error_code, result, latency_ms "
                                       "FROM app.tool_calls WHERE request_id = :r ORDER BY id"),
                                  {"r": request_id}).mappings().all()
                retr = c.execute(text("SELECT query, evidence, results FROM app.retrieval_events "
                                      "WHERE request_id = :r ORDER BY created_at"), {"r": request_id}).mappings().all()
            return {**{k: (str(v) if k in ("conversation_id", "started_at", "finished_at") else
                          float(v) if k.startswith("cost") and v is not None else v) for k, v in row.items()},
                    "tool_calls": [dict(r) for r in calls], "retrievals": [dict(r) for r in retr]}

        data = await asyncio.to_thread(load)
        if data is None:
            raise HTTPException(404, detail="request not found")
        return data

    return app


def _from_env() -> FastAPI:
    settings = Settings()
    url = settings.app_database_url
    return create_app(settings, make_engine(url.get_secret_value()) if url else None)


def __getattr__(name: str):
    # `uvicorn app.main:app` builds the app lazily, so importing this module needs no environment.
    if name == "app":
        return _from_env()
    raise AttributeError(name)
