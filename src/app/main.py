"""Support agent application: health, version, knowledge search (task 2), agent chat and proposals (task 3)."""
import asyncio
import hashlib
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Path, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, text

from app.agent import AgentDeps, ConversationBusy, ConversationNotFound, fail_interrupted, run_turn
from app.domain_client import DomainClient
from app.health import check_http, check_llm, check_postgres, overall
from app.identity import Caller, current_caller, current_identity, domain_resolver
from app.llm import LLM, OpenRouterLLM
from app.memory import KEY_PATTERN, delete as memory_delete, list_memories, sync_index, upsert as memory_upsert
from app.proposals import ProposalError, confirm, get_proposal
from app.rag.context import estimate_tokens, render_document
from app.rag.embedder import Embedder, get_embedder
from app.rag.search import log_retrieval, search
from common.identity import Identity
from common.config import load_config
from common.db import make_engine
from common.settings import Settings

log = logging.getLogger("app")


def load_prompt(prompts_dir, version: str) -> tuple[str, str]:
    raw = (prompts_dir / f"system_{version}.md").read_bytes()
    return raw.decode(), hashlib.sha256(raw).hexdigest()


def create_app(settings: Settings, engine: Engine | None) -> FastAPI:
    cfg, cfg_sha = load_config(settings.config, settings.config_dir)  # fails fast on a bad config
    system_prompt, prompt_sha = load_prompt(settings.prompts_dir, cfg.prompts.system_version)
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if engine is not None:  # requests left running by a crashed/restarted process can never finish
            n = await asyncio.to_thread(fail_interrupted, engine)
            if n:
                log.warning("marked %d interrupted requests as failed", n)
        yield
        if app.state.background:
            await asyncio.gather(*app.state.background, return_exceptions=True)

    app = FastAPI(title="NimbusDesk support agent", version="0.4.0", lifespan=lifespan)
    app.state.background = set()  # memory indexing tasks
    app.state.memory_indexing = True  # tests switch it off to simulate a lagging index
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
                check_http(client, f"{settings.phoenix_base_url}/healthz"),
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
        return app.state.llm

    def domain_for(caller: Caller) -> DomainClient:
        return DomainClient(settings.domain_base_url, caller.token, transport=app.state.domain_transport)

    async def knowledge(identity: Identity, query: str):
        return await asyncio.to_thread(search, engine, app.state.embedder(), app.state.cfg.retrieval, identity, query)

    def optional_embedder():
        try:
            return app.state.embedder()
        except Exception:  # noqa: BLE001 - no model: memory recall falls back to the source of truth
            return None

    def require_db() -> Engine:
        if engine is None:
            raise HTTPException(503, detail="database not configured")
        return engine

    class ChatIn(BaseModel):
        model_config = ConfigDict(extra="forbid")

        message: str = Field(min_length=1, max_length=4000)
        conversation_id: str | None = None

    @app.post("/v1/chat")
    async def chat(body: ChatIn, response: Response, caller: Annotated[Caller, Depends(current_caller)]) -> dict:
        """One user turn: the agent may call tools, then answers. Streaming (SSE) arrives in task 5."""
        deps = AgentDeps(engine=require_db(), llm=llm(), cfg=app.state.cfg, system_prompt=system_prompt,
                         prompt_version=cfg.prompts.system_version, search=knowledge, domain=domain_for(caller),
                         embedder=optional_embedder)
        try:
            result = await run_turn(deps, caller.identity, body.conversation_id, body.message)
        except ConversationNotFound:
            raise HTTPException(404, detail="conversation not found") from None
        except ConversationBusy:
            raise HTTPException(409, detail={"code": "conversation_busy",
                                             "message": "another request of this conversation is still running"}) from None
        response.headers["X-Request-ID"] = result.request_id
        return result.to_dict()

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
            ticket, replayed = await confirm(require_db(), caller.identity, domain_for(caller), proposal_id,
                                             body.content_sha256, idempotency_key)
        except ProposalError as exc:
            raise HTTPException(exc.status, detail={"code": exc.code, "message": exc.detail}) from None
        response.status_code = 200 if replayed else 201
        return {"ticket": ticket, "replayed": replayed}

    # --- memory (task 4): explicit client commands; the model only reads ----------------

    def schedule_index(user_id: str) -> None:
        """Index after the write is committed; the source of truth is already correct without it."""
        if not app.state.memory_indexing:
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
