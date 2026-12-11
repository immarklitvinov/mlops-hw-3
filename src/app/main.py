"""Support agent application: health, version and (task 2) knowledge search endpoints."""
import asyncio
import os
import uuid
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine

from app.health import check_http, check_llm, check_postgres, overall
from app.identity import current_identity, domain_resolver
from app.rag.context import estimate_tokens, render_document
from app.rag.embedder import Embedder, get_embedder
from app.rag.search import log_retrieval, search
from common.identity import Identity
from common.config import load_config
from common.db import make_engine
from common.settings import Settings


def create_app(settings: Settings, engine: Engine | None) -> FastAPI:
    cfg, cfg_sha = load_config(settings.config, settings.config_dir)  # fails fast on a bad config
    app = FastAPI(title="NimbusDesk support agent", version="0.2.0")
    app.state.resolve_identity = domain_resolver(settings.domain_base_url)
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
