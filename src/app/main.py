"""Support agent application. Task 1 scope: health, LLM availability and version endpoints."""
import asyncio
import os

import httpx
from fastapi import FastAPI, Response
from sqlalchemy import Engine

from app.health import check_http, check_llm, check_postgres, overall
from common.config import load_config
from common.db import make_engine
from common.settings import Settings


def create_app(settings: Settings, engine: Engine | None) -> FastAPI:
    cfg, cfg_sha = load_config(settings.config, settings.config_dir)  # fails fast on a bad config
    app = FastAPI(title="NimbusDesk support agent", version="0.1.0")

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
