"""Shared helpers for developer/eval scripts run inside the app container.

These tools are a trusted harness: they take identities straight from the supplied
fixtures instead of tokens. The HTTP API (/v1/search) always resolves identity by token.
"""
import json
from pathlib import Path

from sqlalchemy import Engine

from app.rag.embedder import Embedder, get_embedder
from common.config import AgentConfig, load_config
from common.db import make_engine
from common.identity import Identity
from common.settings import Settings


def identities(data_dir: Path) -> dict[str, Identity]:
    state = json.loads((data_dir / "service_state.json").read_text(encoding="utf-8"))
    return {i["user_id"]: Identity(i["user_id"], i["tenant_id"], i["role"]) for i in state["identities"]}


def runtime() -> tuple[Settings, AgentConfig, Engine, Embedder]:
    s = Settings()
    cfg, _ = load_config(s.config, s.config_dir)
    if s.app_database_url is None:
        raise SystemExit("APP_DATABASE_URL is not set")
    e = cfg.retrieval.embeddings
    return s, cfg, make_engine(s.app_database_url.get_secret_value()), get_embedder(
        s.models_dir, e.model, e.revision, e.dim, e.max_tokens)
