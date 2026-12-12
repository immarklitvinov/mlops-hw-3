"""Release fingerprint (task 8): everything that decides how the agent behaves, in one record.

    code      git sha of the image (`-dirty` = built from uncommitted changes)
    config    file name, config_version, sha256 of the file bytes
    prompt    system prompt version + sha256
    tools     sha256 of the tool schema exactly as the model receives it (names, descriptions, JSON schemas)
    model     provider model id
    index     index_version (embedding model@revision + chunking) and retrieval parameters
    corpus    corpus_version of the active documents (data, changes without a deploy: stored per request)

`release_id` = short hash of everything except the corpus: two processes with the same release_id
run the same code, config, prompt, tool schema, model and index parameters. The corpus is recorded
next to it, because a document update changes answers without changing the deployment.
"""
import hashlib
import json

from sqlalchemy import text

from app.rag.indexer import index_version
from app.tools import openai_tools
from common.config import AgentConfig


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def tools_sha256() -> str:
    return _sha(openai_tools())


def fingerprint(git_sha: str, config_name: str, cfg: AgentConfig, cfg_sha: str, prompt_sha: str) -> dict:
    r = cfg.retrieval
    static = {
        "git_sha": git_sha,
        "config": {"name": config_name, "config_version": cfg.config_version, "sha256": cfg_sha},
        "prompt": {"version": cfg.prompts.system_version, "sha256": prompt_sha},
        "tools_sha256": tools_sha256(),
        "model": cfg.llm.model,
        "index": {"index_version": index_version(r), "mode": r.mode, "top_k": r.top_k, "rrf_k": r.rrf_k,
                  "candidates_per_branch": r.candidates_per_branch},
    }
    return {"release_id": "rel-" + _sha(static)[:10], **static}


def corpus_version(conn, cfg: AgentConfig) -> str | None:
    """corpus_version of the newest index run for this config's index (None before the first index)."""
    return conn.execute(text("SELECT corpus_version FROM app.index_runs WHERE index_version = :iv "
                             "ORDER BY finished_at DESC LIMIT 1"), {"iv": index_version(cfg.retrieval)}).scalar()
