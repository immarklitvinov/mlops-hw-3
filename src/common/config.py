"""Versioned agent configuration: config/<name>.yaml validated against a strict schema."""
import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMConfig(_Strict):
    provider: Literal["openrouter"]
    model: str
    temperature: float = Field(ge=0, le=2)
    max_output_tokens: int = Field(gt=0)
    timeout_s: float = Field(gt=0)
    max_retries: int = Field(ge=0)                  # our own retry loop (SDK retries are off)
    retry_base_delay_s: float = Field(gt=0)         # backoff: base * 2^attempt, with jitter
    retry_max_delay_s: float = Field(gt=0)
    price_input_usd_per_mtok: float = Field(ge=0)   # USD per 1M input tokens
    price_output_usd_per_mtok: float = Field(ge=0)  # USD per 1M output tokens
    price_source: str


class PromptsConfig(_Strict):
    system_version: str


class EmbeddingsConfig(_Strict):
    provider: Literal["local"]
    model: str
    revision: str
    dim: int = Field(gt=0)
    max_tokens: int = Field(gt=0)


class ChunkingConfig(_Strict):
    max_chars: int = Field(gt=0)
    overlap_chars: int = Field(ge=0)


class RetrievalConfig(_Strict):
    mode: Literal["vector", "hybrid"]
    top_k: int = Field(gt=0)
    candidates_per_branch: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    weak_evidence_similarity: float = Field(ge=-1, le=1)
    embeddings: EmbeddingsConfig
    chunking: ChunkingConfig


class ContextConfig(_Strict):
    max_input_tokens: int = Field(gt=0)
    chars_per_token: float = Field(gt=0)
    # task 7/8 candidate: tell the model the caller's role and organization, taken from the server-side
    # identity (never from the user's words). Off = baseline behaviour.
    caller_context: bool = False


class MemoryConfig(_Strict):
    top_k: int = Field(gt=0)            # facts taken from the vector index per turn
    max_unindexed: int = Field(ge=0)    # newest facts not yet in the index, added from the source of truth


class BudgetsConfig(_Strict):
    max_agent_steps: int = Field(gt=0)
    max_llm_calls: int = Field(gt=0)
    max_tool_calls: int = Field(ge=0)
    max_repeated_tool_calls: int = Field(ge=0)  # identical (tool, arguments) calls tolerated per request
    request_deadline_s: float = Field(gt=0)
    max_cost_usd_per_request: float = Field(gt=0)  # soft cap, checked between steps on the estimate
    queue_timeout_s: float = Field(ge=0)           # wait for a free slot, then 503 overloaded
    max_concurrency: int = Field(gt=0)


class AgentConfig(_Strict):
    config_version: str
    llm: LLMConfig
    prompts: PromptsConfig
    retrieval: RetrievalConfig
    context: ContextConfig
    memory: MemoryConfig
    budgets: BudgetsConfig


def load_config(name: str, config_dir: Path) -> tuple[AgentConfig, str]:
    """Return the validated config and the sha256 of the file bytes."""
    raw = (config_dir / f"{name}.yaml").read_bytes()
    cfg = AgentConfig.model_validate(yaml.safe_load(raw))
    return cfg, hashlib.sha256(raw).hexdigest()
