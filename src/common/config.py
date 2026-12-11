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
    max_retries: int = Field(ge=0)


class PromptsConfig(_Strict):
    system_version: str


class RetrievalConfig(_Strict):
    top_k: int = Field(gt=0)


class BudgetsConfig(_Strict):
    max_agent_steps: int = Field(gt=0)
    max_llm_calls: int = Field(gt=0)
    max_tool_calls: int = Field(ge=0)
    request_deadline_s: float = Field(gt=0)
    max_concurrency: int = Field(gt=0)


class AgentConfig(_Strict):
    config_version: str
    llm: LLMConfig
    prompts: PromptsConfig
    retrieval: RetrievalConfig
    budgets: BudgetsConfig


def load_config(name: str, config_dir: Path) -> tuple[AgentConfig, str]:
    """Return the validated config and the sha256 of the file bytes."""
    raw = (config_dir / f"{name}.yaml").read_bytes()
    cfg = AgentConfig.model_validate(yaml.safe_load(raw))
    return cfg, hashlib.sha256(raw).hexdigest()
