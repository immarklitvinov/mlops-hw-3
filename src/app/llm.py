"""LLM clients behind one interface: the real OpenRouter client and a scripted stand-in for tests.

The agent only sees `LLM.complete(messages, tools) -> LLMReply`. Tests use ScriptedLLM, so
`make test` never spends money; quality is measured with the real model (task 7).
"""
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

import openai
from openai import AsyncOpenAI

from common.config import LLMConfig


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text exactly as the model produced it


@dataclass(frozen=True)
class LLMReply:
    content: str | None
    tool_calls: tuple[ToolCall, ...]
    prompt_tokens: int
    completion_tokens: int
    model: str
    latency_ms: float
    cost_usd_reported: float | None = None  # OpenRouter's own figure, when it sends one


class LLMError(Exception):
    def __init__(self, kind: Literal["timeout", "rate_limit", "server", "client", "connection"], detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind


class LLM(Protocol):
    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMReply: ...


class OpenRouterLLM:
    """OpenAI-compatible chat completions with native tool calling. SDK retries 429/5xx itself."""

    def __init__(self, api_key: str, base_url: str, cfg: LLMConfig):
        self.cfg = cfg
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=cfg.timeout_s,
                                  max_retries=cfg.max_retries)

    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        started = time.perf_counter()
        try:
            r = await self.client.chat.completions.create(
                model=self.cfg.model,
                messages=messages,
                tools=tools or openai.omit,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_output_tokens,
                extra_body={"usage": {"include": True}},  # OpenRouter: report the real cost
            )
        except openai.APITimeoutError as exc:
            raise LLMError("timeout", str(exc)) from exc
        except openai.RateLimitError as exc:
            raise LLMError("rate_limit", str(exc)) from exc
        except openai.APIStatusError as exc:
            raise LLMError("server" if exc.status_code >= 500 else "client", f"{exc.status_code}") from exc
        except openai.APIConnectionError as exc:
            raise LLMError("connection", str(exc)) from exc
        msg = r.choices[0].message
        usage = r.usage
        cost = (usage.model_extra or {}).get("cost") if usage else None
        return LLMReply(
            content=msg.content,
            tool_calls=tuple(ToolCall(tc.id, tc.function.name, tc.function.arguments or "")
                             for tc in (msg.tool_calls or [])),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=r.model,
            latency_ms=(time.perf_counter() - started) * 1000,
            cost_usd_reported=float(cost) if cost is not None else None,
        )


# --- scripted stand-in --------------------------------------------------------------

def say(text: str) -> LLMReply:
    return LLMReply(text, (), 100, 20, "scripted", 1.0)


def call(*calls: tuple[str, dict | str]) -> LLMReply:
    """call(("get_account", {}), ("get_ticket", {"ticket_id": "T100"})): one step with tool calls."""
    tcs = tuple(ToolCall(f"call_{i}", name, args if isinstance(args, str) else json.dumps(args, ensure_ascii=False))
                for i, (name, args) in enumerate(calls))
    return LLMReply(None, tcs, 100, 20, "scripted", 1.0)


@dataclass
class ScriptedLLM:
    """Returns prepared replies in order (or from a function of the conversation so far).

    Records every request, so tests can assert exactly what reached the model.
    """
    script: list[LLMReply] | Callable[[list[dict], int], LLMReply]
    requests: list[list[dict]] = field(default_factory=list)

    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        self.requests.append(json.loads(json.dumps(messages)))  # deep copy of what was sent
        n = len(self.requests) - 1
        if callable(self.script):
            return self.script(messages, n)
        if n >= len(self.script):
            raise AssertionError(f"ScriptedLLM: no reply prepared for call #{n + 1}")
        return self.script[n]

    def sent_text(self) -> str:
        """Everything the model has seen, as one string (for leak checks)."""
        return json.dumps(self.requests, ensure_ascii=False)

