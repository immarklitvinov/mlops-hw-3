"""LLM clients behind one streaming interface: OpenRouter, a scripted stand-in, a fault injector.

    async for event in llm.stream(messages, tools):
        TextDelta(text)  -- a fragment of answer text, forwarded to the client at once
        LLMReply(...)    -- the last event: full text, tool calls, token usage

Retries are NOT done here (SDK retries are off): the agent retries with backoff inside the
request deadline, and knows whether text already reached the client (see agent.py).
"""
import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

import openai
from openai import AsyncOpenAI

from common.config import LLMConfig
from common.faults import Faults

ErrorKind = Literal["timeout", "rate_limit", "server", "client", "connection"]
RETRYABLE: set[str] = {"timeout", "rate_limit", "server", "connection"}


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
    first_chunk_ms: float | None = None  # provider stream: first chunk of any kind (text or tool call)
    generation_id: str | None = None     # OpenRouter generation id: look the call up on their side


@dataclass(frozen=True)
class TextDelta:
    text: str


class LLMError(Exception):
    def __init__(self, kind: ErrorKind, detail: str, retry_after: float | None = None):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail, self.retry_after = kind, detail, retry_after

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE


class LLM(Protocol):
    def stream(self, messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | LLMReply]: ...


async def collect(llm, messages: list[dict], tools: list[dict]) -> LLMReply:
    """Non-streaming use of any client."""
    reply = None
    async for ev in stream_of(llm, messages, tools):
        if isinstance(ev, LLMReply):
            reply = ev
    assert reply is not None
    return reply


async def stream_of(llm, messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | LLMReply]:
    """Stream from a client; one that only has `complete` yields its text as a single fragment."""
    if hasattr(llm, "stream"):
        async for ev in llm.stream(messages, tools):
            yield ev
        return
    reply = await llm.complete(messages, tools)
    if reply.content:
        yield TextDelta(reply.content)
    yield reply


def _retry_after(exc: openai.APIStatusError) -> float | None:
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value is not None else None
    except (ValueError, AttributeError):
        return None


class OpenRouterLLM:
    """OpenAI-compatible chat completions with streaming and native tool calling."""

    def __init__(self, api_key: str, base_url: str, cfg: LLMConfig):
        self.cfg = cfg
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=cfg.timeout_s, max_retries=0)

    async def stream(self, messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | LLMReply]:
        started = time.perf_counter()
        text: list[str] = []
        calls: dict[int, dict] = {}
        usage = None
        model = self.cfg.model
        first_chunk_ms = None
        generation_id = None
        try:
            stream = await self.client.chat.completions.create(
                model=self.cfg.model, messages=messages, tools=tools or openai.omit,
                temperature=self.cfg.temperature, max_tokens=self.cfg.max_output_tokens,
                stream=True, stream_options={"include_usage": True},
                extra_body={"usage": {"include": True}},  # OpenRouter: report the real cost
            )
            try:
                async for chunk in stream:
                    if first_chunk_ms is None:
                        first_chunk_ms = (time.perf_counter() - started) * 1000
                    generation_id = generation_id or chunk.id
                    model = chunk.model or model
                    if chunk.usage:
                        usage = chunk.usage
                    for choice in chunk.choices:
                        delta = choice.delta
                        if delta.content:
                            text.append(delta.content)
                            yield TextDelta(delta.content)
                        for tc in delta.tool_calls or []:  # tool calls arrive in fragments, keyed by index
                            slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                            slot["id"] = tc.id or slot["id"]
                            if tc.function:
                                slot["name"] += tc.function.name or ""
                                slot["arguments"] += tc.function.arguments or ""
            finally:
                await stream.close()  # also on cancellation: closes the HTTP connection to the provider
        except openai.APITimeoutError as exc:
            raise LLMError("timeout", str(exc)) from exc
        except openai.RateLimitError as exc:
            raise LLMError("rate_limit", "429", _retry_after(exc)) from exc
        except openai.APIStatusError as exc:
            kind: ErrorKind = "server" if exc.status_code >= 500 else "client"
            raise LLMError(kind, str(exc.status_code), _retry_after(exc)) from exc
        except (openai.APIConnectionError, openai.APIError) as exc:
            raise LLMError("connection", type(exc).__name__) from exc
        cost = (usage.model_extra or {}).get("cost") if usage else None
        yield LLMReply(
            content="".join(text) or None,
            tool_calls=tuple(ToolCall(c["id"], c["name"], c["arguments"]) for _, c in sorted(calls.items())),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=model, latency_ms=(time.perf_counter() - started) * 1000,
            cost_usd_reported=float(cost) if cost is not None else None,
            first_chunk_ms=first_chunk_ms, generation_id=generation_id,
        )


class FaultyLLM:
    """Wraps a client and injects the armed LLM faults (FAULTS_ENABLED only)."""

    def __init__(self, inner, faults: Faults):
        self.inner, self.faults = inner, faults

    async def stream(self, messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | LLMReply]:
        if self.faults.take("llm_rate_limit"):
            raise LLMError("rate_limit", "429 (fault)", retry_after=0.2)
        if self.faults.take("llm_server_error"):
            raise LLMError("server", "503 (fault)")
        if self.faults.take("llm_timeout"):
            await asyncio.sleep(1.0)
            raise LLMError("timeout", "no answer within timeout (fault)")
        cut = self.faults.take("llm_stream_cut")
        async for ev in stream_of(self.inner, messages, tools):
            yield ev
            if cut and isinstance(ev, TextDelta):
                raise LLMError("connection", "stream broken after first fragment (fault)")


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
    """Returns prepared replies in order (or from a function of the conversation so far), streamed
    in small fragments. Records every request, so tests can assert exactly what reached the model.
    """
    script: list[LLMReply] | Callable[[list[dict], int], LLMReply]
    requests: list[list[dict]] = field(default_factory=list)
    chunk: int = 6
    delay_s: float = 0.0  # pause between fragments (to test cancellation mid-stream)

    def _next(self, messages: list[dict]) -> LLMReply:
        self.requests.append(json.loads(json.dumps(messages)))  # deep copy of what was sent
        n = len(self.requests) - 1
        if callable(self.script):
            return self.script(messages, n)
        if n >= len(self.script):
            raise AssertionError(f"ScriptedLLM: no reply prepared for call #{n + 1}")
        return self.script[n]

    async def stream(self, messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | LLMReply]:
        reply = self._next(messages)
        text = reply.content or ""
        for i in range(0, len(text), self.chunk):
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield TextDelta(text[i:i + self.chunk])
        yield reply

    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        return self._next(messages)

    def sent_text(self) -> str:
        """Everything the model has seen, as one string (for leak checks)."""
        return json.dumps(self.requests, ensure_ascii=False)
