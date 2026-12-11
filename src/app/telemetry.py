"""Tracing: OpenTelemetry spans for every stage of one user request.

* trace_id == request_id (32 hex chars): the id the client gets in `X-Request-ID` and in the
  `request` event opens the trace in Phoenix and in `app.trace_spans` without any lookup table.
* Attribute names follow OpenInference (openinference.span.kind, llm.*, input.value, ...), so
  Phoenix renders LLM / TOOL / RETRIEVER spans, token counts and messages natively.
* Two exporters, both in a background thread (never on the request path):
  - OTLP/HTTP -> Phoenix UI (PHOENIX_BASE_URL; empty disables it);
  - Postgres  -> app.trace_spans, the durable copy used by `make trace` and `make metrics`.
  An exporter failure is logged and dropped: tracing never breaks a request.
* Every text attribute goes through the Redactor: no tokens, keys or contact data in traces.
"""
import contextvars
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.trace import Span, Status, StatusCode
from sqlalchemy import Engine, text

from app.redact import Redactor

log = logging.getLogger("app.telemetry")
PROJECT = "nimbusdesk"

_next_trace_id: contextvars.ContextVar[int | None] = contextvars.ContextVar("next_trace_id", default=None)
_provider: TracerProvider | None = None
redact = Redactor()


class RequestIdGenerator(RandomIdGenerator):
    """Root spans of agent requests take the request id as their trace id."""

    def generate_trace_id(self) -> int:
        forced = _next_trace_id.get()
        return forced if forced is not None else super().generate_trace_id()


class PostgresSpanExporter(SpanExporter):
    def __init__(self, engine: Engine):
        self.engine = engine

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        rows = [span_row(s) for s in spans]
        try:
            with self.engine.begin() as c:
                c.execute(text(
                    "INSERT INTO app.trace_spans (trace_id, span_id, parent_span_id, name, kind, start_ts, end_ts, "
                    "duration_ms, status, status_message, attributes, events) VALUES (:trace_id, :span_id, "
                    ":parent_span_id, :name, :kind, :start_ts, :end_ts, :duration_ms, :status, :status_message, "
                    "CAST(:attributes AS jsonb), CAST(:events AS jsonb)) ON CONFLICT DO NOTHING"), rows)
            return SpanExportResult.SUCCESS
        except Exception:  # noqa: BLE001 - losing a trace must not break anything else
            log.warning("could not store %d spans", len(rows), exc_info=True)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        pass


def _ts(ns: int) -> datetime:
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)


def span_row(s: ReadableSpan) -> dict:
    attrs = dict(s.attributes or {})
    return {
        "trace_id": format(s.context.trace_id, "032x"), "span_id": format(s.context.span_id, "016x"),
        "parent_span_id": format(s.parent.span_id, "016x") if s.parent else None, "name": s.name,
        "kind": str(attrs.get("openinference.span.kind", "CHAIN")),
        "start_ts": _ts(s.start_time), "end_ts": _ts(s.end_time), "duration_ms": (s.end_time - s.start_time) / 1e6,
        "status": s.status.status_code.name, "status_message": s.status.description,
        "attributes": json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in attrs.items()},
                                 ensure_ascii=False, default=str),
        "events": json.dumps([{"name": e.name, "ts": _ts(e.timestamp).isoformat(),
                               "attributes": dict(e.attributes or {})} for e in s.events],
                             ensure_ascii=False, default=str),
    }


def configure(engine: Engine | None, phoenix_url: str | None, secrets: list[str], *, sync: bool = False,
              extra: SpanExporter | None = None, service: str = "nimbus-app") -> TracerProvider:
    """(Re)build the provider. `sync=True` exports on span end (tests); production batches."""
    global _provider, redact
    redact = Redactor(secrets)
    if _provider is not None:
        _provider.shutdown()
    provider = TracerProvider(resource=Resource.create({"service.name": service,
                                                         "openinference.project.name": PROJECT}),
                              id_generator=RequestIdGenerator())
    wrap = SimpleSpanProcessor if sync else BatchSpanProcessor
    if engine is not None:
        provider.add_span_processor(wrap(PostgresSpanExporter(engine)))
    if phoenix_url:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=phoenix_url.rstrip("/") + "/v1/traces",
                                                                         timeout=3)))
    if extra is not None:
        provider.add_span_processor(SimpleSpanProcessor(extra))
    _provider = provider
    return provider


def tracer() -> trace.Tracer:
    return (_provider or trace.get_tracer_provider()).get_tracer("nimbusdesk")


def flush() -> None:
    if _provider is not None:
        _provider.force_flush()


def start_root(name: str, request_id: str, start_ns: int | None = None, **attrs) -> Span:
    """Start the root span of a request with trace_id = request_id (not made current here)."""
    token = _next_trace_id.set(int(request_id, 16))
    try:
        span = tracer().start_span(name, context=trace.set_span_in_context(trace.INVALID_SPAN), start_time=start_ns)
    finally:
        _next_trace_id.reset(token)
    set_attrs(span, attrs)
    return span


def set_attrs(span: Span, attrs: dict) -> None:
    for k, v in attrs.items():
        if v is None:
            continue
        if isinstance(v, str):
            v = redact(v)
        elif isinstance(v, (dict, list)) and not (isinstance(v, list) and all(isinstance(x, (int, float)) for x in v)):
            v = redact(json.dumps(v, ensure_ascii=False, default=str))
        span.set_attribute(k, v)


def set_messages(span: Span, prefix: str, messages: list[dict]) -> None:
    """OpenInference flattened messages: llm.input_messages.<i>.message.role / .content / tool calls."""
    for i, m in enumerate(messages):
        base = f"{prefix}.{i}.message"
        span.set_attribute(f"{base}.role", m.get("role", ""))
        if m.get("content"):
            span.set_attribute(f"{base}.content", redact(m["content"]))
        for j, tc in enumerate(m.get("tool_calls") or []):
            fn = tc.get("function", tc)
            span.set_attribute(f"{base}.tool_calls.{j}.tool_call.function.name", fn.get("name", ""))
            span.set_attribute(f"{base}.tool_calls.{j}.tool_call.function.arguments", redact(fn.get("arguments", "")))
        if m.get("tool_call_id"):
            span.set_attribute(f"{base}.tool_call_id", m["tool_call_id"])


def fail(span: Span, message: str) -> None:
    span.set_status(Status(StatusCode.ERROR, redact(message, 300)))
