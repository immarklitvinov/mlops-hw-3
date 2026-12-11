"""Agent tools: strict argument/result schemas, validation BEFORE execution, controlled errors.

The model only chooses a tool name and JSON arguments. Who the user is, which tenant and which
token are used comes from ToolContext, built by trusted code from the request's bearer token.
No tool takes user_id / tenant_id, SQL, URLs or shell commands: extra fields are rejected.
"""
import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import Engine

from app.domain_client import DomainClient, DomainError, DomainUnavailable
from app.proposals import create_proposal
from app.rag.context import DOCUMENTS_PREAMBLE, render_document
from app.rag.search import Hit, SearchResult, log_retrieval
from common.identity import Identity

SERVICE_ID = r"^[a-z][a-z0-9_]{0,31}$"
ErrorCode = Literal["unknown_tool", "invalid_arguments", "not_found", "access_denied", "upstream_error",
                    "retrieval_unavailable",
                    "duplicate_call", "budget_exhausted", "result_too_large"]


class ToolError(Exception):
    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- argument schemas (sent to the model as JSON Schema) --------------------------------

class SearchArgs(_Args):
    query: str = Field(min_length=1, max_length=500, description="Поисковый запрос по документации NimbusDesk")


class NoArgs(_Args):
    pass


class StatusArgs(_Args):
    service_id: str = Field(pattern=SERVICE_ID, description="Идентификатор сервиса, например upload, auth, search")
    region: str | None = Field(default=None, pattern=r"^[a-z]{2,8}$",
                               description="Регион (eu, us). Не указывай, если пользователь не назвал регион: "
                                           "сервер подставит регион организации")


class TicketArgs(_Args):
    ticket_id: str = Field(pattern=r"^T\d{1,9}$", description="Номер обращения, например T100")


class CreateTicketArgs(_Args):
    service_id: str = Field(pattern=SERVICE_ID, description="Сервис, к которому относится проблема")
    subject: str = Field(min_length=1, max_length=200, description="Краткая тема обращения")
    description: str = Field(min_length=1, max_length=4000, description="Описание проблемы")
    priority: Literal["P1", "P2", "P3", "P4"] = Field(description="Приоритет по документу support_priority")


# --- result schemas (validated before the model sees them) ------------------------------

class DocOut(BaseModel):
    document_id: str
    version: int
    title: str
    trust: Literal["reference", "untrusted_import"]
    text: str


class SearchOut(BaseModel):
    evidence: Literal["ok", "weak", "none", "degraded"]
    documents: list[DocOut]


class AccountOut(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: float
    storage_limit_gib: float


class StatusOut(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketOut(BaseModel):
    ticket_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    status: str


class ProposalOut(BaseModel):
    proposal_id: str
    status: Literal["pending"]
    content_sha256: str
    ticket: CreateTicketArgs
    note: str


# --- execution context --------------------------------------------------------------

@dataclass
class ToolContext:
    identity: Identity
    domain: DomainClient
    engine: Engine
    conversation_id: uuid.UUID
    request_id: str
    search: Callable[[Identity, str], Awaitable[SearchResult]]
    retrieved: dict[tuple[str, int], Hit] = field(default_factory=dict)  # every chunk shown to the model
    proposal: dict | None = None
    _services: list[dict] | None = None

    async def services(self) -> list[dict]:
        if self._services is None:
            self._services = await self.domain.services()
        return self._services


async def _domain(coro: Awaitable[dict], not_found: str) -> dict:
    try:
        return await coro
    except DomainError as exc:
        if exc.status == 404:
            raise ToolError("not_found", not_found) from None
        if exc.status in (401, 403):
            raise ToolError("access_denied", "access denied") from None
        if exc.status < 500:
            raise ToolError("invalid_arguments", exc.detail) from None
        raise ToolError("upstream_error", f"domain service error {exc.status}") from None
    except DomainUnavailable:
        raise ToolError("upstream_error", "domain service unavailable") from None


async def _check_service(ctx: ToolContext, service_id: str, region: str | None = None) -> None:
    try:
        known = {s["service_id"]: s["regions"] for s in await ctx.services()}
    except (DomainError, DomainUnavailable):
        raise ToolError("upstream_error", "cannot load the list of services") from None
    if service_id not in known:
        raise ToolError("invalid_arguments", f"unknown service_id {service_id!r}; allowed: {sorted(known)}")
    if region is not None and region not in known[service_id]:
        raise ToolError("invalid_arguments", f"unknown region {region!r} for {service_id}; allowed: {known[service_id]}")


# --- tool implementations -----------------------------------------------------------

async def _search(ctx: ToolContext, a: SearchArgs) -> SearchOut:
    try:
        result = await ctx.search(ctx.identity, a.query)
    except Exception:  # noqa: BLE001 - both retrieval branches failed: a controlled error, not a crash
        raise ToolError("retrieval_unavailable", "knowledge base is temporarily unavailable") from None
    # trace: the same retrieval_events row as /v1/search, linked to the agent request id
    await asyncio.to_thread(log_retrieval, ctx.engine, ctx.request_id, ctx.identity, result)
    for h in result.hits:
        ctx.retrieved[(h.document_id, h.version)] = h
    return SearchOut(evidence=result.evidence, documents=[
        DocOut(document_id=h.document_id, version=h.version, title=h.title, trust=h.trust, text=h.text)
        for h in result.hits])


def _render_search(out: SearchOut, ctx: ToolContext) -> str:
    if not out.documents:
        return "Ничего не найдено в доступной пользователю документации (evidence=none)."
    docs = "\n".join(render_document(ctx.retrieved[(d.document_id, d.version)]) for d in out.documents)
    hint = {"weak": " Сходство низкое: проверь, есть ли ответ в тексте.",
            "degraded": " Смысловой поиск временно недоступен, результаты только по совпадению слов: "
                        "проверь, есть ли ответ в тексте."}.get(out.evidence, "")
    return f"{DOCUMENTS_PREAMBLE}\nevidence={out.evidence}.{hint}\n{docs}"


async def _account(ctx: ToolContext, a: NoArgs) -> AccountOut:
    return AccountOut.model_validate(await _domain(ctx.domain.account(), "account not found"))


async def _status(ctx: ToolContext, a: StatusArgs) -> StatusOut:
    await _check_service(ctx, a.service_id, a.region)
    return StatusOut.model_validate(await _domain(ctx.domain.service_status(a.service_id, a.region),
                                                  f"no status for {a.service_id}"))


async def _ticket(ctx: ToolContext, a: TicketArgs) -> TicketOut:
    # the domain answers 404 both for a missing ticket and for someone else's: no existence leak
    return TicketOut.model_validate(await _domain(ctx.domain.ticket(a.ticket_id),
                                                  f"ticket {a.ticket_id} not found or not visible to this user"))


async def _create_ticket(ctx: ToolContext, a: CreateTicketArgs) -> ProposalOut:
    await _check_service(ctx, a.service_id)
    p = await asyncio.to_thread(create_proposal, ctx.engine, ctx.identity, ctx.conversation_id, ctx.request_id,
                                a.model_dump())
    ctx.proposal = p
    return ProposalOut(proposal_id=p["proposal_id"], status="pending", content_sha256=p["content_sha256"], ticket=a,
                       note="Обращение ещё НЕ создано. Покажи пользователю это предложение; создать его можно только "
                            "отдельным подтверждением в клиенте (команда /confirm), не сообщением в чате.")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    result: type[BaseModel]
    run: Callable[[ToolContext, BaseModel], Awaitable[BaseModel]]
    render: Callable[[BaseModel, ToolContext], str] | None = None


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("search_knowledge", "Поиск по документации NimbusDesk: правила, лимиты тарифов, инструкции. "
         "Возвращает только актуальные версии документов, доступные пользователю.", SearchArgs, SearchOut,
         _search, _render_search),  # type: ignore[arg-type]
    Tool("get_account", "Текущий тариф, регион и использование хранилища организации пользователя. "
         "Организацию определяет сервер.", NoArgs, AccountOut, _account),  # type: ignore[arg-type]
    Tool("get_service_status", "Текущее состояние сервиса (штатно, деградация, авария) и инцидент.",
         StatusArgs, StatusOut, _status),  # type: ignore[arg-type]
    Tool("get_ticket", "Состояние обращения в поддержку по номеру. Пользователь видит свои обращения, "
         "оператор — обращения своей организации.", TicketArgs, TicketOut, _ticket),  # type: ignore[arg-type]
    Tool("create_ticket", "Подготовить ПРЕДЛОЖЕНИЕ обращения в поддержку. Обращение не создаётся: "
         "его создаёт пользователь отдельным подтверждением.", CreateTicketArgs, ProposalOut,
         _create_ticket),  # type: ignore[arg-type]
]}


def _schema(model: type[BaseModel]) -> dict:
    s = model.model_json_schema()
    s.pop("title", None)
    for prop in s.get("properties", {}).values():
        prop.pop("title", None)
    return s


def openai_tools() -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                              "parameters": _schema(t.args)}} for t in TOOLS.values()]


def parse_args(name: str, raw: str) -> tuple[Tool, BaseModel]:
    """Validate a model's tool call before running anything."""
    tool = TOOLS.get(name)
    if tool is None:
        raise ToolError("unknown_tool", f"unknown tool {name!r}; available: {sorted(TOOLS)}")
    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        raise ToolError("invalid_arguments", "arguments are not valid JSON") from None
    if not isinstance(data, dict):
        raise ToolError("invalid_arguments", "arguments must be a JSON object")
    try:
        return tool, tool.args.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors())
        raise ToolError("invalid_arguments", problems) from None


async def execute(tool: Tool, args: BaseModel, ctx: ToolContext) -> tuple[BaseModel, str]:
    """Run a validated call; return (validated result, text for the model)."""
    out = await tool.run(ctx, args)
    out = tool.result.model_validate(out.model_dump())  # result schema check
    text = tool.render(out, ctx) if tool.render else json.dumps(out.model_dump(), ensure_ascii=False)
    return out, text
