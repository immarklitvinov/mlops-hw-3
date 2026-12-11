"""Shared fixtures.

DB tests run against nimbus_test (TEST_*_DATABASE_URL) and are skipped when those
variables are absent, so pure unit tests still run on the host with `uv run pytest`.
Every test is guarded against calls to the paid LLM provider.
"""
import os

import httpx
import pytest
from sqlalchemy import text

from common.db import make_engine, run_migrations

LLM_HOSTS = ("openrouter.ai",)


class LLMCallBlocked(RuntimeError):
    pass


def _guard(request: httpx.Request) -> None:
    if any(request.url.host == h or request.url.host.endswith("." + h) for h in LLM_HOSTS):
        raise LLMCallBlocked(f"tests must not call the LLM provider: {request.url}")


@pytest.fixture(autouse=True)
def block_llm_calls(monkeypatch):
    sync_orig = httpx.HTTPTransport.handle_request
    async_orig = httpx.AsyncHTTPTransport.handle_async_request

    def sync_handle(self, request):
        _guard(request)
        return sync_orig(self, request)

    async def async_handle(self, request):
        _guard(request)
        return await async_orig(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", sync_handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", async_handle)


def _url(name: str) -> str:
    url = os.environ.get(name)
    if not url:
        pytest.skip(f"{name} not set: run DB tests with `make test`")
    return url


@pytest.fixture(scope="session")
def app_db_url() -> str:
    return _url("TEST_APP_DATABASE_URL")


@pytest.fixture(scope="session")
def domain_db_url() -> str:
    return _url("TEST_DOMAIN_DATABASE_URL")


@pytest.fixture(scope="session")
def app_engine(app_db_url):
    run_migrations("app", app_db_url)
    engine = make_engine(app_db_url)
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def domain_engine(domain_db_url):
    run_migrations("domain", domain_db_url)
    engine = make_engine(domain_db_url)
    yield engine
    engine.dispose()


@pytest.fixture
def clean_app(app_engine):
    with app_engine.begin() as c:
        c.execute(text("TRUNCATE app.memory_vectors, app.memories, app.tool_calls, app.proposals, app.agent_requests, app.retrieval_events, app.trace_spans, "
                       "app.index_runs, app.chunks, app.messages, app.conversations, app.documents CASCADE"))
    return app_engine


@pytest.fixture
def clean_domain(domain_engine):
    with domain_engine.begin() as c:
        c.execute(text(
            "TRUNCATE domain.idempotency_keys, domain.tickets, domain.service_statuses, "
            "domain.accounts, domain.identities CASCADE"
        ))
        c.execute(text("ALTER SEQUENCE domain.ticket_seq RESTART WITH 1"))
    return domain_engine
