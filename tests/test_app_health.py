"""App skeleton: version reports the config fingerprint; LLM check costs nothing and is guarded in tests."""
import asyncio
import hashlib
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.health import check_llm, overall
from app.main import create_app
from common.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CONFIG_DIR", str(ROOT / "config"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    return TestClient(create_app(Settings(), engine=None))


def test_version_reports_config_hash(client):
    body = client.get("/version").json()
    assert body["config_version"] == "baseline-0.5.0"
    assert body["config_sha256"] == hashlib.sha256((ROOT / "config/baseline.yaml").read_bytes()).hexdigest()
    assert body["model"] == "anthropic/claude-haiku-5.5"


def test_health_llm_no_key(client):
    body = client.get("/health/llm").json()
    assert body["status"] == "no_key"


def test_health_without_db_is_fail(client):
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["components"]["postgres"]["status"] == "fail"


def test_overall_phoenix_only_degrades():
    ok = {"status": "ok"}
    assert overall({"postgres": ok, "vector": ok, "domain": ok, "phoenix": {"status": "fail"}}) == "degraded"
    assert overall({"postgres": ok, "vector": ok, "domain": {"status": "fail"}, "phoenix": ok}) == "fail"


def test_no_llm_calls():
    """The autouse guard in conftest must stop any real request to the provider."""
    async def call():
        async with httpx.AsyncClient() as c:
            return await check_llm(c, "https://openrouter.ai/api/v1", "sk-or-fake")

    with pytest.raises(Exception, match="must not call the LLM provider"):
        asyncio.run(call())


def test_phoenix_rejecting_spans_is_a_failure_not_ok():
    import asyncio

    import httpx

    from app.health import check_phoenix

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200 if request.url.path == "/healthz" else 401)

    async def run(h):
        async with httpx.AsyncClient(transport=httpx.MockTransport(h)) as client:
            return await check_phoenix(client, "http://phoenix:6006")

    rejected = asyncio.run(run(handler))
    assert rejected["status"] == "fail" and rejected["otlp_http"] == 401 and "PHOENIX_ENABLE_AUTH" in rejected["error"]
    assert asyncio.run(run(lambda r: httpx.Response(200)))["status"] == "ok"
