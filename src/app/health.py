"""Component checks for the app. Required: postgres, vector, domain. Optional: phoenix. LLM: separate."""
import time
from typing import Literal

import httpx
from sqlalchemy import Engine, text

Status = Literal["ok", "fail"]
REQUIRED = ("postgres", "vector", "domain")


def check_postgres(engine: Engine) -> dict[str, dict]:
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
            ext = c.execute(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")).scalar()
    except Exception as exc:  # noqa: BLE001
        err = {"status": "fail", "error": type(exc).__name__}
        return {"postgres": err, "vector": {"status": "fail", "error": "postgres unavailable"}}
    vector = {"status": "ok", "version": ext} if ext else {"status": "fail", "error": "extension missing"}
    return {"postgres": {"status": "ok"}, "vector": vector}


async def check_http(client: httpx.AsyncClient, url: str) -> dict:
    started = time.perf_counter()
    try:
        r = await client.get(url, timeout=3)
        ok = r.status_code < 400
        out: dict = {"status": "ok" if ok else "fail", "http": r.status_code}
    except httpx.HTTPError as exc:
        out = {"status": "fail", "error": type(exc).__name__}
    out["latency_ms"] = round((time.perf_counter() - started) * 1000)
    return out


async def check_phoenix(client: httpx.AsyncClient, base_url: str) -> dict:
    """UI up AND span ingestion accepted (an empty OTLP export): a 401 means traces are being dropped."""
    out = await check_http(client, f"{base_url}/healthz")
    if out["status"] != "ok":
        return out
    try:
        r = await client.post(f"{base_url}/v1/traces", content=b"", timeout=3,
                              headers={"Content-Type": "application/x-protobuf"})
        out["otlp_http"] = r.status_code
        if r.status_code in (401, 403):
            out |= {"status": "fail", "error": "rejects spans (auth enabled): set PHOENIX_ENABLE_AUTH=false"}
    except httpx.HTTPError as exc:
        out |= {"status": "fail", "error": f"otlp {type(exc).__name__}"}
    return out


async def check_llm(client: httpx.AsyncClient, base_url: str, api_key: str) -> dict:
    """GET /key: shows key limits and usage, generates nothing, costs nothing."""
    if not api_key:
        return {"status": "no_key", "latency_ms": 0}
    started = time.perf_counter()
    try:
        r = await client.get(f"{base_url}/key", headers={"Authorization": f"Bearer {api_key}"}, timeout=5)
    except httpx.HTTPError as exc:
        status, extra = "unreachable", {"error": type(exc).__name__}
    else:
        if r.status_code == 200:
            data = r.json().get("data", {})
            status = "ok"
            extra = {k: data.get(k) for k in ("limit", "limit_remaining", "usage") if k in data}
        elif r.status_code in (401, 403):
            status, extra = "unauthorized", {"http": r.status_code}
        else:
            status, extra = "unreachable", {"http": r.status_code}
    return {"status": status, "latency_ms": round((time.perf_counter() - started) * 1000), **extra}


def overall(components: dict[str, dict]) -> str:
    if any(components[name]["status"] != "ok" for name in REQUIRED):
        return "fail"
    return "ok" if all(c["status"] == "ok" for c in components.values()) else "degraded"
