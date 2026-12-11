"""Tiny HTTP client of the agent API for the host (standard library only, like a real client).

Tokens come from .env (NIMBUS_TOKEN_<USER>); the API derives user, tenant and role from them.
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_URL = os.environ.get("APP_URL", "http://127.0.0.1:8000")
DOMAIN_URL = os.environ.get("DOMAIN_URL", "http://127.0.0.1:8001")
APP_FAULTS = {"llm_rate_limit", "llm_server_error", "llm_timeout", "llm_stream_cut", "vector_store_down",
              "memory_index_lag"}
DOMAIN_FAULTS = {"tool_http_error", "lost_write_response_once"}


def token(user: str) -> str:
    key = f"NIMBUS_TOKEN_{user.upper()}"
    if os.environ.get(key):
        return os.environ[key]
    for line in (ROOT / ".env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == key and value.strip():
            return value.strip()
    raise SystemExit(f"{key} not found in .env (known users: alice, anton, olga, boris)")


def request(method: str, path: str, user: str, body: dict | None = None, headers: dict | None = None,
            timeout: float = 120) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(APP_URL + path, data=data, method=method, headers={
        "Authorization": f"Bearer {token(user)}", "Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {"detail": "non-JSON error body"}
    except urllib.error.URLError as e:
        raise SystemExit(f"cannot reach {APP_URL}: {e.reason}. Is the stack up (`make up`)?") from None


def chat(user: str, message: str, conversation_id: str | None) -> tuple[int, dict]:
    body = {"message": message} | ({"conversation_id": conversation_id} if conversation_id else {})
    return request("POST", "/v1/chat", user, body)


def confirm(user: str, proposal: dict, key: str) -> tuple[int, dict]:
    return request("POST", f"/v1/proposals/{proposal['proposal_id']}/confirm", user,
                   {"content_sha256": proposal["content_sha256"]}, {"Idempotency-Key": key})


def remember(user: str, key: str, value: str) -> tuple[int, dict]:
    return request("PUT", f"/v1/memories/{key}", user, {"value": value})


def forget(user: str, key: str) -> tuple[int, dict]:
    return request("DELETE", f"/v1/memories/{key}", user)


def stream_chat(user: str, message: str, conversation_id: str | None, key: str | None):
    """Yield (event, data) from POST /v1/chat/stream. Closing the generator closes the connection."""
    body = {"message": message} | ({"conversation_id": conversation_id} if conversation_id else {})
    headers = {"Authorization": f"Bearer {token(user)}", "Content-Type": "application/json",
               "Accept": "text/event-stream"} | ({"Idempotency-Key": key} if key else {})
    req = urllib.request.Request(APP_URL + "/v1/chat/stream", data=json.dumps(body).encode(), method="POST",
                                 headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read() or b"{}").get("detail")
        except ValueError:
            detail = None
        yield "http_error", {"status": e.code, "detail": detail}
        return
    except urllib.error.URLError as e:
        raise SystemExit(f"cannot reach {APP_URL}: {e.reason}. Is the stack up (`make up`)?") from None
    event = None
    with resp:
        for raw in resp:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                yield event, json.loads(line[6:])


def fault(action: str, name: str | None = None, count: int = 1) -> tuple[int, dict]:
    """Arm / reset / show injected faults (the stack must run with FAULTS_ENABLED=true)."""
    results = {}
    targets = [(APP_URL, n) for n in [name] if n in APP_FAULTS] + [(DOMAIN_URL, n) for n in [name] if n in DOMAIN_FAULTS]
    if action == "arm" and not targets:
        raise SystemExit(f"unknown fault {name!r}. app: {sorted(APP_FAULTS)}; domain: {sorted(DOMAIN_FAULTS)}")
    urls = [u for u, _ in targets] if action == "arm" else [APP_URL, DOMAIN_URL]
    for url in urls:
        path = f"/_faults/{name}?count={count}" if action == "arm" else "/_faults"
        method = {"arm": "POST", "reset": "DELETE", "show": "GET"}[action]
        try:
            with urllib.request.urlopen(urllib.request.Request(url + path, method=method), timeout=5) as r:
                results[url] = json.loads(r.read())["armed"]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, {"detail": "fault injection is off: set FAULTS_ENABLED=true in .env, then `make up`"}
            raise
    return 200, results


def show_turn(r: dict, print_answer: bool = True) -> None:
    if print_answer:
        for c in r.get("tool_calls", []):
            mark = "ok" if c["status"] == "ok" else f"ERROR {c['error_code']}"
            print(f"  [tool] {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)}) -> {mark}  {c['latency_ms']} ms")
        print(f"\n{r['answer']}\n")
    mem = r.get("context", {}).get("memory", {})
    if mem.get("used"):
        print("  memory used:", ", ".join(f"{m['key']} v{m['version']}" + (" (index stale)" if m["index_stale"] else "")
                                       for m in mem["used"]))
    if r.get("sources"):
        print("  sources:", ", ".join(f"{s['document_id']} v{s['version']}" + (" (untrusted)" if s["trust"] != "reference" else "")
                                    for s in r["sources"]))
    if r.get("invalid_citations"):
        print("  WARNING citations not retrieved in this request:", ", ".join(r["invalid_citations"]))
    p = r.get("proposal")
    if p:
        t = p["ticket"]
        print(f"  [proposal {p['proposal_id'][:8]}] {t['service_id']} {t['priority']}: {t['subject']} — {t['description']}")
        print("  -> not created yet; type /confirm to create it")
    u = r["usage"]
    cost = u["cost_usd_reported"] if u["cost_usd_reported"] is not None else u["cost_usd_estimated"]
    print(f"  state={r['state']}{' (' + r['reason'] + ')' if r['reason'] else ''} steps={r['steps']} "
          f"llm_calls={u['llm_calls']} tokens={u['prompt_tokens']}+{u['completion_tokens']} "
          f"cost=${cost:.6f}{'' if u['cost_usd_reported'] is not None else ' (estimate)'} request={r['request_id']}"
          + (f" ttft={u['ttft_ms']}ms" if u.get("ttft_ms") else "") + (f" retries={u['llm_retries']}" if u.get("llm_retries") else "")
          + (f" attempt={r['attempt']}" if r.get("attempt", 1) > 1 else "") + (" REPLAYED" if r.get("replayed") else ""))
