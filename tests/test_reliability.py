"""Streaming, failures and budgets: SSE event contract, retries inside the deadline, retract of a
broken stream, cancellation on disconnect, chat idempotency, degraded retrieval, injected domain
faults, overload and the cost cap. No paid calls: scripted model + injected faults.
"""
import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.agent import execute_turn, start_turn
from app.identity import Caller
from app.llm import LLMError, ScriptedLLM, call, say
from app.main import create_app
from common.identity import Identity
from common.settings import Settings
from tests.test_agent import (SEEDED_TICKETS, TOKENS, budgets, chat, confirm, indexed_stack, propose,  # noqa: F401
                              script, stack, tickets)

ALICE = Identity("alice", "aurora", "user")
H = {"Authorization": f"Bearer {TOKENS['alice']}"}


def llm_cfg(stack, **changes) -> None:
    cfg = stack.app.state.cfg
    stack.app.state.cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(update=changes)})


def stream(stack, message: str, key: str | None = None, conversation_id: str | None = None):
    body = {"message": message} | ({"conversation_id": conversation_id} if conversation_id else {})
    headers = H | ({"Idempotency-Key": key} if key else {})
    events, event = [], None
    with stack.client.stream("POST", "/v1/chat/stream", json=body, headers=headers) as r:
        assert r.status_code == 200, r.read()
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                events.append((event, json.loads(line[6:])))
    return events


def client_text(events) -> str:
    """What a correct client displays: deltas per step, a retract drops what that step showed."""
    steps: dict[int, str] = {}
    order: list[int] = []
    for ev, d in events:
        if ev == "delta":
            if d["step"] not in steps:
                order.append(d["step"])
                steps[d["step"]] = ""
            steps[d["step"]] += d["text"]
        elif ev == "retract":
            steps[d["step"]] = ""
    return "".join(steps[s] for s in order)


def done(events) -> dict:
    assert events[-1][0] == "done"
    return events[-1][1]


def row(stack, request_id: str):
    with stack.db.connect() as c:
        return c.execute(text("SELECT * FROM app.agent_requests WHERE request_id = :r"), {"r": request_id}).mappings().one()


# --- SSE contract -------------------------------------------------------------------

def test_sse_separates_service_events_from_answer_text(stack):
    script(stack, [call(("get_account", {})), say("Ваш тариф — Team.")])
    events = stream(stack, "Какой у нас тариф?")
    names = [e for e, _ in events]
    assert names[0] == "request" and names[-1] == "done"
    first_delta = names.index("delta")
    assert names.index("status") < names.index("tool") < first_delta  # "searching" is not the answer start
    assert all("text" not in d for e, d in events if e in ("status", "tool"))
    result = done(events)
    assert result["state"] == "completed"
    assert client_text(events) == result["answer"] == "Ваш тариф — Team."
    stored = row(stack, result["request_id"])
    assert stored["streamed"] is True and stored["ttft_ms"] is not None


# --- LLM failures and retries -------------------------------------------------------------

def test_rate_limit_is_retried_within_the_deadline(stack):
    llm_cfg(stack, retry_base_delay_s=0.01)
    stack.app.state.faults.arm("llm_rate_limit", 2)
    script(stack, [say("ок")])
    events = stream(stack, "привет")
    retries = [d for e, d in events if e == "status" and d["stage"] == "retrying"]
    assert [r["error"] for r in retries] == ["rate_limit", "rate_limit"]
    assert all(r["delay_s"] >= 0.2 for r in retries)  # Retry-After respected
    result = done(events)
    assert (result["state"], result["usage"]["llm_retries"], result["usage"]["llm_calls"]) == ("completed", 2, 3)


def test_server_errors_exhaust_bounded_retries(stack):
    llm_cfg(stack, retry_base_delay_s=0.01)
    stack.app.state.faults.arm("llm_server_error", 10)
    r = chat(stack, "alice", "привет")
    assert (r["state"], r["reason"], r["usage"]["llm_calls"]) == ("failed", "llm_server", 3)  # 1 + max_retries
    assert "Не удалось получить ответ" in r["answer"]


def test_timeout_is_retried(stack):
    llm_cfg(stack, retry_base_delay_s=0.01)
    stack.app.state.faults.arm("llm_timeout", 1)
    script(stack, [say("ок")])
    r = chat(stack, "alice", "привет")
    assert (r["state"], r["usage"]["llm_retries"]) == ("completed", 1)


def test_a_retry_never_crosses_the_request_deadline(stack):
    budgets(stack, request_deadline_s=1.0)
    llm_cfg(stack, retry_base_delay_s=2.0)
    stack.app.state.faults.arm("llm_server_error", 10)
    started = time.perf_counter()
    r = chat(stack, "alice", "привет")
    assert (r["state"], r["usage"]["llm_retries"]) == ("failed", 0)
    assert time.perf_counter() - started < 1.0


def test_client_errors_are_not_retried(stack):
    def bad_request(msgs, n):
        raise LLMError("client", "400")
    stack.app.state.llm = ScriptedLLM(bad_request)
    r = chat(stack, "alice", "привет")
    assert (r["state"], r["reason"], r["usage"]["llm_calls"]) == ("failed", "llm_client", 1)


def test_broken_stream_is_retracted_not_glued(stack):
    llm_cfg(stack, retry_base_delay_s=0.01)
    stack.app.state.faults.arm("llm_stream_cut", 1)
    text_ = "Лимит Team — 1024 МиБ, файл 1200 МиБ не пройдёт."
    script(stack, [say(text_), say(text_)])
    events = stream(stack, "Можно 1200 МиБ?")
    names = [e for e, _ in events]
    assert names.index("delta") < names.index("retract") < len(names) - 1
    result = done(events)
    assert result["answer"] == text_ and client_text(events) == text_  # no half sentence glued in front


# --- cancellation ---------------------------------------------------------------------

def test_client_disconnect_cancels_the_agent_loop(stack):
    llm = ScriptedLLM([say("очень длинный ответ " * 30), say("второй вызов не должен случиться")],
                      chunk=4, delay_s=0.02)

    async def run():
        deps = stack.app.state.agent_deps(Caller(ALICE, TOKENS["alice"]))
        deps.llm = llm
        turn = await start_turn(deps, ALICE, None, "расскажи подробно")
        seen, first = [], asyncio.Event()

        async def emit(event, data):
            seen.append(event)
            if event == "delta":
                first.set()

        task = asyncio.create_task(execute_turn(turn, emit, streamed=True))
        await first.wait()
        task.cancel()  # what the SSE endpoint does when the client goes away
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.2)  # nothing keeps running in the background
        return turn, seen

    turn, seen = asyncio.run(run())
    assert "done" not in seen and len(llm.requests) == 1
    stored = row(stack, turn.request_id)
    assert (stored["state"], stored["reason"]) == ("cancelled", "client_disconnected")
    with stack.db.connect() as c:  # the partial answer is not dialogue history
        roles = c.execute(text("SELECT role FROM app.messages WHERE request_id = :r"), {"r": turn.request_id}).scalars().all()
    assert roles == ["user"]


# --- chat idempotency -------------------------------------------------------------------

def test_chat_idempotency_key_replays_conflicts_and_retries(stack):
    llm = script(stack, [say("Ответ один раз.")])
    first = stack.client.post("/v1/chat", json={"message": "вопрос"}, headers=H | {"Idempotency-Key": "q-1"}).json()
    again = stack.client.post("/v1/chat", json={"message": "вопрос"}, headers=H | {"Idempotency-Key": "q-1"}).json()
    assert again["replayed"] is True and again["request_id"] == first["request_id"]
    assert again["answer"] == first["answer"] and len(llm.requests) == 1  # no second LLM call
    replay = stream(stack, "вопрос", key="q-1")
    assert replay[0][1]["replayed"] is True and done(replay)["answer"] == "Ответ один раз."
    other = stack.client.post("/v1/chat", json={"message": "другой"}, headers=H | {"Idempotency-Key": "q-1"})
    assert other.status_code == 422 and other.json()["detail"]["code"] == "idempotency_key_reused"


def test_chat_retry_after_cancel_is_a_fresh_attempt_and_running_is_conflict(stack):
    async def cancelled_attempt():
        deps = stack.app.state.agent_deps(Caller(ALICE, TOKENS["alice"]))
        deps.llm = ScriptedLLM([say("начало ответа, которое оборвётся " * 10)], chunk=4, delay_s=0.02)
        turn = await start_turn(deps, ALICE, None, "вопрос", "q-2")
        task = asyncio.create_task(execute_turn(turn, streamed=True))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        running = await start_turn(deps, ALICE, None, "ещё вопрос", "q-3")  # registered, never executed
        return turn, running

    cancelled, _ = asyncio.run(cancelled_attempt())
    script(stack, [say("Новый ответ с нуля.")])
    retry = stack.client.post("/v1/chat", json={"message": "вопрос"}, headers=H | {"Idempotency-Key": "q-2"}).json()
    assert (retry["attempt"], retry["state"], retry["answer"]) == (2, "completed", "Новый ответ с нуля.")
    assert retry["conversation_id"] == str(cancelled.conversation_id)
    busy = stack.client.post("/v1/chat", json={"message": "ещё вопрос"}, headers=H | {"Idempotency-Key": "q-3"})
    assert busy.status_code == 409


# --- tools and retrieval under failures ------------------------------------------------------

def test_domain_read_error_is_retried_then_controlled(stack):
    stack.domain_app.state.faults.arm("tool_http_error", 1)
    script(stack, [call(("get_account", {})), say("Team")])
    assert chat(stack, "alice", "тариф?")["tool_calls"][0]["status"] == "ok"  # one retry was enough
    stack.domain_app.state.faults.arm("tool_http_error", 5)
    script(stack, [call(("get_account", {})), say("Сервис недоступен")])
    r = chat(stack, "alice", "тариф?")
    assert (r["state"], r["tool_calls"][0]["error_code"]) == ("completed", "upstream_error")


def test_lost_write_response_injected_in_the_domain_service(stack):
    p = propose(stack)["proposal"]
    stack.domain_app.state.faults.arm("lost_write_response_once", 1)
    r = confirm(stack, "alice", p, key="create-2")
    assert r.status_code == 201 and r.json()["recovered_after_lost_response"] is True
    assert tickets(stack) == SEEDED_TICKETS + 1

    p2 = propose(stack, payload={"service_id": "auth", "subject": "Вход", "description": "Не входит", "priority": "P2"})
    stack.domain_app.state.faults.arm("lost_write_response_once", 2)
    assert confirm(stack, "alice", p2["proposal"], key="create-5").status_code == 504
    again = confirm(stack, "alice", p2["proposal"], key="create-5")
    assert again.status_code in (200, 201)
    assert tickets(stack) == SEEDED_TICKETS + 2  # still exactly one ticket for this proposal
    with stack.domain_db.connect() as c:  # ids may skip numbers (rolled-back duplicates), the ticket is unique
        created = c.execute(text("SELECT ticket_id FROM domain.tickets WHERE subject = 'Вход'")).scalars().all()
    assert created == [again.json()["ticket"]["ticket_id"]]


def test_vector_store_down_degrades_to_lexical_search(indexed_stack):
    s = indexed_stack
    s.app.state.faults.arm("vector_store_down", -1)
    llm = script(s, [call(("search_knowledge", {"query": "Найди заметку NOTE-731"})), say("Нашёл.")])
    r = chat(s, "alice", "Найди заметку NOTE-731")
    tool_text = next(m["content"] for m in llm.requests[1] if m["role"] == "tool")
    assert "evidence=degraded" in tool_text and 'id="imported_upload_note"' in tool_text
    assert r["tool_calls"][0]["status"] == "ok"
    with s.db.connect() as c:
        assert c.execute(text("SELECT evidence FROM app.retrieval_events WHERE request_id = :r"),
                         {"r": r["request_id"]}).scalar_one() == "degraded"


# --- budgets --------------------------------------------------------------------------

def test_overload_is_refused_with_retry_after(stack):
    budgets(stack, max_concurrency=1, queue_timeout_s=0.2)
    stack.app.state.llm = ScriptedLLM(lambda m, n: say("медленный ответ " * 5), chunk=2, delay_s=0.03)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=stack.app), base_url="http://app") as client:
            return await asyncio.gather(*[client.post("/v1/chat", json={"message": m}, headers=H) for m in ("a", "b")])

    responses = asyncio.run(run())
    assert sorted(r.status_code for r in responses) == [200, 503]
    refused = next(r for r in responses if r.status_code == 503)
    assert refused.headers["retry-after"] == "2" and refused.json()["detail"]["code"] == "overloaded"
    assert stack.app.state.slots.used == 0  # every slot was given back


def test_cost_cap_stops_between_steps(stack):
    budgets(stack, max_cost_usd_per_request=1e-6)
    script(stack, [call(("get_account", {})), say("не дойдём")])
    r = chat(stack, "alice", "тариф?")
    assert (r["state"], r["reason"], r["usage"]["llm_calls"]) == ("limit_reached", "cost_budget", 1)


def test_fault_endpoints_exist_only_when_enabled(stack, monkeypatch):
    assert stack.client.post("/_faults/llm_timeout", params={"count": 2}).json()["armed"] == {"llm_timeout": 2}
    assert stack.client.post("/_faults/nope").status_code == 404
    assert stack.client.delete("/_faults").json()["armed"] == {}
    monkeypatch.setenv("FAULTS_ENABLED", "false")
    assert TestClient(create_app(Settings(), stack.db)).get("/_faults").status_code == 404


def test_real_server_cancels_the_request_when_the_client_disconnects(stack):
    """End to end over a real socket: uvicorn + SSE, the client reads one fragment and hangs up."""
    import socket
    import threading

    import uvicorn

    llm = ScriptedLLM([say("очень длинный ответ " * 60)], chunk=3, delay_s=0.05)
    stack.app.state.llm = llm
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(stack.app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        with httpx.Client(timeout=10) as client:
            with client.stream("POST", f"http://127.0.0.1:{port}/v1/chat/stream", json={"message": "расскажи"},
                               headers=H) as r:
                request_id = r.headers["x-request-id"]
                for line in r.iter_lines():
                    if line == "event: delta":
                        break  # leaving the block closes the connection mid-answer
        state = None
        for _ in range(60):
            state = row(stack, request_id)["state"]
            if state != "running":
                break
            time.sleep(0.1)
        assert state == "cancelled"
        assert len(llm.requests) == 1 and stack.app.state.slots.used == 0
    finally:
        server.should_exit = True
        thread.join(5)
