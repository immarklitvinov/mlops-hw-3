"""Tracing and measurements: one trace id per user request linking every stage, complete LLM
span attributes, no secrets in traces, TTFT boundaries, and the metrics report. No paid calls.
"""
import asyncio
import json

import pytest

from app.agent import execute_turn, start_turn
from app.identity import Caller
from app.llm import ScriptedLLM, call, say
from app.metrics import compute, render
from app.redact import Redactor
from app.trace_view import load, tree
from tests.test_agent import TOKENS, budgets, chat, indexed_stack, script, stack  # noqa: F401
from tests.test_reliability import ALICE, done, llm_cfg, stream


def attrs(span: dict) -> dict:
    return span["attributes"] if isinstance(span["attributes"], dict) else json.loads(span["attributes"])


def named(spans: list[dict], name: str) -> list[dict]:
    return [s for s in spans if s["name"] == name]


def test_one_trace_links_every_stage_of_a_request(stack):
    script(stack, [call(("get_account", {})), say("Ваш тариф — Team.")])
    events = stream(stack, "Какой у нас тариф?")
    rid = events[0][1]["request_id"]
    spans = load(stack.db, rid)
    names = [s["name"] for s in spans]
    assert {s["trace_id"] for s in spans} == {rid}  # trace id IS the request id
    for stage in ("agent.request", "request.register", "history.load", "memory.recall", "context.build",
                  "llm.call", "tool.get_account", "domain GET", "result.commit", "answer.stream"):
        assert stage in names, stage
    assert names.count("llm.call") == 2
    root = named(spans, "agent.request")[0]
    ids = {s["span_id"] for s in spans}
    assert root["parent_span_id"] is None
    assert all(s["parent_span_id"] in ids for s in spans if s is not root)  # one tree, nothing detached
    tool = named(spans, "tool.get_account")[0]
    assert named(spans, "domain GET")[0]["parent_span_id"] == tool["span_id"]

    a = attrs(root)
    assert (a["nimbus.state"], a["openinference.span.kind"]) == ("completed", "AGENT")
    assert a["nimbus.ttft_ms"] > 0 and json.loads(a["nimbus.timings_ms"])["llm"] >= 0
    assert a["user.id"].startswith("u_") and "alice" not in json.dumps(a)  # pseudonymous user


def test_llm_span_has_model_prompt_params_tokens_status_and_cost(stack):
    script(stack, [say("Ответ.")])
    rid = chat(stack, "alice", "Сколько дней хранится корзина на Team?")["request_id"]
    a = attrs(named(load(stack.db, rid), "llm.call")[0])
    cfg = stack.app.state.cfg
    assert a["openinference.span.kind"] == "LLM" and a["llm.model_name"] == cfg.llm.model
    assert a["nimbus.llm.model_returned"] == "scripted"
    assert a["nimbus.prompt_version"] == cfg.prompts.system_version
    params = json.loads(a["llm.invocation_parameters"])
    assert params["temperature"] == cfg.llm.temperature and params["max_tokens"] == cfg.llm.max_output_tokens
    assert (a["llm.token_count.prompt"], a["llm.token_count.completion"], a["llm.token_count.total"]) == (100, 20, 120)
    assert (a["nimbus.llm.status"], a["nimbus.llm.attempt"], a["nimbus.llm.is_retry"]) == ("ok", 0, False)
    assert a["nimbus.llm.latency_ms"] >= 0 and a["nimbus.llm.first_text_ms"] is not None
    # no provider cost from the stub -> the estimate is marked, with the reason and the price source
    assert a["nimbus.cost.source"] == "local_estimate" and "no usage.cost" in a["nimbus.cost.unavailable_reason"]
    assert a["nimbus.cost.usd_estimated"] == pytest.approx(100 * 0.10 / 1e6 + 20 * 0.50 / 1e6)
    assert a["nimbus.price.currency"] == "USD" and a["nimbus.price.source"] == cfg.llm.price_source
    # a readable, de-identified context snapshot (not just a hash); system prompt by version
    assert a["llm.input_messages.0.message.content"].startswith("[system prompt ")
    last = max(int(k.split(".")[2]) for k in a if k.startswith("llm.input_messages."))
    assert a[f"llm.input_messages.{last}.message.content"] == "Сколько дней хранится корзина на Team?"
    assert a["llm.output_messages.0.message.content"] == "Ответ."


def test_retry_shows_as_separate_attempts_with_the_decision(stack):
    llm_cfg(stack, retry_base_delay_s=0.01)
    stack.app.state.faults.arm("llm_rate_limit", 1)
    script(stack, [say("ок")])
    rid = chat(stack, "alice", "привет")["request_id"]
    calls = [attrs(s) | {"_status": s["status"]} for s in named(load(stack.db, rid), "llm.call")]
    assert [c["nimbus.llm.attempt"] for c in calls] == [0, 1]
    first, second = calls
    assert (first["_status"], first["nimbus.llm.error_kind"]) == ("ERROR", "rate_limit")
    assert first["nimbus.llm.decision"].startswith("retry_in_") and first["nimbus.llm.retry_after_s"] == 0.2
    assert "no usage" in first["nimbus.cost.unavailable_reason"]
    assert (second["_status"], second["nimbus.llm.is_retry"]) == ("UNSET", True)


def test_traces_keep_a_readable_context_without_secrets(stack):
    script(stack, [call(("get_account", {})), say("Напишу на ivan.petrov@example.com.")])
    key = "sk-or-v1-" + "a" * 48
    msg = f"Мой email ivan.petrov@example.com, телефон +7 915 123-45-67, ключ {key}. Какой тариф?"
    r = chat(stack, "alice", msg)
    dump = json.dumps(load(stack.db, r["request_id"]), ensure_ascii=False)
    for secret in (TOKENS["alice"], key, "ivan.petrov@example.com", "915 123-45-67"):
        assert secret not in dump
    assert "<email>" in dump and "<phone>" in dump and "<api-key>" in dump
    assert "Какой тариф?" in dump  # the question itself stays readable
    with stack.db.connect() as c:  # the real answer in app tables is untouched: masking is for traces only
        from sqlalchemy import text
        assert "ivan.petrov@example.com" in c.execute(text("SELECT answer FROM app.agent_requests WHERE request_id = :r"),
                                                      {"r": r["request_id"]}).scalar_one()


def test_redactor_keeps_business_identifiers():
    r = Redactor(["opaque-token-xyz"])
    out = r("T101 NOTE-731 429 Retry-After: 9 2026-12-11 opaque-token-xyz Bearer abcdefghijkl")
    assert out == "T101 NOTE-731 429 Retry-After: 9 2026-12-11 <secret> Bearer <token>"


def test_ttft_counts_from_acceptance_and_only_model_text(stack):
    stack.app.state.llm = ScriptedLLM([say("Готовый ответ.")], delay_s=0.05)
    u = done(stream(stack, "вопрос"))["usage"]
    assert 50 <= u["ttft_ms"] <= u["duration_ms"]  # the first fragment waited 50 ms in the "provider"
    t = u["timings_ms"]
    assert t["llm"] >= 50 and t["own"] >= -1 and set(t) >= {"queue_wait", "memory", "tools", "llm_retry_wait"}
    assert u["llm_ttft_ms"][0] >= 50  # per-call first text, measured from sending the call

    llm_cfg(stack, retry_base_delay_s=0.01)
    stack.app.state.faults.arm("llm_server_error", 10)
    events = stream(stack, "ещё вопрос")
    assert any(e == "delta" for e, _ in events)  # the user did get the error note as text...
    assert done(events)["usage"]["ttft_ms"] is None  # ...but that is not a model token: no TTFT


def test_retrieval_span_lists_documents(indexed_stack):
    s = indexed_stack
    script(s, [call(("search_knowledge", {"query": "Найди заметку NOTE-731"})), say("Нашёл.")])
    rid = chat(s, "alice", "Найди заметку NOTE-731")["request_id"]
    spans = load(s.db, rid)
    search = named(spans, "retrieval.search")[0]
    assert search["parent_span_id"] == named(spans, "tool.search_knowledge")[0]["span_id"]
    a = attrs(search)
    assert a["openinference.span.kind"] == "RETRIEVER" and a["nimbus.retrieval.evidence"] == "ok"
    assert any(v.startswith("imported_upload_note v") for k, v in a.items() if k.endswith(".document.id"))


def test_metrics_report_shares_tokens_costs_and_ttft_boundaries(stack):
    llm_cfg(stack, retry_base_delay_s=0.01)
    script(stack, [say("один")])
    chat(stack, "alice", "a")                                                    # completed, not streamed
    script(stack, [say("два")])
    stream(stack, "b")                                                           # completed, streamed
    stack.app.state.faults.arm("llm_server_error", 10)
    chat(stack, "alice", "c")                                                    # failed (3 calls)
    stack.app.state.faults.reset()
    budgets(stack, max_cost_usd_per_request=1e-6)
    script(stack, [call(("get_account", {})), say("x")])
    chat(stack, "alice", "d")                                                    # limit_reached

    async def cancelled():                                                       # cancelled, streamed
        deps = stack.app.state.agent_deps(Caller(ALICE, TOKENS["alice"]))
        deps.llm = ScriptedLLM([say("долгий ответ " * 20)], chunk=4, delay_s=0.02)
        turn = await start_turn(deps, ALICE, None, "e")
        task = asyncio.create_task(execute_turn(turn, streamed=True))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(cancelled())

    m = compute(stack.db)
    o = m["outcomes"]
    assert o["by_state"] == {"completed": 2, "failed": 1, "limit_reached": 1, "cancelled": 1}
    assert o["share"]["failed"] == 0.2 and o["reasons"]["limit_reached"] == {"cost_budget": 1}
    assert o["requests_with_llm_retry_share"] == 0.2 and o["llm_retries_total"] == 2
    ttft = m["latency_ms"]["ttft_user"]
    assert (ttft["n"], ttft["streamed_requests"], ttft["non_streamed_requests"]) == (2, 2, 3)
    assert m["per_request"]["llm_calls"]["n"] == 5
    assert m["latency_ms"]["llm_call"]["by_status"]["error"] == 3
    assert m["latency_ms"]["tools"]["get_account"]["n"] == 1
    c = m["cost_usd"]
    assert c["requests_with_reported_cost"] == 0 and c["per_request"]["total"] > 0
    assert c["per_successful_scenario"]["n"] == 2
    assert "TTFT to user" in render(m)


def test_trace_tree_is_readable(stack):
    llm_cfg(stack, retry_base_delay_s=0.01)
    stack.app.state.faults.arm("llm_server_error", 10)
    rid = chat(stack, "alice", "привет")["request_id"]
    out = tree(load(stack.db, rid))
    assert out.splitlines()[0] == f"trace {rid}"
    assert "agent.request ERROR(failed: llm_server)" in out and out.count("llm.call ERROR") == 3
    assert "decision=give_up:retries_exhausted" in out
