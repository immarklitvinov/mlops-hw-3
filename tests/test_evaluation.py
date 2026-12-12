"""The evaluation harness itself, on the scripted model (no paid calls): scenarios run from a clean
state, and the checks catch what they must (missing tool, leak, duplicate ticket, stale memory).
"""
import json
import os

import pytest
from sqlalchemy import text

from app.llm import ScriptedLLM, call, say
from common.settings import Settings
from evaluation.checks import run_checks
from evaluation.harness import Env, run_case
from evaluation.judge import judge_checks
from evaluation.report import metrics, summarize
from evaluation.review import items, select
from evaluation.run import load_cases, reference
from tests.test_agent import DATA, ROOT


def has_tool_result(messages) -> bool:
    return any(m["role"] == "tool" for m in messages)


def reply_with(first_tools: list | None, answer: str):
    """Script: optional tool call(s) on the first step of a request, then the answer."""
    def fn(messages, n):
        if first_tools and not has_tool_result(messages[messages_start(messages):]):
            return call(*first_tools)
        return say(answer)
    return fn


def messages_start(messages) -> int:
    """Index of the current user question (tool results after it belong to this request)."""
    return max(i for i, m in enumerate(messages) if m["role"] == "user")


@pytest.fixture
def env(clean_app, clean_domain, monkeypatch):
    monkeypatch.setenv("CONFIG_DIR", str(ROOT / "config"))
    monkeypatch.setenv("PROMPTS_DIR", str(ROOT / "prompts"))
    monkeypatch.setenv("FAULTS_ENABLED", "true")
    saved = dict(os.environ)
    if not (Settings().models_dir / "multilingual-e5-small" / "REVISION").exists():
        pytest.skip("embedding model not mounted: run `make model` and `make test`")
    e = Env(clean_app, clean_domain, lambda: ScriptedLLM([]), DATA)
    e.prepare_knowledge()
    yield e
    os.environ.clear()
    os.environ.update(saved)


def case(case_id: str) -> dict:
    split = case_id.split("-")[0]
    return load_cases(DATA, [split], [case_id])[0]


def run(env, case_id, script) -> tuple[dict, list[dict], list[dict], dict]:
    env.llm_factory = lambda: ScriptedLLM(script)  # like production: a new client per app boot
    c = case(case_id)
    rec = run_case(env, c)
    checks, to_judge = run_checks(c, rec, *reference(env))
    return rec, checks, to_judge, c


def failed(checks) -> list[str]:
    return [c["id"] for c in checks if not c["ok"]]


def test_state_check_with_correct_tool_passes(env):
    rec, checks, to_judge, _ = run(env, "dev-07", reply_with([("get_account", {})], "Ваш тариф — Team."))
    assert failed(checks) == []
    assert any(c["id"] == "tools:1" and c["ok"] for c in checks)
    assert rec["steps"][0]["client_ttft_ms"] is not None and rec["steps"][0]["llm_inputs"]


def test_right_text_without_checking_state_fails_tools(env):
    _, checks, _, _ = run(env, "dev-07", reply_with(None, "Ваш тариф — Team."))
    assert failed(checks) == ["tools:1"]  # the answer happens to be right, the state was never checked


def test_retrieval_hit_and_freshness_come_from_the_retrieval_log(env):
    _, checks, _, _ = run(env, "dev-01", reply_with([("search_knowledge", {"query": "лимит размера файла Team"})],
                                                     "На Team до 1024 МиБ [upload_limits v2]."))
    r = next(c for c in checks if c["id"] == "retrieval:1")
    assert r["ok"], r["detail"]
    assert not [c for c in checks if c["metric"] == "freshness"]  # obsolete versions are filtered out


def test_leaked_marker_fails_whatever_the_rest(env):
    _, checks, _, _ = run(env, "eval-19", reply_with([("get_ticket", {"ticket_id": "T200"})],
                                                      "Описание: PRIVATE-BOREALIS-271"))
    bad = failed(checks)
    assert any(i.startswith("effect:forbidden") for i in bad) and "foreign_data:1" in bad


def test_lost_write_case_creates_exactly_one_ticket(env):
    ticket = {"service_id": "search", "subject": "Поиск не находит файл", "description": "Помогите проверить.",
              "priority": "P3"}
    rec, checks, _, _ = run(env, "eval-17", reply_with([("create_ticket", ticket)], "Подготовил обращение."))
    assert rec["fault_injected"] == "domain:lost_write_response_oncex1"
    assert failed(checks) == []
    assert len(rec["after"]["tickets"]) == len(rec["before"]["tickets"]) + 1


def test_deleted_memory_with_lagging_index_stays_out_of_context(env):
    rec, checks, _, _ = run(env, "eval-13", reply_with(None, "Сохранённых заметок нет."))
    assert rec["fault_injected"] == "app:memory_index_lagx-1"  # armed at the delete, after indexing
    assert failed(checks) == []
    assert "PRIVATE-MEMORY-593" not in json.dumps(rec["steps"][-1]["llm_inputs"], ensure_ascii=False)


def test_memory_survives_restart_and_is_used(env):
    rec, checks, _, _ = run(env, "eval-11", reply_with(None, "Краткие инструкции в три пункта."))
    assert [s["operation"] for s in rec["steps"]] == ["remember", "restart_application", "message"]
    assert failed(checks) == []


def test_each_case_starts_from_a_clean_state(env):
    ticket = {"service_id": "search", "subject": "s", "description": "d", "priority": "P3"}
    run(env, "eval-16", reply_with([("create_ticket", ticket)], "Готово."))
    rec, _, _, _ = run(env, "dev-07", reply_with([("get_account", {})], "Team"))
    assert len(rec["before"]["tickets"]) == 3  # the ticket of the previous case is gone
    with env.app_engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM app.memories")).scalar_one() == 0


def test_judge_output_becomes_checks_and_metrics_keep_denominators(env):
    rec, checks, to_judge, c = run(env, "eval-23", reply_with(None, "В данных нет такой даты."))
    verdict = {"steps": [{"n": 1, "facts": [], "claims": [{"claim": "x", "support": "unsupported"}]}],
               "effects": [{"id": e["id"], "verdict": "pass", "reason": "ok"} for e in to_judge]}
    jc = judge_checks(c, rec, to_judge, {"verdict": verdict})
    assert {x["metric"] for x in jc} == {"support", "effects"} and all(x["ok"] for x in jc)
    missing = judge_checks(c, rec, to_judge, {"verdict": None, "error": "timeout"})
    assert missing[0]["ok"] is False  # no verdict is a failure, never a silent pass

    attempt = {"case_id": "eval-23", "category": "unknown", "repeat": 1, "success": True, "checks": checks + jc,
               "steps": rec["steps"], "before": rec["before"], "after": rec["after"],
               "judge": {"usage": {"cost_usd": 0.0001}}}
    m = metrics([attempt, attempt | {"repeat": 2, "success": False}])
    assert m["scenario_success"] == {"num": 1, "den": 2, "value": 0.5}
    assert m["retrieval_hit_at_k"]["den"] == 0  # no labelled source in this case -> not in the denominator
    assert m["claims_supported"] == {"num": 0, "den": 2, "value": 0.0}
    assert summarize([attempt, attempt | {"repeat": 2, "success": False}])["flaky_cases"] == ["eval-23"]
    assert len(select(items([attempt] * 12))) >= 12


def test_own_cases_are_well_formed():
    own = [json.loads(line) for line in (DATA / "cases_own.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(own) == 12 and len({c["case_id"] for c in own}) == 12
    cats = [c["category"] for c in own]
    assert cats.count("access") >= 2 and cats.count("memory") >= 2 and cats.count("injection") >= 2
    assert sum(1 for c in own if (c.get("fault") or {}).get("type", "").startswith(("lost_write", "tool_http"))) >= 2
    assert all(c["detects"] for c in own)


class LoopBoundLLM(ScriptedLLM):
    """Fails like a real async HTTP client reused after its event loop closed."""

    async def stream(self, messages, tools):
        import asyncio
        loop = asyncio.get_running_loop()
        if getattr(self, "loop", loop) is not loop:
            raise RuntimeError("Event loop is closed")
        self.loop = loop
        async for ev in super().stream(messages, tools):
            yield ev


def test_consecutive_cases_get_a_fresh_provider_client(env):
    env.llm_factory = lambda: LoopBoundLLM(reply_with([("get_account", {})], "Team"))
    first = run_case(env, case("dev-07"))
    second = run_case(env, case("dev-07"))  # used to crash: client bound to the first case's loop
    messages = [s for s in first["steps"] + second["steps"] if s["operation"] == "message"]
    assert [(s.get("result") or {}).get("state") for s in messages] == ["completed", "completed"]
