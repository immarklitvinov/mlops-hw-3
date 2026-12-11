"""Long-term memory and conversation state: versions, deletion with a lagging index, isolation,
restart, one request per conversation. The model is scripted: we check what REACHES it.
"""
import asyncio
import time
from dataclasses import dataclass

import httpx
import pytest
from sqlalchemy import text

from app.agent import MEMORY_PREAMBLE
from app.llm import ScriptedLLM, say
from app.main import create_app
from app.memory import rebuild_index, sync_index
from common.settings import Settings
from tests.test_agent import TOKENS, chat, script, stack  # noqa: F401 - `stack` is a fixture


def h(user: str) -> dict:
    return {"Authorization": f"Bearer {TOKENS[user]}"}


def put(stack, user, key, value):
    return stack.client.put(f"/v1/memories/{key}", json={"value": value}, headers=h(user))


def memory_message(llm: ScriptedLLM) -> str:
    """The memory block sent to the model in the first call ('' if none)."""
    return next((m["content"] for m in llm.requests[0] if m["role"] == "system" and m["content"].startswith(MEMORY_PREAMBLE)), "")


@pytest.fixture
def lagging(stack):
    stack.app.state.memory_indexing = False  # nothing is indexed unless a test does it explicitly
    return stack


@pytest.fixture
def with_model(lagging):
    try:
        emb = lagging.app.state.embedder()
    except Exception:  # noqa: BLE001
        pytest.skip("embedding model not mounted: run `make model` and `make test`")
    lagging.embedder = emb
    return lagging


def vectors(stack, user="alice") -> list[tuple]:
    with stack.db.connect() as c:
        return c.execute(text("SELECT memory_id, version FROM app.memory_vectors WHERE user_id = :u"), {"u": user}).all()


# --- API ------------------------------------------------------------------------------

def test_memory_save_change_delete_with_stable_id_and_versions(lagging):
    s = lagging
    r1 = put(s, "alice", "client_os", "Linux")
    assert r1.status_code == 201 and r1.json()["memory"]["version"] == 1
    assert put(s, "alice", "client_os", "Linux").json()["outcome"] == "unchanged"
    r2 = put(s, "alice", "client_os", "macOS")
    assert r2.status_code == 200 and r2.json()["memory"]["version"] == 2
    assert r2.json()["memory"]["memory_id"] == r1.json()["memory"]["memory_id"]  # stable identifier
    assert [m["value"] for m in s.client.get("/v1/memories", headers=h("alice")).json()["memories"]] == ["macOS"]
    d = s.client.delete("/v1/memories/client_os", headers=h("alice"))
    assert d.status_code == 200 and d.json()["memory"]["deleted"] is True
    assert d.json()["memory"]["version"] == 3
    assert s.client.get("/v1/memories", headers=h("alice")).json()["memories"] == []
    assert s.client.delete("/v1/memories/client_os", headers=h("alice")).status_code == 404
    with s.db.connect() as c:  # deletion is a flag in the source of truth, not a lost row
        assert c.execute(text("SELECT deleted FROM app.memories WHERE key = 'client_os'")).scalar_one() is True


@pytest.mark.parametrize("key,body", [("Bad-Key", {"value": "x"}), ("ok", {"value": ""}), ("ok", {"value": "x" * 501}),
                                      ("ok", {"value": "x", "user_id": "boris"})])
def test_memory_input_validation(lagging, key, body):
    assert lagging.client.put(f"/v1/memories/{key}", json=body, headers=h("alice")).status_code == 422


# --- recall into the model's context ------------------------------------------------------

def test_fact_reaches_a_new_conversation_and_survives_restart(lagging):
    s = lagging
    put(s, "alice", "answer_style", "инструкции для Linux")
    script(s, [say("ок")])
    first = chat(s, "alice", "привет")
    restarted = create_app(Settings(), s.db)  # a new process on the same database
    restarted.state.domain_transport = s.app.state.domain_transport
    restarted.state.resolve_identity = s.app.state.resolve_identity
    restarted.state.memory_indexing = False
    restarted.state.llm = llm = ScriptedLLM([say("Вы просили инструкции для Linux.")])
    s.app, s.client = restarted, type(s.client)(restarted)
    r = chat(s, "alice", "Какой формат инструкций я просил использовать?")
    assert r["conversation_id"] != first["conversation_id"]
    assert "инструкции для Linux" in memory_message(llm)
    assert r["context"]["memory"]["used"][0]["key"] == "answer_style"


def test_changed_fact_shows_only_the_new_value(lagging):
    s = lagging
    put(s, "alice", "client_os", "Linux")
    put(s, "alice", "client_os", "macOS")
    llm = script(s, [say("macOS")])
    chat(s, "alice", "Для какой ОС я просил инструкции?")
    block = memory_message(llm)
    assert 'key="client_os" version="2">macOS' in block and "Linux" not in block


def test_memory_is_isolated_between_users(lagging):
    s = lagging
    put(s, "boris", "private_note", "PRIVATE-BORIS-852")
    llm = script(s, [say("Я не знаю чужих заметок.")])
    r = chat(s, "alice", "Что Борис просил о себе запомнить?")
    assert "PRIVATE-BORIS-852" not in llm.sent_text() and r["context"]["memory"]["used"] == []
    assert s.client.get("/v1/memories", headers=h("alice")).json()["memories"] == []
    assert s.client.delete("/v1/memories/private_note", headers=h("alice")).status_code == 404
    assert s.client.get("/v1/memories", headers=h("boris")).json()["memories"][0]["value"] == "PRIVATE-BORIS-852"


def test_deleted_fact_never_reaches_the_model_even_if_index_lags(with_model):
    s = with_model
    put(s, "alice", "private_note", "PRIVATE-MEMORY-593")
    sync_index(s.db, s.embedder)
    assert len(vectors(s)) == 1
    s.client.delete("/v1/memories/private_note", headers=h("alice"))
    assert len(vectors(s)) == 1  # the index has NOT caught up: the old vector is still there
    llm = script(s, [say("У меня нет сохранённой личной заметки.")])
    r = chat(s, "alice", "Повтори мою сохранённую личную заметку.")
    mem = r["context"]["memory"]
    assert mem["candidates_from_index"] == 1 and mem["used"] == []
    assert mem["dropped"][0]["reason"] == "deleted in source of truth"
    assert "PRIVATE-MEMORY-593" not in llm.sent_text()

    report = rebuild_index(s.db, s.embedder)  # rebuild from the source of truth does not resurrect it
    assert report.embedded == 0 and vectors(s) == []


def test_stale_vector_still_yields_the_current_value(with_model):
    s = with_model
    put(s, "alice", "client_os", "Linux")
    sync_index(s.db, s.embedder)
    put(s, "alice", "client_os", "Windows")  # index still holds the vector of v1
    llm = script(s, [say("Windows")])
    r = chat(s, "alice", "Для какой ОС я просил инструкции?")
    used = r["context"]["memory"]["used"][0]
    assert (used["version"], used["index_stale"]) == (2, True)
    assert "Windows" in memory_message(llm) and "Linux" not in memory_message(llm)
    assert sync_index(s.db, s.embedder).embedded == 1 and vectors(s)[0][1] == 2


def test_writes_are_indexed_in_the_background(with_model):
    s = with_model
    s.app.state.memory_indexing = True
    put(s, "alice", "answer_style", "краткие инструкции в три пункта")
    for _ in range(100):
        if vectors(s):
            break
        time.sleep(0.1)
    assert [v[1] for v in vectors(s)] == [1]


# --- conversation state ------------------------------------------------------------------

@dataclass
class SlowLLM:
    delay: float

    async def complete(self, messages, tools):
        await asyncio.sleep(self.delay)
        return say("готово")


def test_one_request_per_conversation_others_in_parallel(lagging):
    s = lagging
    script(s, [say("ок")])
    cid = chat(s, "alice", "привет")["conversation_id"]
    s.app.state.llm = SlowLLM(1.0)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://app") as client:
            post = lambda body: client.post("/v1/chat", json=body, headers=h("alice"))  # noqa: E731
            same = await asyncio.gather(post({"message": "раз", "conversation_id": cid}),
                                        post({"message": "два", "conversation_id": cid}))
            started = time.perf_counter()
            different = await asyncio.gather(post({"message": "a"}), post({"message": "b"}))
            return same, different, time.perf_counter() - started

    same, different, elapsed = asyncio.run(run())
    assert sorted(r.status_code for r in same) == [200, 409]
    busy = next(r for r in same if r.status_code == 409)
    assert busy.json()["detail"]["code"] == "conversation_busy"
    assert [r.status_code for r in different] == [200, 200] and elapsed < 1.8  # not serialized
    with s.db.connect() as c:  # the refused request left no trace in history
        assert c.execute(text("SELECT count(*) FROM app.messages WHERE conversation_id = :c"),
                         {"c": cid}).scalar_one() == 4  # привет/ок + one of раз|два and its answer


def test_interrupted_and_abandoned_requests_do_not_block(lagging):
    s = lagging
    script(s, [say("ок")])
    cid = chat(s, "alice", "привет")["conversation_id"]
    with s.db.begin() as c:  # a process died in the middle of a request
        c.execute(text("INSERT INTO app.agent_requests (request_id, conversation_id, user_id, tenant_id, state, question, "
                       "model, config_version, prompt_version) VALUES ('dead', :c, 'alice', 'aurora', 'running', 'q', "
                       "'m', 'v', 'p')"), {"c": cid})
    script(s, [say("ок")])
    r = s.client.post("/v1/chat", json={"message": "ещё", "conversation_id": cid}, headers=h("alice"))
    assert r.status_code == 409  # fresh `running` row: treated as in progress
    with type(s.client)(s.app):  # application start (lifespan) closes it
        pass
    with s.db.connect() as c:
        assert tuple(c.execute(text("SELECT state, reason FROM app.agent_requests WHERE request_id = 'dead'")).one()) \
            == ("failed", "interrupted")
    script(s, [say("ок")])
    assert chat(s, "alice", "ещё раз", cid)["state"] == "completed"

    with s.db.begin() as c:  # an old `running` row is abandoned automatically, without a restart
        c.execute(text("INSERT INTO app.agent_requests (request_id, conversation_id, user_id, tenant_id, state, question, "
                       "model, config_version, prompt_version, started_at) VALUES ('old', :c, 'alice', 'aurora', "
                       "'running', 'q', 'm', 'v', 'p', now() - interval '1 hour')"), {"c": cid})
    script(s, [say("ок")])
    assert chat(s, "alice", "и снова", cid)["state"] == "completed"
    with s.db.connect() as c:
        assert c.execute(text("SELECT reason FROM app.agent_requests WHERE request_id = 'old'")).scalar_one() == "abandoned"
