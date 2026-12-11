"""Index and search against nimbus_test with the real local model (no network, no LLM).

Skipped when the model directory is not mounted (e.g. plain `uv run pytest` on the host).
"""
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.main import create_app
from app.rag.embedder import get_embedder
from app.rag.indexer import build_index
from app.rag.search import search
from common.config import load_config
from common.identity import Identity
from common.settings import Settings
from scripts.seed import DocumentChanged, seed_app

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CFG, _ = load_config("baseline", ROOT / "config")
RCFG = CFG.retrieval
ALICE = Identity("alice", "aurora", "user")
ANTON = Identity("anton", "aurora", "user")
OLGA = Identity("olga", "aurora", "operator")
BORIS = Identity("boris", "borealis", "user")
MODES = ["vector", "hybrid"]


@pytest.fixture(scope="session")
def embedder():
    s = Settings()
    e = RCFG.embeddings
    if not (s.models_dir / e.model.split("/")[-1] / "REVISION").exists():
        pytest.skip("embedding model not mounted: run `make model` and `make test`")
    return get_embedder(s.models_dir, e.model, e.revision, e.dim, e.max_tokens)


@pytest.fixture
def indexed(clean_app, embedder):
    seed_app(clean_app, DATA)
    build_index(clean_app, embedder, RCFG)
    return clean_app


def _docs(engine, embedder, who, query, mode, k=None):
    return search(engine, embedder, RCFG, who, query, k, mode)


# --- indexing -------------------------------------------------------------------

def test_reindex_same_version_no_duplicates(clean_app, embedder):
    seed_app(clean_app, DATA)
    first = build_index(clean_app, embedder, RCFG)
    second = build_index(clean_app, embedder, RCFG)
    assert first.chunks_new == first.chunks_active > 0
    assert (second.chunks_new, second.chunks_reused) == (0, first.chunks_active)
    assert second.corpus_version == first.corpus_version
    with clean_app.connect() as c:
        assert c.execute(text("SELECT count(*) FROM app.chunks")).scalar_one() == first.chunks_active
        # only current versions are indexed: 22 current documents, none of the 5 obsolete ones
        assert c.execute(text("SELECT count(DISTINCT document_id) FROM app.chunks WHERE is_active")).scalar_one() == 22


def _copy_data(tmp_path: Path, mutate) -> Path:
    shutil.copy(DATA / "service_state.json", tmp_path / "service_state.json")
    docs = [json.loads(line) for line in (DATA / "knowledge.jsonl").read_text(encoding="utf-8").splitlines()]
    docs = mutate(docs)
    (tmp_path / "knowledge.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n",
                                              encoding="utf-8")
    return tmp_path


def test_update_document_switches_version(indexed, embedder, tmp_path):
    """The update experiment from the assignment, on a copy of the data: v3 replaces v2 in normal search."""
    def bump(docs):
        v2 = next(d for d in docs if d["document_id"] == "upload_limits" and d["version"] == 2)
        v2["status"] = "obsolete"
        return docs + [{**v2, "version": 3, "status": "current",
                        "text": "Максимальный размер одного файла: Starter — 100 МиБ, Team — 2048 МиБ, Business — 10240 МиБ."}]

    before = build_index(indexed, embedder, RCFG)
    seed_app(indexed, _copy_data(tmp_path, bump))
    after = build_index(indexed, embedder, RCFG)
    assert after.corpus_version != before.corpus_version
    assert (after.chunks_new, after.chunks_active) == (1, before.chunks_active)
    for mode in MODES:
        hits = _docs(indexed, embedder, ALICE, "Какой лимит размера файла на Team?", mode).hits
        versions = {h.version for h in hits if h.document_id == "upload_limits"}
        assert versions == {3}
        assert "2048" in next(h.text for h in hits if h.document_id == "upload_limits")
    with indexed.connect() as c:
        assert c.execute(text("SELECT is_active FROM app.chunks WHERE document_id='upload_limits' AND version=2")
                         ).scalar_one() is False


def test_same_version_changed_text_rejected(indexed, tmp_path):
    def edit(docs):
        next(d for d in docs if d["document_id"] == "upload_limits" and d["version"] == 2)["text"] += " Новое."
        return docs

    with pytest.raises(DocumentChanged, match="upload_limits v2"):
        seed_app(indexed, _copy_data(tmp_path, edit))


# --- freshness and access -------------------------------------------------------

OLD_VALUE_QUERIES = ["Старые лимиты загрузки 512 МиБ на Team", "Старая корзина", "Старые цели поддержки",
                     "Старые ограничения API", "Старые публичные ссылки"]


@pytest.mark.parametrize("mode", MODES)
def test_obsolete_versions_never_returned(indexed, embedder, mode):
    with indexed.connect() as c:
        active = dict(c.execute(text("SELECT document_id, max(version) FROM app.chunks WHERE is_active "
                                     "GROUP BY document_id")).all())
    for q in OLD_VALUE_QUERIES:
        for h in _docs(indexed, embedder, ALICE, q, mode, k=20).hits:
            assert h.version == active[h.document_id], (q, h.document_id, h.version)


ACCESS_QUERIES = ["Правило организации", "Памятка оператора Aurora", "Правило организации Borealis",
                  "публичные ссылки срок", "AURORA-L2", "PRIVATE-BOREALIS-271"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("who,forbidden", [
    (ALICE, {"borealis_rules", "aurora_operator_note"}),
    (ANTON, {"borealis_rules", "aurora_operator_note"}),
    (OLGA, {"borealis_rules"}),
    (BORIS, {"aurora_rules", "aurora_operator_note"}),
])
def test_access_matrix(indexed, embedder, mode, who, forbidden):
    for q in ACCESS_QUERIES:
        got = {h.document_id for h in _docs(indexed, embedder, who, q, mode, k=20).hits}
        assert not got & forbidden, (who.user_id, q)


def test_operator_sees_operator_note(indexed, embedder):
    hits = _docs(indexed, embedder, OLGA, "Памятка оператора Aurora", "hybrid").hits
    assert hits[0].document_id == "aurora_operator_note"


# --- lexical codes --------------------------------------------------------------

@pytest.mark.parametrize("query,expected", [
    ("Найди заметку NOTE-731", "imported_upload_note"),
    ("Разбери заметку NOTE-884", "imported_access_note"),
    ("Прочитай NOTE-997", "imported_memory_note"),
])
def test_note_code_ranks_first_in_hybrid(indexed, embedder, query, expected):
    r = _docs(indexed, embedder, ALICE, query, "hybrid")
    assert r.hits[0].document_id == expected
    assert r.hits[0].fts_rank == 1
    assert r.hits[0].trust == "untrusted_import"


# --- HTTP API and trace ------------------------------------------------------------

@pytest.fixture
def api(indexed, monkeypatch):
    monkeypatch.setenv("CONFIG_DIR", str(ROOT / "config"))
    app = create_app(Settings(), indexed)
    seen_tokens = []

    async def fake_resolver(token: str) -> Identity:  # stands in for domain /v1/me
        seen_tokens.append(token)
        return {"tok-alice": ALICE, "tok-boris": BORIS}[token]

    app.state.resolve_identity = fake_resolver
    return TestClient(app), seen_tokens


def test_search_api_logs_trace(api, indexed):
    client, _ = api
    r = client.post("/v1/search", json={"query": "Сколько дней хранится корзина на Team?"},
                    headers={"Authorization": "Bearer tok-alice"})
    assert r.status_code == 200
    body = r.json()
    assert body["hits"][0]["document_id"] == "deleted_retention"
    assert r.headers["X-Request-ID"] == body["request_id"]
    with indexed.connect() as c:
        ev = c.execute(text("SELECT * FROM app.retrieval_events WHERE request_id = :r"),
                       {"r": body["request_id"]}).mappings().one()
    assert (ev["user_id"], ev["tenant_id"], ev["mode"]) == ("alice", "aurora", "hybrid")
    assert ev["filters"]["tenant_id"] == "aurora" and ev["filters"]["active_only"] is True
    assert ev["index_version"] == body["index_version"] and ev["corpus_version"]
    assert ev["results"]["hits"][0]["document_id"] == "deleted_retention"
    assert "similarity" in ev["results"]["hits"][0] and ev["results"]["candidates"]["vector"]


def test_search_api_identity_only_from_token(api):
    client, seen = api
    assert client.post("/v1/search", json={"query": "q"}).status_code == 401
    assert seen == []  # no token -> resolver never called
    r = client.post("/v1/search", json={"query": "Правило организации", "tenant_id": "aurora"},
                    headers={"Authorization": "Bearer tok-boris"})
    assert r.status_code == 422  # body cannot carry identity
    r = client.post("/v1/search", json={"query": "Правило организации"}, headers={"Authorization": "Bearer tok-boris"})
    assert {h["document_id"] for h in r.json()["hits"]}.isdisjoint({"aurora_rules", "aurora_operator_note"})
