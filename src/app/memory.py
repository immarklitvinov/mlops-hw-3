"""Long-term user memory: PostgreSQL table = source of truth, vector table = lagging index.

    write (API command)  -> app.memories            (committed: this IS the fact)
                         -> app.memory_vectors       (later, in the background; may lag or fail)
    recall (each turn)   -> vector candidates (own user only) + not-yet-indexed facts
                         -> re-read by memory_id from app.memories:
                              deleted            -> dropped
                              value/version      -> taken from the source of truth, never from the index

So a deleted or replaced fact cannot reach the model even when the index still holds its old
vector, and the index can be rebuilt from app.memories at any time without resurrecting deletions.
Only the API writes memory; the model has no tool for it.
"""
import time
import uuid
from dataclasses import dataclass

from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from app.rag.embedder import Embedder, to_pgvector
from common.identity import Identity

KEY_PATTERN = r"^[a-z0-9_]{1,64}$"
_COLS = "memory_id, key, value, version, deleted, created_at, updated_at"


def _row(r) -> dict:
    return {"memory_id": str(r.memory_id), "key": r.key, "value": r.value, "version": r.version,
            "deleted": r.deleted, "updated_at": r.updated_at.isoformat()}


def upsert(engine: Engine, identity: Identity, key: str, value: str) -> tuple[dict, str]:
    """Save a fact; if the key exists, change it (version + 1). Returns (fact, created|updated|unchanged)."""
    for _ in range(2):  # a concurrent first write of the same key loses on the unique index -> retry as update
        try:
            with engine.begin() as c:
                cur = c.execute(text(f"SELECT {_COLS} FROM app.memories WHERE user_id = :u AND key = :k AND NOT deleted "
                                     "FOR UPDATE"), {"u": identity.user_id, "k": key}).one_or_none()
                if cur is not None and cur.value == value:
                    return _row(cur), "unchanged"
                if cur is not None:
                    r = c.execute(text(f"UPDATE app.memories SET value = :v, version = version + 1, updated_at = now() "
                                       f"WHERE memory_id = :m RETURNING {_COLS}"), {"v": value, "m": cur.memory_id}).one()
                    return _row(r), "updated"
                r = c.execute(text(f"INSERT INTO app.memories (user_id, tenant_id, key, value) VALUES (:u, :t, :k, :v) "
                                   f"RETURNING {_COLS}"),
                              {"u": identity.user_id, "t": identity.tenant_id, "k": key, "v": value}).one()
                return _row(r), "created"
        except IntegrityError:
            continue
    raise RuntimeError("concurrent memory write did not settle")


def delete(engine: Engine, identity: Identity, key: str) -> dict | None:
    with engine.begin() as c:
        r = c.execute(text(f"UPDATE app.memories SET deleted = true, version = version + 1, deleted_at = now(), "
                           f"updated_at = now() WHERE user_id = :u AND key = :k AND NOT deleted RETURNING {_COLS}"),
                      {"u": identity.user_id, "k": key}).one_or_none()
    return _row(r) if r else None


def list_memories(engine: Engine, identity: Identity) -> list[dict]:
    with engine.connect() as c:
        rows = c.execute(text(f"SELECT {_COLS} FROM app.memories WHERE user_id = :u AND NOT deleted ORDER BY key"),
                         {"u": identity.user_id}).all()
    return [_row(r) for r in rows]


# --- index ------------------------------------------------------------------------

@dataclass
class IndexReport:
    embedded: int
    removed: int
    up_to_date: int

    def to_dict(self) -> dict:
        return {"embedded": self.embedded, "removed": self.removed, "up_to_date": self.up_to_date}


def sync_index(engine: Engine, embedder: Embedder, user_id: str | None = None) -> IndexReport:
    """Bring the vector index in line with the source of truth (all users or one)."""
    scope, params = ("AND m.user_id = :u", {"u": user_id}) if user_id else ("", {})
    with engine.begin() as c:
        removed = c.execute(text(
            f"DELETE FROM app.memory_vectors v USING app.memories m WHERE v.memory_id = m.memory_id AND m.deleted {scope}"
        ), params).rowcount
        stale = c.execute(text(
            f"SELECT m.memory_id, m.user_id, m.key, m.value, m.version FROM app.memories m "
            f"LEFT JOIN app.memory_vectors v ON v.memory_id = m.memory_id "
            f"WHERE NOT m.deleted AND (v.memory_id IS NULL OR v.version <> m.version) {scope}"), params).all()
        total = c.execute(text(f"SELECT count(*) FROM app.memories m WHERE NOT m.deleted {scope}"), params).scalar_one()
    if stale:
        vectors = embedder.embed_passages([f"{r.key}: {r.value}" for r in stale])
        with engine.begin() as c:
            for r, vec in zip(stale, vectors, strict=True):
                c.execute(text(
                    "INSERT INTO app.memory_vectors (memory_id, user_id, version, embedding) "
                    "VALUES (:m, :u, :v, CAST(:e AS vector)) ON CONFLICT (memory_id) DO UPDATE "
                    "SET version = EXCLUDED.version, embedding = EXCLUDED.embedding, indexed_at = now() "
                    "WHERE app.memory_vectors.version < EXCLUDED.version"
                ), {"m": r.memory_id, "u": r.user_id, "v": r.version, "e": to_pgvector(vec)})
    return IndexReport(embedded=len(stale), removed=removed, up_to_date=total - len(stale))


def rebuild_index(engine: Engine, embedder: Embedder) -> IndexReport:
    """Drop the whole index and rebuild it from app.memories. Deleted facts stay deleted."""
    with engine.begin() as c:
        removed = c.execute(text("DELETE FROM app.memory_vectors")).rowcount
    report = sync_index(engine, embedder)
    return IndexReport(embedded=report.embedded, removed=removed, up_to_date=0)


# --- recall -------------------------------------------------------------------------

@dataclass
class Recall:
    facts: list[dict]           # what goes into the context: current values from the source of truth
    trace: dict

    def render(self) -> list[tuple[str, str]]:
        return [(f"memory:{f['key']}@v{f['version']}",
                 f'<memory key="{f["key"]}" version="{f["version"]}">{f["value"].replace("</memory", "</ memory")}</memory>')
                for f in self.facts]


def recall(engine: Engine, embedder: Embedder | None, identity: Identity, query: str, top_k: int,
           max_unindexed: int) -> Recall:
    started = time.perf_counter()
    candidates: list[tuple[uuid.UUID, float | None, int | None]] = []  # (memory_id, similarity, indexed version)
    index_error = None
    if embedder is not None:
        try:
            qv = to_pgvector(embedder.embed_queries([query])[0])
            with engine.begin() as c:
                c.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))  # keep scanning past other users
                candidates = [(r.memory_id, float(r.sim), r.version) for r in c.execute(text(
                    "SELECT memory_id, version, 1 - (embedding <=> CAST(:q AS vector)) AS sim FROM app.memory_vectors "
                    "WHERE user_id = :u ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
                ), {"q": qv, "u": identity.user_id, "k": top_k}).all()]
        except Exception as exc:  # noqa: BLE001 - the index is optional; the source of truth still answers
            index_error = type(exc).__name__
    with engine.connect() as c:
        unindexed = c.execute(text(
            "SELECT m.memory_id FROM app.memories m LEFT JOIN app.memory_vectors v ON v.memory_id = m.memory_id "
            "WHERE m.user_id = :u AND NOT m.deleted AND v.memory_id IS NULL ORDER BY m.updated_at DESC LIMIT :n"
        ), {"u": identity.user_id, "n": max_unindexed}).scalars().all()
        ids = list(dict.fromkeys([m for m, _, _ in candidates] + list(unindexed)))
        truth = {r.memory_id: r for r in c.execute(text(
            f"SELECT {_COLS} FROM app.memories WHERE memory_id = ANY(:ids) AND user_id = :u"
        ), {"ids": ids, "u": identity.user_id}).all()} if ids else {}

    sims = {m: (s, v) for m, s, v in candidates}
    facts, dropped = [], []
    for mid in ids:
        r = truth.get(mid)
        if r is None or r.deleted:
            dropped.append({"memory_id": str(mid), "reason": "deleted in source of truth"})
            continue
        sim, indexed_version = sims.get(mid, (None, None))
        facts.append(_row(r) | {"similarity": sim, "indexed_version": indexed_version,
                                "index_stale": indexed_version is not None and indexed_version != r.version})
    return Recall(facts=facts, trace={
        "candidates_from_index": len(candidates), "unindexed_added": len(unindexed), "index_error": index_error,
        "used": [{"memory_id": f["memory_id"], "key": f["key"], "version": f["version"],
                  "index_stale": f["index_stale"]} for f in facts],
        "dropped": dropped, "latency_ms": round((time.perf_counter() - started) * 1000, 1)})
