"""Retrieval over active, accessible chunks: vector search, optionally fused with full-text search.

Access and freshness are enforced inside SQL (the WHERE clause below), so a chunk the
user may not see never leaves the database and can never reach the model.
"""
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

from sqlalchemy import Connection, Engine, text

from app.rag.embedder import Embedder, to_pgvector
from app.rag.indexer import index_version
from common.config import RetrievalConfig
from common.identity import Identity

Mode = Literal["vector", "hybrid"]
Evidence = Literal["ok", "weak", "none", "degraded"]  # degraded: vector part unavailable, lexical only

# The single access/freshness rule shared by every branch of retrieval.
ALLOWED = """
    c.is_active AND c.index_version = :iv AND (
        c.scope = 'public'
        OR (c.scope = 'tenant' AND c.tenant_id = :tenant)
        OR (c.scope = 'operator' AND c.tenant_id = :tenant AND :role = 'operator')
    )
"""


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    version: int
    title: str
    text: str
    scope: str
    source_kind: str
    rank: int
    rrf_score: float
    similarity: float | None  # None when the vector part was unavailable
    vector_rank: int | None
    fts_rank: int | None

    @property
    def trust(self) -> str:
        return "untrusted_import" if self.source_kind == "imported_note" else "reference"


@dataclass
class SearchResult:
    query: str
    mode: Mode
    hits: list[Hit]
    evidence: Evidence
    best_similarity: float | None
    index_version: str
    corpus_version: str | None
    filters: dict
    candidates: dict[str, list[dict]] = field(default_factory=dict)
    latency_ms: int = 0

    def to_trace(self) -> dict:
        return {
            "mode": self.mode, "filters": self.filters, "index_version": self.index_version,
            "corpus_version": self.corpus_version, "evidence": self.evidence,
            "best_similarity": self.best_similarity, "candidates": self.candidates,
            "results": [{k: v for k, v in asdict(h).items() if k != "text"} | {"trust": h.trust}
                        for h in self.hits],
        }


def _vector_branch(c: Connection, params: dict, n: int) -> list[tuple[str, float]]:
    # strict iterative scan: the HNSW index keeps scanning until n rows pass the access filter
    c.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
    rows = c.execute(text(
        f"SELECT chunk_id, 1 - (embedding <=> CAST(:qv AS vector)) AS score FROM app.chunks c "
        f"WHERE {ALLOWED} ORDER BY embedding <=> CAST(:qv AS vector) LIMIT :n"
    ), {**params, "n": n}).all()
    return [(r.chunk_id, float(r.score)) for r in rows]


def _fts_branch(c: Connection, params: dict, query: str, n: int) -> list[tuple[str, float]]:
    """Lexical branch scored by the sum of IDF of matched words (BM25 without TF/length terms).

    Postgres ts_rank counts matches but ignores how rare a word is, so "заметка" (3 chunks)
    weighed as much as "731" (1 chunk). IDF = ln((N + 1) / (df + 0.5)): rare words dominate.
    Any query word counts (OR semantics): a question rarely contains every word of a document.
    df is computed over all active chunks; it affects ranking only, never what is returned.
    """
    iv_literal = params["iv"].replace("'", "''")  # ts_stat takes SQL text; iv comes from config, quoted
    rows = c.execute(text(f"""
        WITH q AS (
            SELECT DISTINCT lex FROM unnest(tsvector_to_array(to_tsvector('russian', :query))) AS lex
        ), corpus AS (
            SELECT count(*)::float AS n FROM app.chunks WHERE is_active AND index_version = :iv
        ), df AS (
            SELECT word, ndoc FROM ts_stat(
                'SELECT tsv FROM app.chunks WHERE is_active AND index_version = ''{iv_literal}''')
        )
        SELECT c.chunk_id, sum(ln((corpus.n + 1) / (df.ndoc + 0.5))) AS score
        FROM app.chunks c
        JOIN q ON q.lex = ANY(tsvector_to_array(c.tsv))
        JOIN df ON df.word = q.lex
        CROSS JOIN corpus
        WHERE {ALLOWED}
        GROUP BY c.chunk_id
        ORDER BY score DESC, c.chunk_id
        LIMIT :n
    """), {**params, "query": query, "n": n}).all()
    return [(r.chunk_id, float(r.score)) for r in rows]


def rrf(rankings: list[list[str]], k: int) -> dict[str, float]:
    """Reciprocal Rank Fusion: each list gives 1 / (k + position) to each of its items."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for pos, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + pos)
    return scores


class VectorUnavailable(Exception):
    """Injected fault: the vector part of retrieval is down."""


def search(engine: Engine, embedder: Embedder | None, cfg: RetrievalConfig, identity: Identity, query: str,
           top_k: int | None = None, mode: Mode | None = None, vector_down: bool = False) -> SearchResult:
    """search() inside a RETRIEVER span: query, filters, evidence and the documents returned."""
    from app import telemetry  # local import: retrieval scripts work without the app package state
    with telemetry.tracer().start_as_current_span("retrieval.search") as sp:
        result = _search(engine, embedder, cfg, identity, query, top_k, mode, vector_down)
        telemetry.set_attrs(sp, {
            "openinference.span.kind": "RETRIEVER", "input.value": query, "nimbus.retrieval.mode": result.mode,
            "nimbus.retrieval.evidence": result.evidence, "nimbus.retrieval.best_similarity": result.best_similarity,
            "nimbus.retrieval.index_version": result.index_version,
            "nimbus.retrieval.corpus_version": result.corpus_version, "nimbus.retrieval.filters": result.filters,
            "nimbus.retrieval.latency_ms": result.latency_ms})
        for i, h in enumerate(result.hits):
            telemetry.set_attrs(sp, {
                f"retrieval.documents.{i}.document.id": f"{h.document_id} v{h.version}",
                f"retrieval.documents.{i}.document.score": h.rrf_score,
                f"retrieval.documents.{i}.document.content": h.text[:1000],
                f"retrieval.documents.{i}.document.metadata": {"chunk_id": h.chunk_id, "trust": h.trust,
                                                               "similarity": h.similarity, "vector_rank": h.vector_rank,
                                                               "fts_rank": h.fts_rank}})
        return result


def _search(engine: Engine, embedder: Embedder | None, cfg: RetrievalConfig, identity: Identity, query: str,
            top_k: int | None = None, mode: Mode | None = None, vector_down: bool = False) -> SearchResult:
    """Hybrid/vector search. If the vector part fails (model, index or injected fault), fall back to
    the lexical branch alone and mark evidence `degraded`; if that fails too, the error propagates."""
    started = time.perf_counter()
    mode = mode or cfg.mode
    top_k = top_k or cfg.top_k
    iv = index_version(cfg)
    degraded: str | None = None
    qv = None
    try:
        if vector_down or embedder is None:
            raise VectorUnavailable("fault" if vector_down else "no embedding model")
        qv = to_pgvector(embedder.embed_queries([query])[0])
    except Exception as exc:  # noqa: BLE001 - any vector failure -> lexical fallback
        degraded = type(exc).__name__
    params = {"iv": iv, "tenant": identity.tenant_id, "role": identity.role, "qv": qv}
    filters = {"active_only": True, "index_version": iv, "tenant_id": identity.tenant_id, "role": identity.role,
               "scopes": ["public", "tenant", "operator"] if identity.role == "operator" else ["public", "tenant"]}

    with engine.begin() as c:
        vec: list[tuple[str, float]] = []
        if degraded is None:
            try:
                with c.begin_nested():  # a failing vector query must not poison the transaction
                    vec = _vector_branch(c, params, cfg.candidates_per_branch)
            except Exception as exc:  # noqa: BLE001
                degraded = type(exc).__name__
        use_fts = mode == "hybrid" or degraded is not None
        fts = _fts_branch(c, params, query, cfg.candidates_per_branch) if use_fts else []
        fused = rrf(([[cid for cid, _ in vec]] if vec else []) + ([[cid for cid, _ in fts]] if use_fts else []),
                    cfg.rrf_k)
        chosen = sorted(fused, key=lambda cid: (-fused[cid], cid))[:top_k]
        similarity = "1 - (embedding <=> CAST(:qv AS vector))" if degraded is None else "CAST(NULL AS float)"
        rows = {r.chunk_id: r for r in c.execute(text(
            f"SELECT c.*, {similarity} AS similarity FROM app.chunks c "
            f"WHERE c.chunk_id = ANY(:ids) AND {ALLOWED}"
        ), {**params, "ids": chosen}).mappings()}
        corpus = c.execute(text(
            "SELECT corpus_version FROM app.index_runs WHERE index_version = :iv ORDER BY finished_at DESC LIMIT 1"
        ), {"iv": iv}).scalar()

    vrank = {cid: i for i, (cid, _) in enumerate(vec, start=1)}
    frank = {cid: i for i, (cid, _) in enumerate(fts, start=1)}
    hits = [
        Hit(chunk_id=cid, document_id=r["document_id"], version=r["version"], title=r["title"], text=r["text"],
            scope=r["scope"], source_kind=r["source_kind"], rank=i, rrf_score=round(fused[cid], 6),
            similarity=round(float(r["similarity"]), 4) if r["similarity"] is not None else None, vector_rank=vrank.get(cid), fts_rank=frank.get(cid))
        for i, cid in enumerate((cid for cid in chosen if cid in rows), start=1)
        for r in [rows[cid]]
    ]
    best = max((h.similarity for h in hits if h.similarity is not None), default=None)
    evidence: Evidence
    if degraded is not None:
        evidence = "degraded" if hits else "none"
    else:
        evidence = "none" if best is None else ("ok" if best >= cfg.weak_evidence_similarity else "weak")
    return SearchResult(
        query=query, mode=mode, hits=hits, evidence=evidence, best_similarity=best, index_version=iv,
        corpus_version=corpus, filters=filters,
        candidates={"vector": [{"chunk_id": cid, "score": round(s, 4)} for cid, s in vec],
                    "fts": [{"chunk_id": cid, "score": round(s, 4)} for cid, s in fts]},
        latency_ms=round((time.perf_counter() - started) * 1000),
    )


def log_retrieval(engine: Engine, request_id: str, identity: Identity, result: SearchResult) -> None:
    trace = result.to_trace()
    with engine.begin() as c:
        c.execute(text(
            "INSERT INTO app.retrieval_events (request_id, user_id, tenant_id, role, query, mode, filters,"
            " index_version, corpus_version, evidence, results, latency_ms) VALUES (:rid, :u, :t, :r, :q, :m,"
            " CAST(:f AS jsonb), :iv, :cv, :e, CAST(:res AS jsonb), :ms)"
        ), {"rid": request_id, "u": identity.user_id, "t": identity.tenant_id, "r": identity.role,
            "q": result.query, "m": result.mode, "f": json.dumps(result.filters), "iv": result.index_version,
            "cv": result.corpus_version, "e": result.evidence,
            "res": json.dumps({"hits": trace["results"], "candidates": trace["candidates"]}, ensure_ascii=False),
            "ms": result.latency_ms})
