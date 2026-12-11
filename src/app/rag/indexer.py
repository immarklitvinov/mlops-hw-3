"""Build the chunk index from app.documents. Idempotent; switches active versions.

Active version of a document = the highest version whose status is 'current'.
Chunks of every other version (and of older index versions) stay in the table for
audit but get is_active = false, so normal search never sees them.
"""
import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Engine, text

from app.rag.chunker import chunk_text
from app.rag.embedder import Embedder, to_pgvector
from common.config import RetrievalConfig


@dataclass(frozen=True)
class IndexReport:
    index_version: str
    corpus_version: str
    documents: int
    chunks_new: int
    chunks_reused: int
    chunks_active: int


def index_version(cfg: RetrievalConfig) -> str:
    """Changes whenever vectors or chunk boundaries would change."""
    e, c = cfg.embeddings, cfg.chunking
    return f"{e.model.split('/')[-1]}@{e.revision[:7]}/chunk{c.max_chars}-{c.overlap_chars}"


def corpus_version(active: list[tuple[str, int]]) -> str:
    joined = ",".join(f"{d}:{v}" for d, v in sorted(active))
    return hashlib.sha256(joined.encode()).hexdigest()[:12]


def chunk_id(iv: str, document_id: str, version: int, chunk_no: int, body: str) -> str:
    return hashlib.sha256(f"{iv}|{document_id}|{version}|{chunk_no}|{body}".encode()).hexdigest()[:24]


def build_index(engine: Engine, embedder: Embedder, cfg: RetrievalConfig) -> IndexReport:
    started = datetime.now(UTC)
    iv = index_version(cfg)
    with engine.connect() as c:
        docs = c.execute(text(
            "SELECT DISTINCT ON (document_id) document_id, version, title, text, scope, tenant_id, source_kind "
            "FROM app.documents WHERE status = 'current' ORDER BY document_id, version DESC"
        )).mappings().all()

    planned = []  # (chunk_id, row) for every chunk of every active version
    for d in docs:
        for ch in chunk_text(d["text"], cfg.chunking.max_chars, cfg.chunking.overlap_chars):
            cid = chunk_id(iv, d["document_id"], d["version"], ch.chunk_no, ch.text)
            planned.append((cid, {**d, "chunk_id": cid, "chunk_no": ch.chunk_no, "body": ch.text,
                                  "char_start": ch.char_start, "char_end": ch.char_end, "iv": iv}))
    ids = [cid for cid, _ in planned]

    with engine.begin() as c:
        existing = set(c.execute(text("SELECT chunk_id FROM app.chunks WHERE chunk_id = ANY(:ids)"),
                                 {"ids": ids}).scalars())
        fresh = [row for cid, row in planned if cid not in existing]
        if fresh:  # only new chunks are embedded: re-indexing the same version costs nothing
            vectors = embedder.embed_passages([f"{r['title']}. {r['body']}" for r in fresh])
            c.execute(
                text(
                    "INSERT INTO app.chunks (chunk_id, document_id, version, chunk_no, title, text, char_start,"
                    " char_end, scope, tenant_id, source_kind, index_version, embedding) VALUES (:chunk_id,"
                    " :document_id, :version, :chunk_no, :title, :body, :char_start, :char_end, :scope,"
                    " :tenant_id, :source_kind, :iv, CAST(:embedding AS vector)) ON CONFLICT (chunk_id) DO NOTHING"
                ),
                [{**r, "embedding": to_pgvector(v)} for r, v in zip(fresh, vectors, strict=True)],
            )
        c.execute(text("UPDATE app.chunks SET is_active = (chunk_id = ANY(:ids))"), {"ids": ids})
        report = IndexReport(
            index_version=iv,
            corpus_version=corpus_version([(d["document_id"], d["version"]) for d in docs]),
            documents=len(docs), chunks_new=len(fresh), chunks_reused=len(ids) - len(fresh),
            chunks_active=len(ids),
        )
        c.execute(
            text("INSERT INTO app.index_runs (index_version, corpus_version, documents, chunks_new, chunks_reused,"
                 " chunks_active, started_at) VALUES (:index_version, :corpus_version, :documents, :chunks_new,"
                 " :chunks_reused, :chunks_active, :started)"),
            {**report.__dict__, "started": started},
        )
    return report
