"""app: chunks with embeddings and full-text vectors, index runs, retrieval events"""
from alembic import op

revision = "a0002"
down_revision = "a0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE app.chunks (
            chunk_id      text PRIMARY KEY,
            document_id   text NOT NULL,
            version       integer NOT NULL,
            chunk_no      integer NOT NULL,
            title         text NOT NULL,
            text          text NOT NULL,
            char_start    integer NOT NULL,
            char_end      integer NOT NULL,
            scope         text NOT NULL,
            tenant_id     text,
            source_kind   text NOT NULL,
            index_version text NOT NULL,
            is_active     boolean NOT NULL DEFAULT false,
            embedding     vector(384) NOT NULL,
            tsv           tsvector GENERATED ALWAYS AS (to_tsvector('russian', title || ' ' || text)) STORED,
            created_at    timestamptz NOT NULL DEFAULT now(),
            FOREIGN KEY (document_id, version) REFERENCES app.documents (document_id, version),
            UNIQUE (document_id, version, chunk_no, index_version)
        );
        CREATE INDEX chunks_embedding_hnsw ON app.chunks USING hnsw (embedding vector_cosine_ops);
        CREATE INDEX chunks_tsv_gin ON app.chunks USING gin (tsv);
        CREATE INDEX chunks_active_idx ON app.chunks (is_active, index_version);

        CREATE TABLE app.index_runs (
            id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            index_version  text NOT NULL,
            corpus_version text NOT NULL,
            documents      integer NOT NULL,
            chunks_new     integer NOT NULL,
            chunks_reused  integer NOT NULL,
            chunks_active  integer NOT NULL,
            started_at     timestamptz NOT NULL,
            finished_at    timestamptz NOT NULL DEFAULT now()
        );

        CREATE TABLE app.retrieval_events (
            id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            request_id     text NOT NULL,
            created_at     timestamptz NOT NULL DEFAULT now(),
            user_id        text NOT NULL,
            tenant_id      text NOT NULL,
            role           text NOT NULL,
            query          text NOT NULL,
            mode           text NOT NULL,
            filters        jsonb NOT NULL,
            index_version  text NOT NULL,
            corpus_version text,
            evidence       text NOT NULL,
            results        jsonb NOT NULL,
            latency_ms     integer NOT NULL
        );
        CREATE INDEX retrieval_events_request_idx ON app.retrieval_events (request_id);
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE app.retrieval_events; DROP TABLE app.index_runs; DROP TABLE app.chunks;")
