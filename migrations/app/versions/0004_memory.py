"""app: long-term user memory (source of truth) and its vector index"""
from alembic import op

revision = "a0004"
down_revision = "a0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        -- source of truth: what the user asked to remember. Never physically deleted.
        CREATE TABLE app.memories (
            memory_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id    text NOT NULL,
            tenant_id  text NOT NULL,
            key        text NOT NULL CHECK (key ~ '^[a-z0-9_]{1,64}$'),
            value      text NOT NULL,
            version    integer NOT NULL DEFAULT 1,
            deleted    boolean NOT NULL DEFAULT false,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            deleted_at timestamptz
        );
        CREATE UNIQUE INDEX memories_live_key_uq ON app.memories (user_id, key) WHERE NOT deleted;

        -- derived and allowed to lag: rebuilt from app.memories at any time
        CREATE TABLE app.memory_vectors (
            memory_id  uuid PRIMARY KEY REFERENCES app.memories(memory_id),
            user_id    text NOT NULL,
            version    integer NOT NULL,          -- memory version the embedding was computed from
            embedding  vector(384) NOT NULL,
            indexed_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX memory_vectors_hnsw ON app.memory_vectors USING hnsw (embedding vector_cosine_ops);
        CREATE INDEX memory_vectors_user_idx ON app.memory_vectors (user_id);

        -- finds a running request of a conversation quickly (one request per conversation at a time)
        CREATE INDEX agent_requests_running_idx ON app.agent_requests (conversation_id) WHERE state = 'running';
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX app.agent_requests_running_idx; DROP TABLE app.memory_vectors; DROP TABLE app.memories;")
