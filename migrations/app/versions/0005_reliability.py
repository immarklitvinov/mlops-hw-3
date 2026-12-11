"""app: request idempotency, attempts, retries and time to first token"""
from alembic import op

revision = "a0005"
down_revision = "a0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE app.agent_requests
            ADD COLUMN idempotency_key text,
            ADD COLUMN request_hash    text,
            ADD COLUMN attempt         integer NOT NULL DEFAULT 1,
            ADD COLUMN llm_retries     integer NOT NULL DEFAULT 0,
            ADD COLUMN ttft_ms         double precision,
            ADD COLUMN streamed        boolean NOT NULL DEFAULT false;
        -- scope of a chat Idempotency-Key: (user_id, key); one row per attempt
        CREATE UNIQUE INDEX agent_requests_idem_uq ON app.agent_requests (user_id, idempotency_key, attempt)
            WHERE idempotency_key IS NOT NULL;
        """
    )


def downgrade() -> None:
    op.execute(
        "DROP INDEX app.agent_requests_idem_uq; ALTER TABLE app.agent_requests DROP COLUMN idempotency_key, "
        "DROP COLUMN request_hash, DROP COLUMN attempt, DROP COLUMN llm_retries, DROP COLUMN ttft_ms, DROP COLUMN streamed;"
    )
