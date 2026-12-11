"""app: agent requests, tool call journal, ticket proposals"""
from alembic import op

revision = "a0003"
down_revision = "a0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE app.conversations ADD COLUMN tenant_id text;
        ALTER TABLE app.messages ADD COLUMN request_id text;

        -- one row per user request to the agent; state is explicit, never inferred
        CREATE TABLE app.agent_requests (
            request_id        text PRIMARY KEY,
            conversation_id   uuid NOT NULL REFERENCES app.conversations(id),
            user_id           text NOT NULL,
            tenant_id         text NOT NULL,
            state             text NOT NULL CHECK (state IN ('running', 'completed', 'limit_reached', 'failed', 'cancelled')),
            reason            text,
            question          text NOT NULL,
            answer            text,
            steps             integer NOT NULL DEFAULT 0,
            llm_calls         integer NOT NULL DEFAULT 0,
            tool_calls        integer NOT NULL DEFAULT 0,
            prompt_tokens     integer NOT NULL DEFAULT 0,
            completion_tokens integer NOT NULL DEFAULT 0,
            cost_usd_estimated numeric(12, 8) NOT NULL DEFAULT 0,
            cost_usd_reported  numeric(12, 8),
            model             text NOT NULL,
            config_version    text NOT NULL,
            prompt_version    text NOT NULL,
            details           jsonb NOT NULL DEFAULT '{}'::jsonb,
            started_at        timestamptz NOT NULL DEFAULT now(),
            finished_at       timestamptz
        );
        CREATE INDEX agent_requests_conversation_idx ON app.agent_requests (conversation_id, started_at);

        -- every tool call the model asked for, including rejected ones
        CREATE TABLE app.tool_calls (
            id          bigserial PRIMARY KEY,
            request_id  text NOT NULL REFERENCES app.agent_requests(request_id),
            step        integer NOT NULL,
            name        text NOT NULL,
            arguments   jsonb,
            raw_arguments text,
            status      text NOT NULL CHECK (status IN ('ok', 'error')),
            error_code  text,
            result      jsonb,
            latency_ms  double precision NOT NULL,
            created_at  timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX tool_calls_request_idx ON app.tool_calls (request_id, id);

        -- create_ticket only prepares a proposal; a separate client command confirms it
        CREATE TABLE app.proposals (
            proposal_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            conversation_id uuid NOT NULL REFERENCES app.conversations(id),
            request_id      text NOT NULL,
            user_id         text NOT NULL,
            tenant_id       text NOT NULL,
            payload         jsonb NOT NULL,
            content_sha256  text NOT NULL,
            status          text NOT NULL CHECK (status IN ('pending', 'superseded', 'confirming', 'confirmed', 'failed')),
            idempotency_key text,
            ticket          jsonb,
            error           text,
            created_at      timestamptz NOT NULL DEFAULT now(),
            updated_at      timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX proposals_conversation_idx ON app.proposals (conversation_id, status);
        CREATE UNIQUE INDEX proposals_user_key_uq ON app.proposals (user_id, idempotency_key)
            WHERE idempotency_key IS NOT NULL;
        """
    )


def downgrade() -> None:
    op.execute(
        "DROP TABLE app.proposals; DROP TABLE app.tool_calls; DROP TABLE app.agent_requests; "
        "ALTER TABLE app.messages DROP COLUMN request_id; ALTER TABLE app.conversations DROP COLUMN tenant_id;"
    )
