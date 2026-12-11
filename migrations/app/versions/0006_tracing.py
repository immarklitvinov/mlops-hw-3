"""Task 6: durable copy of trace spans (the same spans are sent to Phoenix).

trace_id equals agent_requests.request_id for agent requests, so no extra link column is needed.

Revision ID: a0006
Revises: a0005
"""
from alembic import op

revision = "a0006"
down_revision = "a0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE app.trace_spans (
            trace_id        text NOT NULL,
            span_id         text NOT NULL,
            parent_span_id  text,
            name            text NOT NULL,
            kind            text NOT NULL,
            start_ts        timestamptz NOT NULL,
            end_ts          timestamptz NOT NULL,
            duration_ms     double precision NOT NULL,
            status          text NOT NULL,
            status_message  text,
            attributes      jsonb NOT NULL DEFAULT '{}'::jsonb,
            events          jsonb NOT NULL DEFAULT '[]'::jsonb,
            PRIMARY KEY (trace_id, span_id)
        )
    """)
    op.execute("CREATE INDEX trace_spans_start_idx ON app.trace_spans (start_ts)")
    op.execute("CREATE INDEX trace_spans_name_idx ON app.trace_spans (name, start_ts)")


def downgrade() -> None:
    op.execute("DROP TABLE app.trace_spans")
