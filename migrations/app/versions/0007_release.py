"""Task 8: every agent request records the release that served it.

release_id  short hash of code + config + prompt + tool schema + model + index parameters
versions    the full fingerprint (app/release.py) plus the corpus_version active at that moment

Revision ID: a0007
Revises: a0006
"""
from alembic import op

revision = "a0007"
down_revision = "a0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE app.agent_requests ADD COLUMN release_id text, ADD COLUMN versions jsonb")
    op.execute("CREATE INDEX agent_requests_release_idx ON app.agent_requests (release_id, started_at)")


def downgrade() -> None:
    op.execute("DROP INDEX app.agent_requests_release_idx")
    op.execute("ALTER TABLE app.agent_requests DROP COLUMN versions, DROP COLUMN release_id")
