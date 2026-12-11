"""app: raw documents, conversations, messages"""
from alembic import op

revision = "a0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE app.documents (
            document_id text NOT NULL,
            version     integer NOT NULL,
            title       text NOT NULL,
            text        text NOT NULL,
            scope       text NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
            tenant_id   text,
            status      text NOT NULL CHECK (status IN ('current', 'obsolete')),
            source_kind text NOT NULL,
            PRIMARY KEY (document_id, version)
        );
        CREATE TABLE app.conversations (
            id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id    text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TABLE app.messages (
            id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            conversation_id uuid NOT NULL REFERENCES app.conversations(id),
            role            text NOT NULL,
            content         text NOT NULL,
            created_at      timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX messages_conversation_idx ON app.messages (conversation_id, created_at);
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE app.messages; DROP TABLE app.conversations; DROP TABLE app.documents;")
