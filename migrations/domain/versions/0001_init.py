"""domain: identities, accounts, service statuses, tickets, idempotency keys"""
from alembic import op

revision = "d0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE domain.identities (
            user_id   text PRIMARY KEY,
            tenant_id text NOT NULL,
            role      text NOT NULL CHECK (role IN ('user', 'operator'))
        );
        CREATE TABLE domain.accounts (
            tenant_id         text PRIMARY KEY,
            name              text NOT NULL,
            plan              text NOT NULL,
            region            text NOT NULL,
            storage_used_gib  numeric NOT NULL,
            storage_limit_gib numeric NOT NULL
        );
        CREATE TABLE domain.service_statuses (
            service_id  text NOT NULL,
            region      text NOT NULL,
            status      text NOT NULL,
            incident_id text,
            description text NOT NULL,
            PRIMARY KEY (service_id, region)
        );
        CREATE SEQUENCE domain.ticket_seq START 1;
        CREATE TABLE domain.tickets (
            ticket_id   text PRIMARY KEY,
            user_id     text NOT NULL REFERENCES domain.identities(user_id),
            tenant_id   text NOT NULL,
            service_id  text NOT NULL,
            subject     text NOT NULL,
            description text NOT NULL,
            priority    text NOT NULL,
            status      text NOT NULL,
            created_at  timestamptz NOT NULL DEFAULT now(),
            origin      text NOT NULL CHECK (origin IN ('seed', 'api'))
        );
        CREATE INDEX tickets_tenant_idx ON domain.tickets (tenant_id);
        CREATE TABLE domain.idempotency_keys (
            user_id      text NOT NULL,
            key          text NOT NULL,
            request_hash text NOT NULL,
            ticket_id    text NOT NULL REFERENCES domain.tickets(ticket_id),
            created_at   timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (user_id, key)
        );
        """
    )


def downgrade() -> None:
    op.execute(
        "DROP TABLE domain.idempotency_keys; DROP TABLE domain.tickets; "
        "DROP SEQUENCE domain.ticket_seq; DROP TABLE domain.service_statuses; "
        "DROP TABLE domain.accounts; DROP TABLE domain.identities;"
    )
