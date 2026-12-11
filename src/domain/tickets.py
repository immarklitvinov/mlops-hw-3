"""Ticket reads with ownership rules and idempotent ticket creation."""
import hashlib
import json

from sqlalchemy import Connection, Engine, text

from domain.schemas import Identity, TicketIn

_COLUMNS = "ticket_id, user_id, tenant_id, service_id, subject, description, priority, status"


class IdempotencyConflict(Exception):
    """Same Idempotency-Key reused by the same user with a different request body."""


class UnknownService(Exception):
    pass


class _KeyTaken(Exception):
    """Internal: another transaction already owns this (user, key); roll back ours."""


def request_hash(body: TicketIn) -> str:
    canonical = json.dumps(body.model_dump(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def can_see(identity: Identity, ticket: dict) -> bool:
    if ticket["tenant_id"] != identity.tenant_id:
        return False
    return identity.role == "operator" or ticket["user_id"] == identity.user_id


def _load(conn: Connection, ticket_id: str) -> dict | None:
    row = conn.execute(
        text(f"SELECT {_COLUMNS} FROM domain.tickets WHERE ticket_id = :t"), {"t": ticket_id}
    ).mappings().one_or_none()
    return dict(row) if row else None


def get_visible_ticket(engine: Engine, identity: Identity, ticket_id: str) -> dict | None:
    """None both when the ticket does not exist and when it is not visible (no existence leak)."""
    with engine.connect() as c:
        ticket = _load(c, ticket_id)
    return ticket if ticket and can_see(identity, ticket) else None


def create_ticket(engine: Engine, identity: Identity, body: TicketIn, key: str) -> tuple[bool, dict]:
    """Return (created, ticket). Ticket and idempotency key are written in one transaction.

    A concurrent request with the same (user, key) blocks on the key's primary key until
    the first one commits, then sees the conflict and returns the already created ticket.
    """
    digest = request_hash(body)
    try:
        with engine.begin() as c:
            known = c.execute(
                text("SELECT 1 FROM domain.service_statuses WHERE service_id = :s LIMIT 1"),
                {"s": body.service_id},
            ).first()
            if known is None:
                raise UnknownService(body.service_id)
            ticket_id = "T" + str(c.execute(text("SELECT nextval('domain.ticket_seq')")).scalar_one())
            c.execute(
                text(
                    "INSERT INTO domain.tickets (ticket_id, user_id, tenant_id, service_id, subject, "
                    "description, priority, status, origin) VALUES (:t, :u, :tn, :s, :sub, :d, :p, 'open', 'api')"
                ),
                {"t": ticket_id, "u": identity.user_id, "tn": identity.tenant_id, "s": body.service_id,
                 "sub": body.subject, "d": body.description, "p": body.priority},
            )
            claimed = c.execute(
                text(
                    "INSERT INTO domain.idempotency_keys (user_id, key, request_hash, ticket_id) "
                    "VALUES (:u, :k, :h, :t) ON CONFLICT (user_id, key) DO NOTHING RETURNING ticket_id"
                ),
                {"u": identity.user_id, "k": key, "h": digest, "t": ticket_id},
            ).first()
            if claimed is None:
                raise _KeyTaken
            return True, _load(c, ticket_id)  # type: ignore[return-value]
    except _KeyTaken:
        pass
    with engine.connect() as c:
        prior = c.execute(
            text("SELECT request_hash, ticket_id FROM domain.idempotency_keys WHERE user_id = :u AND key = :k"),
            {"u": identity.user_id, "k": key},
        ).one()
        if prior.request_hash != digest:
            raise IdempotencyConflict(key)
        return False, _load(c, prior.ticket_id)  # type: ignore[return-value]
