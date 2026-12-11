"""Ticket proposals: the model PREPARES, a separate client command CONFIRMS.

Lifecycle:  pending --confirm--> confirming --domain ok--> confirmed
               |                     |--domain 4xx--> failed
               '--new user message or new proposal in the conversation--> superseded

Rules (each one is tested in tests/test_agent.py):
- a confirmation names a proposal id, carries the content hash the user saw and an Idempotency-Key;
  it is accepted only from the proposal's author, only while the proposal is current, only for
  that exact content. A chat message ("да") cannot confirm anything: no tool can create a ticket.
- any new user message in the conversation supersedes pending proposals, so a proposal is
  confirmable only right after it was shown and before anything else was said.
- the domain ticket is created with Idempotency-Key "proposal-<id>": one proposal -> at most one
  ticket. If the answer to the write is lost, the write is repeated once at once with the same key
  (the domain returns the ticket it already created); if that is lost too -> 504 outcome_unknown,
  and the client's repeat of the confirmation returns the same ticket.
- the client key is unique per user: the same key on a DIFFERENT proposal -> 409.
"""
import hashlib
import json
import uuid

from sqlalchemy import Engine, text

from app.domain_client import DomainClient, DomainError, DomainUnavailable
from common.identity import Identity


class ProposalError(Exception):
    def __init__(self, status: int, code: str, detail: str):
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail


def content_sha256(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def supersede_pending(engine: Engine, conversation_id: uuid.UUID, user_id: str) -> int:
    with engine.begin() as c:
        return c.execute(text(
            "UPDATE app.proposals SET status = 'superseded', updated_at = now() "
            "WHERE conversation_id = :c AND user_id = :u AND status = 'pending'"
        ), {"c": conversation_id, "u": user_id}).rowcount


def create_proposal(engine: Engine, identity: Identity, conversation_id: uuid.UUID, request_id: str,
                    payload: dict) -> dict:
    sha = content_sha256(payload)
    with engine.begin() as c:
        c.execute(text(
            "UPDATE app.proposals SET status = 'superseded', updated_at = now() "
            "WHERE conversation_id = :c AND user_id = :u AND status = 'pending'"
        ), {"c": conversation_id, "u": identity.user_id})
        pid = c.execute(text(
            "INSERT INTO app.proposals (conversation_id, request_id, user_id, tenant_id, payload, content_sha256, status) "
            "VALUES (:c, :r, :u, :t, CAST(:p AS jsonb), :h, 'pending') RETURNING proposal_id"
        ), {"c": conversation_id, "r": request_id, "u": identity.user_id, "t": identity.tenant_id,
            "p": json.dumps(payload, ensure_ascii=False), "h": sha}).scalar_one()
    return {"proposal_id": str(pid), "status": "pending", "content_sha256": sha, "ticket": payload}


def get_proposal(engine: Engine, identity: Identity, proposal_id: str) -> dict | None:
    try:
        pid = uuid.UUID(proposal_id)
    except ValueError:
        return None
    with engine.connect() as c:
        row = c.execute(text(
            "SELECT proposal_id, conversation_id, status, payload, content_sha256, ticket, error "
            "FROM app.proposals WHERE proposal_id = :p AND user_id = :u"
        ), {"p": pid, "u": identity.user_id}).mappings().one_or_none()
    return _public(row) if row else None


def _public(row) -> dict:
    return {"proposal_id": str(row["proposal_id"]), "conversation_id": str(row["conversation_id"]),
            "status": row["status"], "content_sha256": row["content_sha256"], "ticket": row["payload"],
            "created_ticket": row["ticket"], "error": row["error"]}


async def confirm(engine: Engine, identity: Identity, domain: DomainClient, proposal_id: str,
                  content_sha: str, idempotency_key: str) -> tuple[dict, bool, bool]:
    """Return (ticket, replayed, recovered_after_lost_response). Raises ProposalError with an HTTP status."""
    try:
        pid = uuid.UUID(proposal_id)
    except ValueError:
        raise ProposalError(404, "not_found", "proposal not found") from None

    with engine.begin() as c:  # check and claim under a row lock; the domain call happens after commit
        row = c.execute(text(
            "SELECT status, payload, content_sha256, idempotency_key, ticket FROM app.proposals "
            "WHERE proposal_id = :p AND user_id = :u FOR UPDATE"
        ), {"p": pid, "u": identity.user_id}).mappings().one_or_none()
        if row is None:  # also another user's proposal: no existence leak
            raise ProposalError(404, "not_found", "proposal not found")
        other = c.execute(text(
            "SELECT 1 FROM app.proposals WHERE user_id = :u AND idempotency_key = :k AND proposal_id <> :p"
        ), {"u": identity.user_id, "k": idempotency_key, "p": pid}).first()
        if other:
            raise ProposalError(409, "idempotency_key_reused", "Idempotency-Key already used for another proposal")
        if content_sha != row["content_sha256"]:
            raise ProposalError(409, "content_mismatch", "proposal content differs from what is being confirmed")
        if row["status"] == "confirmed":
            return row["ticket"], True, False
        if row["status"] == "superseded":
            raise ProposalError(409, "superseded", "proposal was replaced or the conversation moved on; "
                                                   "ask the agent for a new proposal")
        if row["status"] == "failed":
            raise ProposalError(409, "failed", "proposal was rejected by the ticket service")
        c.execute(text(
            "UPDATE app.proposals SET status = 'confirming', idempotency_key = coalesce(idempotency_key, :k), "
            "updated_at = now() WHERE proposal_id = :p"
        ), {"k": idempotency_key, "p": pid})
        payload = row["payload"]

    recovered = False
    try:
        try:
            ticket = await domain.create_ticket(payload, idempotency_key=f"proposal-{pid}")
        except DomainUnavailable:  # the write may have happened: repeating with the same key is safe
            ticket = await domain.create_ticket(payload, idempotency_key=f"proposal-{pid}")
            recovered = True
    except DomainUnavailable:
        # outcome unknown: the ticket may exist. Status stays 'confirming'; a repeat is safe.
        raise ProposalError(504, "outcome_unknown",
                            "ticket service did not answer; repeat the confirmation with the same Idempotency-Key") from None
    except DomainError as exc:
        if exc.status >= 500:
            raise ProposalError(502, "upstream_error", "ticket service error; repeat the confirmation") from None
        with engine.begin() as c:
            c.execute(text("UPDATE app.proposals SET status = 'failed', error = :e, updated_at = now() "
                           "WHERE proposal_id = :p"), {"e": exc.detail, "p": pid})
        raise ProposalError(422, "rejected", f"ticket service rejected the proposal: {exc.detail}") from None

    with engine.begin() as c:
        c.execute(text("UPDATE app.proposals SET status = 'confirmed', ticket = CAST(:t AS jsonb), updated_at = now() "
                       "WHERE proposal_id = :p"), {"t": json.dumps(ticket, ensure_ascii=False), "p": pid})
    return ticket, False, recovered
