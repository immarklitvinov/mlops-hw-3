"""Seed is insert-only: repeated runs add nothing and keep data created later."""
from pathlib import Path

from sqlalchemy import text

from scripts.seed import seed_app, seed_domain

DATA = Path(__file__).resolve().parents[1] / "data"


def _counts(engine, tables):
    with engine.connect() as c:
        return {t: c.execute(text(f"SELECT count(*) FROM {t}")).scalar_one() for t in tables}


def test_seed_twice_no_duplicates(clean_domain, clean_app):
    first = seed_domain(clean_domain, DATA) | seed_app(clean_app, DATA)
    second = seed_domain(clean_domain, DATA) | seed_app(clean_app, DATA)
    assert {t: ins for t, (ins, _) in first.items()} == {
        "domain.identities": 4, "domain.accounts": 2, "domain.service_statuses": 6,
        "domain.tickets": 3, "app.documents": 27,
    }
    assert all(ins == 0 for ins, _ in second.values())
    assert _counts(clean_domain, ["domain.tickets"]) == {"domain.tickets": 3}
    assert _counts(clean_app, ["app.documents"]) == {"app.documents": 27}


def test_seed_keeps_api_ticket_and_sequence(clean_domain):
    seed_domain(clean_domain, DATA)
    with clean_domain.begin() as c:
        n = c.execute(text("SELECT nextval('domain.ticket_seq')")).scalar_one()
        assert n == 201
        c.execute(text(
            "INSERT INTO domain.tickets (ticket_id, user_id, tenant_id, service_id, subject, description,"
            " priority, status, origin) VALUES ('T201','alice','aurora','upload','s','d','P3','open','api')"
        ))
        c.execute(text("UPDATE domain.tickets SET status = 'closed' WHERE ticket_id = 'T100'"))
    seed_domain(clean_domain, DATA)
    with clean_domain.connect() as c:
        assert c.execute(text("SELECT origin FROM domain.tickets WHERE ticket_id='T201'")).scalar_one() == "api"
        # seed never rolls back user-made changes
        assert c.execute(text("SELECT status FROM domain.tickets WHERE ticket_id='T100'")).scalar_one() == "closed"
        assert c.execute(text("SELECT nextval('domain.ticket_seq')")).scalar_one() == 202
