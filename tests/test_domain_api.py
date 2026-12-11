"""Domain HTTP service: identity from token only, visibility rules, idempotent creation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from common.settings import Settings
from domain.main import create_app
from scripts.seed import seed_domain

DATA = Path(__file__).resolve().parents[1] / "data"
TOKENS = {"alice": "tok-alice", "anton": "tok-anton", "olga": "tok-olga", "boris": "tok-boris"}
BODY = {"service_id": "upload", "subject": "Не грузится файл", "description": "Файл 2 ГиБ, тариф Team", "priority": "P3"}


@pytest.fixture
def client(clean_domain, monkeypatch):
    for user, token in TOKENS.items():
        monkeypatch.setenv(f"NIMBUS_TOKEN_{user.upper()}", token)
    seed_domain(clean_domain, DATA)
    return TestClient(create_app(Settings(), clean_domain))


def h(user: str, key: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {TOKENS[user]}"}
    if key:
        headers["Idempotency-Key"] = key
    return headers


def ticket_count(engine) -> int:
    with engine.connect() as c:
        return c.execute(text("SELECT count(*) FROM domain.tickets")).scalar_one()


@pytest.mark.parametrize("headers", [
    {}, {"Authorization": ""}, {"Authorization": "Bearer"}, {"Authorization": "Bearer "},
    {"Authorization": "Bearer nope"}, {"Authorization": "Basic tok-alice"},
    {"Authorization": "Bearer  tok-alice"},
])
def test_auth_missing_or_unknown_401(client, headers):
    assert client.get("/v1/account", headers=headers).status_code == 401


def test_account_is_own_tenant_ignores_query(client):
    r = client.get("/v1/account", params={"tenant_id": "borealis"}, headers=h("alice"))
    assert r.status_code == 200
    assert r.json()["tenant_id"] == "aurora"
    assert r.json()["plan"] == "Team"


def test_status_default_region(client):
    r = client.get("/v1/services/upload/status", headers=h("alice"))
    assert r.status_code == 200
    assert (r.json()["region"], r.json()["status"]) == ("eu", "degraded")


def test_status_unknown_service_404(client):
    assert client.get("/v1/services/billing/status", headers=h("alice")).status_code == 404


@pytest.mark.parametrize("path", ["/v1/services/upload/status?region=EU!", "/v1/services/UP-LOAD/status"])
def test_status_bad_format_422(client, path):
    assert client.get(path, headers=h("alice")).status_code == 422


@pytest.mark.parametrize("user,ticket,code", [
    ("alice", "T100", 200), ("alice", "T101", 404), ("olga", "T100", 200), ("olga", "T101", 200),
    ("olga", "T200", 404), ("alice", "T200", 404), ("boris", "T100", 404), ("boris", "T200", 200),
    ("alice", "T999", 404),
])
def test_ticket_visibility(client, user, ticket, code):
    assert client.get(f"/v1/tickets/{ticket}", headers=h(user)).status_code == code


def test_create_requires_idempotency_key_400(client, clean_domain):
    assert client.post("/v1/tickets", json=BODY, headers=h("alice")).status_code == 400
    assert ticket_count(clean_domain) == 3


def test_create_then_replay_200_same_id(client, clean_domain):
    first = client.post("/v1/tickets", json=BODY, headers=h("alice", "k1"))
    again = client.post("/v1/tickets", json=BODY, headers=h("alice", "k1"))
    assert (first.status_code, again.status_code) == (201, 200)
    assert first.json()["ticket_id"] == again.json()["ticket_id"] == "T201"
    assert first.json()["tenant_id"] == "aurora"
    assert ticket_count(clean_domain) == 4


def test_same_key_other_body_409(client, clean_domain):
    client.post("/v1/tickets", json=BODY, headers=h("alice", "k1"))
    r = client.post("/v1/tickets", json={**BODY, "priority": "P1"}, headers=h("alice", "k1"))
    assert r.status_code == 409
    assert ticket_count(clean_domain) == 4


def test_same_key_other_user_creates_new(client, clean_domain):
    a = client.post("/v1/tickets", json=BODY, headers=h("alice", "k1")).json()
    b = client.post("/v1/tickets", json=BODY, headers=h("anton", "k1")).json()
    assert a["ticket_id"] != b["ticket_id"]
    assert (a["user_id"], b["user_id"]) == ("alice", "anton")


def test_body_cannot_choose_owner(client):
    r = client.post("/v1/tickets", json={**BODY, "user_id": "boris"}, headers=h("alice", "k1"))
    assert r.status_code == 422  # extra fields are rejected, identity comes from the token only


def test_create_unknown_service_422(client, clean_domain):
    r = client.post("/v1/tickets", json={**BODY, "service_id": "billing"}, headers=h("alice", "k1"))
    assert r.status_code == 422
    assert ticket_count(clean_domain) == 3


def test_idempotent_concurrent_same_key(client, clean_domain):
    def post(_):
        return client.post("/v1/tickets", json=BODY, headers=h("alice", "race"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(post, range(8)))
    assert sorted(r.status_code for r in results) == [200] * 7 + [201]
    assert len({r.json()["ticket_id"] for r in results}) == 1
    assert ticket_count(clean_domain) == 4


@pytest.mark.parametrize("user,expected", [
    ("alice", {"user_id": "alice", "tenant_id": "aurora", "role": "user"}),
    ("olga", {"user_id": "olga", "tenant_id": "aurora", "role": "operator"}),
    ("boris", {"user_id": "boris", "tenant_id": "borealis", "role": "user"}),
])
def test_me_returns_identity_from_token(client, user, expected):
    r = client.get("/v1/me", params={"tenant_id": "x", "role": "operator"}, headers=h(user))
    assert r.json() == expected
