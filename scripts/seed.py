"""Load supplied fixtures. Insert-only and idempotent: existing rows are never updated or deleted.

Usage (inside the owning container):
    python -m scripts.seed domain   # data/service_state.json -> schema domain
    python -m scripts.seed app      # data/knowledge.jsonl    -> app.documents
"""
import json
import sys
from pathlib import Path

from sqlalchemy import Connection, Engine, text

from common.db import make_engine, run_migrations
from common.settings import Settings

Report = dict[str, tuple[int, int]]  # table -> (inserted, skipped)


def _insert(conn: Connection, table: str, rows: list[dict], key: str) -> tuple[int, int]:
    if not rows:
        return 0, 0
    cols = list(rows[0])
    sql = text(
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)}) "
        f"ON CONFLICT ({key}) DO NOTHING RETURNING 1"
    )
    inserted = sum(1 for r in rows if conn.execute(sql, r).first() is not None)
    return inserted, len(rows) - inserted


def seed_domain(engine: Engine, data_dir: Path) -> Report:
    state = json.loads((data_dir / "service_state.json").read_text(encoding="utf-8"))
    tickets = [{**t, "origin": "seed"} for t in state["tickets"]]
    with engine.begin() as c:
        report = {
            "domain.identities": _insert(c, "domain.identities", state["identities"], "user_id"),
            "domain.accounts": _insert(c, "domain.accounts", state["accounts"], "tenant_id"),
            "domain.service_statuses": _insert(c, "domain.service_statuses", state["service_statuses"],
                                               "service_id, region"),
            "domain.tickets": _insert(c, "domain.tickets", tickets, "ticket_id"),
        }
        # Next ticket number must be above every existing numeric id (seeded or created).
        c.execute(text(
            "SELECT setval('domain.ticket_seq', GREATEST("
            "  COALESCE((SELECT max(substring(ticket_id FROM 2)::bigint) FROM domain.tickets"
            "            WHERE ticket_id ~ '^T[0-9]+$'), 0),"
            "  (SELECT CASE WHEN is_called THEN last_value ELSE 0 END FROM domain.ticket_seq),"
            "  1), true)"
        ))
    return report


def seed_app(engine: Engine, data_dir: Path) -> Report:
    lines = (data_dir / "knowledge.jsonl").read_text(encoding="utf-8").splitlines()
    docs = [json.loads(line) for line in lines if line.strip()]
    with engine.begin() as c:
        return {"app.documents": _insert(c, "app.documents", docs, "document_id, version")}


def _print(report: Report) -> None:
    print(f"{'table':28} {'inserted':>9} {'skipped':>8}")
    for table, (ins, skip) in report.items():
        print(f"{table:28} {ins:>9} {skip:>8}")


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in ("domain", "app"):
        print(__doc__)
        return 2
    target = argv[0]
    s = Settings()
    secret = s.domain_database_url if target == "domain" else s.app_database_url
    if secret is None:
        print(f"{target.upper()}_DATABASE_URL is not set")
        return 2
    url = secret.get_secret_value()
    run_migrations(target, url)  # works on an empty database right after `make clean`
    engine = make_engine(url)
    _print((seed_domain if target == "domain" else seed_app)(engine, s.data_dir))
    engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
