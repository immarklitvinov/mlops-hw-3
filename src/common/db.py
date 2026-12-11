"""Database helpers: engines and per-schema Alembic migrations."""
import sys
from pathlib import Path
from typing import Literal

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine

ROOT = Path(__file__).resolve().parents[2]
Schema = Literal["app", "domain"]


def make_engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True)


def run_migrations(schema: Schema, url: str) -> None:
    """Bring one schema to the latest revision. Each schema has its own history."""
    cfg = Config()
    cfg.set_main_option("script_location", str(ROOT / "migrations" / schema))
    cfg.attributes["url"] = url
    cfg.attributes["schema"] = schema
    command.upgrade(cfg, "head")


if __name__ == "__main__":
    # python -m common.db <schema>  (used in container start commands)
    from common.settings import Settings

    target: Schema = sys.argv[1]  # type: ignore[assignment]
    s = Settings()
    secret = s.app_database_url if target == "app" else s.domain_database_url
    if secret is None:
        sys.exit(f"{target.upper()}_DATABASE_URL is not set")
    run_migrations(target, secret.get_secret_value())
    print(f"migrations: schema {target} at head")
