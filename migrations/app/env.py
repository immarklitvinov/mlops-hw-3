"""Alembic environment shared shape: URL and schema come from Config.attributes."""
from alembic import context
from sqlalchemy import create_engine, text

cfg = context.config
url = cfg.attributes["url"]
schema = cfg.attributes["schema"]

engine = create_engine(url)
with engine.connect() as conn:
    conn.execute(text(f"SET search_path TO {schema}, public"))
    context.configure(connection=conn, version_table_schema=schema)
    with context.begin_transaction():
        context.run_migrations()
    conn.commit()
engine.dispose()
