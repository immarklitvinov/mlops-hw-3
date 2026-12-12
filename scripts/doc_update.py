"""Publish a new version of knowledge documents into the LIVE corpus and re-index (task 8 demo).

    make doc-update FILE=data/updates/upload_limits_v3.jsonl

Input: JSON lines in the knowledge.jsonl format, read from stdin (the file is on the host).
Rules: a new version must be higher than every stored version of that document; the previous
`current` versions become `obsolete` in the same transaction; then the index is rebuilt, so search
returns only the new version and answers cite it. Versions are never edited or deleted: rolling the
content back means publishing one more version with the old text (data/updates/upload_limits_v4.jsonl).
"""
import json
import sys

from sqlalchemy import text

from common.db import make_engine
from common.settings import Settings
from scripts.seed import index_app

FIELDS = ("document_id", "version", "title", "text", "scope", "tenant_id", "status", "source_kind")


def main() -> int:
    docs = [json.loads(line) for line in sys.stdin.read().splitlines() if line.strip()]
    if not docs:
        print("no documents on stdin")
        return 2
    s = Settings()
    engine = make_engine(s.app_database_url.get_secret_value())
    with engine.begin() as c:
        for d in docs:
            missing = [f for f in FIELDS if f not in d]
            if missing or d["status"] != "current":
                print(f"ERROR {d.get('document_id')}: missing {missing} or status is not 'current'")
                return 1
            top = c.execute(text("SELECT max(version) FROM app.documents WHERE document_id = :d"),
                            {"d": d["document_id"]}).scalar()
            if top is not None and d["version"] <= top:
                print(f"ERROR {d['document_id']}: version {d['version']} <= stored {top}; versions only grow")
                return 1
            old = c.execute(text("UPDATE app.documents SET status = 'obsolete' WHERE document_id = :d "
                                 "AND status = 'current' RETURNING version"), {"d": d["document_id"]}).scalars().all()
            c.execute(text(f"INSERT INTO app.documents ({', '.join(FIELDS)}) "
                           f"VALUES ({', '.join(':' + f for f in FIELDS)})"), {f: d[f] for f in FIELDS})
            print(f"{d['document_id']}: v{d['version']} is current; obsolete now: {['v%d' % v for v in old] or '-'}")
    r = index_app(engine, s)
    print(f"index {r.index_version} corpus {r.corpus_version}: {r.documents} documents, "
          f"{r.chunks_active} active chunks ({r.chunks_new} new, {r.chunks_reused} reused)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
