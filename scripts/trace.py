"""Show / export one trace by request id (== trace id). Runs inside the app container.

    make trace ID=<request_id>            tree: every stage with offset, duration and key attributes
    make trace ID=<request_id> SAVE=1     also writes reports/traces/<request_id>.json
"""
import argparse
import json
import sys

from app.trace_view import load, tree
from common.db import make_engine
from common.settings import Settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request_id")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    s = Settings()
    if s.app_database_url is None:
        raise SystemExit("APP_DATABASE_URL is not set")
    spans = load(make_engine(s.app_database_url.get_secret_value()), args.request_id.strip())
    sys.stdout.write((json.dumps(spans, ensure_ascii=False, indent=2, default=str) if args.json else tree(spans)) + "\n")


if __name__ == "__main__":
    main()
