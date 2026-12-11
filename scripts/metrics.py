"""Measurements over finished agent requests. Runs inside the app container (`make metrics`).

    make metrics                      all requests
    make metrics SINCE=60             last 60 minutes
    make metrics OUT=reports/metrics/run1.json   also save the JSON (path inside the repo)
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone

from app.metrics import compute, render
from common.config import load_config
from common.db import make_engine
from common.settings import Settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since-minutes", type=float)
    ap.add_argument("--ids", help="comma-separated request ids")
    ap.add_argument("--json", action="store_true", help="print JSON instead of the text report")
    args = ap.parse_args()
    s = Settings()
    cfg, _ = load_config(s.config, s.config_dir)
    if s.app_database_url is None:
        raise SystemExit("APP_DATABASE_URL is not set")
    since = datetime.now(timezone.utc) - timedelta(minutes=args.since_minutes) if args.since_minutes else None
    m = compute(make_engine(s.app_database_url.get_secret_value()), since=since,
                request_ids=args.ids.split(",") if args.ids else None,
                price_meta={"price_input_usd_per_mtok": cfg.llm.price_input_usd_per_mtok,
                            "price_output_usd_per_mtok": cfg.llm.price_output_usd_per_mtok,
                            "price_source": cfg.llm.price_source, "model": cfg.llm.model,
                            "config_version": cfg.config_version})
    sys.stdout.write(json.dumps(m, ensure_ascii=False, indent=2, default=str) if args.json else render(m))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
