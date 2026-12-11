"""Rebuild the memory vector index from the source of truth (app.memories).

Usage: make memory-reindex            # drop the index and rebuild it
       make memory-reindex SYNC=1     # only fix what lags (missing / stale / deleted vectors)
Deleted facts are never re-indexed: they are deleted in app.memories, which is the truth.
"""
import argparse

from app.memory import rebuild_index, sync_index
from scripts._devtools import runtime


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", action="store_true", help="incremental instead of full rebuild")
    args = ap.parse_args()
    _, _, engine, embedder = runtime()
    report = sync_index(engine, embedder) if args.sync else rebuild_index(engine, embedder)
    print(("sync" if args.sync else "rebuild"), report.to_dict())


if __name__ == "__main__":
    main()
