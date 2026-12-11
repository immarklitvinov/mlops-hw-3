"""Try retrieval from the terminal:  make search Q="Сколько хранится корзина на Team?" WHO=alice [MODE=vector]"""
import argparse
import sys

from app.rag.search import search
from scripts._devtools import identities, runtime


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--user", default="alice")
    ap.add_argument("--mode", choices=["vector", "hybrid"])
    ap.add_argument("--k", type=int)
    args = ap.parse_args()

    s, cfg, engine, embedder = runtime()
    who = identities(s.data_dir)[args.user]
    r = search(engine, embedder, cfg.retrieval, who, args.query, args.k, args.mode)
    print(f"user={who.user_id} tenant={who.tenant_id} role={who.role} mode={r.mode} index={r.index_version}")
    print(f"evidence={r.evidence} best_similarity={r.best_similarity} latency={r.latency_ms} ms\n")
    print(f"{'#':>2} {'document':24} {'v':>2} {'sim':>6} {'vec#':>4} {'fts#':>4} {'rrf':>8}  trust")
    for h in r.hits:
        print(f"{h.rank:>2} {h.document_id:24} {h.version:>2} {h.similarity:>6.3f} {h.vector_rank or '-':>4} "
              f"{h.fts_rank or '-':>4} {h.rrf_score:>8.5f}  {h.trust}")
        print(f"   {h.text[:110]}{'…' if len(h.text) > 110 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
