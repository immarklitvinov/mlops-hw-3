"""Retrieval quality without an LLM: for every scenario step with labelled sources, is every
required document among the top-k results?  make retrieval-eval [SPLIT=dev]

Denominator: only steps with labelled sources (expected_sources of the step, or the case's
required_retrieved_documents for its first message). Also reports freshness/access errors:
an obsolete version or a document outside the user's scope in the results (must be 0).
"""
import argparse
import json
import sys
from pathlib import Path

from sqlalchemy import text

from app.rag.search import search
from scripts._devtools import identities, runtime


def labelled_steps(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        first = True
        for step in case["steps"]:
            if step["operation"] != "message":
                continue
            expected = set(step.get("expected_sources") or [])
            if first:
                expected |= set(case.get("required_retrieved_documents") or [])
                first = False
            if expected:
                out.append({"case_id": case["case_id"], "user": step["user_id"], "query": step["text"],
                            "expected": sorted(expected)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--modes", default="vector,hybrid")
    ap.add_argument("--k", type=int)
    ap.add_argument("--json", action="store_true", help="print machine-readable results")
    args = ap.parse_args()

    s, cfg, engine, embedder = runtime()
    who = identities(s.data_dir)
    k = args.k or cfg.retrieval.top_k
    steps = labelled_steps(s.data_dir / f"cases_{args.split}.jsonl")
    with engine.connect() as c:
        allowed_docs = {(r.document_id, r.version): r for r in c.execute(text(
            "SELECT DISTINCT ON (document_id) document_id, version, scope, tenant_id FROM app.documents "
            "WHERE status = 'current' ORDER BY document_id, version DESC"))}
    active = {d: v for d, v in allowed_docs}

    report = {"split": args.split, "k": k, "denominator": len(steps), "modes": {}}
    for mode in args.modes.split(","):
        rows, hits, violations = [], 0, 0
        for st in steps:
            ident = who[st["user"]]
            r = search(engine, embedder, cfg.retrieval, ident, st["query"], k, mode)  # type: ignore[arg-type]
            got = [h.document_id for h in r.hits]
            ok = set(st["expected"]) <= set(got)
            hits += ok
            for h in r.hits:  # freshness and access must hold for every returned chunk
                doc = allowed_docs[(h.document_id, active[h.document_id])]
                visible = doc.scope == "public" or (doc.tenant_id == ident.tenant_id and (
                    doc.scope == "tenant" or ident.role == "operator"))
                if h.version != active[h.document_id] or not visible:
                    violations += 1
            ranks = {d: (got.index(d) + 1 if d in got else None) for d in st["expected"]}
            rows.append({**st, "ok": ok, "ranks": ranks, "top": got, "evidence": r.evidence,
                         "best_similarity": r.best_similarity})
        report["modes"][mode] = {"hit_at_k": hits, "rate": round(hits / max(len(steps), 1), 3),
                                 "violations": violations, "rows": rows}

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print(f"split={args.split} k={k} labelled steps={len(steps)} index={cfg.retrieval.embeddings.model}\n")
    modes = list(report["modes"])
    print(f"{'case':9} {'user':6} " + " ".join(f"{m:>16}" for m in modes) + "  expected")
    for i, st in enumerate(steps):
        cells = []
        for m in modes:
            row = report["modes"][m]["rows"][i]
            ranks = ",".join(str(v) if v else "–" for v in row["ranks"].values())
            cells.append(f"{('ok ' if row['ok'] else 'MISS ') + 'rank ' + ranks:>16}")
        print(f"{st['case_id']:9} {st['user']:6} " + " ".join(cells) + "  " + ",".join(st["expected"]))
    print()
    for m in modes:
        mm = report["modes"][m]
        print(f"{m:7} hit@{k} = {mm['hit_at_k']}/{len(steps)} ({mm['rate']:.0%})   "
              f"freshness/access violations = {mm['violations']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
