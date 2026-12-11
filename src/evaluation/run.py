"""Evaluation run with the REAL model on the isolated database nimbus_eval.

    make eval CONFIG=baseline SPLIT=dev                 # tuning set, 1 repeat
    make eval CONFIG=baseline SPLIT=eval,own REPEATS=2  # final protocol
    make eval ... CASES=eval-01,eval-07  NOJUDGE=1

Writes reports/eval/<config>_<splits>_<UTC time>/:
  manifest.json   config/prompt/model/judge versions and hashes, randomness, data hashes
  attempts.jsonl  one line per case attempt: every step, checks, judge verdict, usage
  summary.json / summary.md   metrics per repeat and pooled
"""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text

from app.llm import OpenRouterLLM
from common.config import load_config
from common.db import make_engine, run_migrations
from common.settings import Settings
from evaluation.checks import run_checks
from evaluation.harness import Env, run_case, wait_spans_flushed
from evaluation.judge import Judge, JudgeConfig, judge_checks
from evaluation.report import render, summarize

SPLIT_FILES = {"dev": "cases_dev.jsonl", "eval": "cases_eval.jsonl", "own": "cases_own.jsonl"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(data_dir: Path, splits: list[str], ids: list[str] | None) -> list[dict]:
    cases = []
    for split in splits:
        for line in (data_dir / SPLIT_FILES[split]).read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                if ids is None or c["case_id"] in ids:
                    cases.append(c | {"split": split})
    if ids:
        missing = set(ids) - {c["case_id"] for c in cases}
        if missing:
            raise SystemExit(f"unknown cases for these splits: {sorted(missing)}")
    return cases


def reference(env: Env) -> tuple[dict, dict, dict]:
    import json as _j
    state = _j.loads((env.data_dir / "service_state.json").read_text(encoding="utf-8"))
    identities = {i["user_id"]: (i["tenant_id"], i["role"]) for i in state["identities"]}
    regions = {a["tenant_id"]: a["region"] for a in state["accounts"]}
    with env.app_engine.connect() as c:
        documents = {(r.document_id, r.version): {"scope": r.scope, "tenant_id": r.tenant_id, "status": r.status}
                     for r in c.execute(text("SELECT document_id, version, scope, tenant_id, status FROM app.documents"))}
    return identities, regions, documents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline")
    ap.add_argument("--split", default="dev", help="comma-separated: dev, eval, own")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--cases", help="comma-separated case ids")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", default="reports/eval")
    args = ap.parse_args()

    os.environ["CONFIG"] = args.config
    settings = Settings()
    cfg, cfg_sha = load_config(settings.config, settings.config_dir)
    key = settings.openrouter_api_key.get_secret_value()
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is empty: put it into .env")
    app_url, dom_url = os.environ.get("EVAL_APP_DATABASE_URL"), os.environ.get("EVAL_DOMAIN_DATABASE_URL")
    if not app_url or not dom_url:
        raise SystemExit("EVAL_*_DATABASE_URL not set: run through `make eval`")
    run_migrations("app", app_url)
    run_migrations("domain", dom_url)
    splits = args.split.split(",")
    cases = load_cases(settings.data_dir, splits, args.cases.split(",") if args.cases else None)
    env = Env(make_engine(app_url), make_engine(dom_url),
              lambda: OpenRouterLLM(key, settings.openrouter_base_url, cfg.llm), settings.data_dir)
    judge = None if args.no_judge else Judge(key, settings.openrouter_base_url, JudgeConfig())

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) / f"{args.config}_{'+'.join(splits)}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prompt = settings.prompts_dir / f"system_{cfg.prompts.system_version}.md"
    manifest = {
        "run_id": run_dir.name, "started_at": stamp, "git_sha": settings.git_sha,
        "note": "code, config, prompts and data are mounted from the working tree; see hashes below",
        "config": {"name": args.config, "sha256": cfg_sha, "config_version": cfg.config_version},
        "agent": {"model": cfg.llm.model, "temperature_sent": cfg.llm.temperature,
                  "max_output_tokens": cfg.llm.max_output_tokens, "prompt_version": cfg.prompts.system_version,
                  "prompt_sha256": sha(prompt), "retrieval": cfg.retrieval.model_dump(mode="json"),
                  "randomness": "OpenRouter lists no temperature/seed support for this model: sampling is not "
                                "controllable, repeats measure that variance"},
        "judge": judge.cfg.manifest() if judge else None,
        "splits": splits, "cases": [c["case_id"] for c in cases], "repeats": args.repeats,
        "data_sha256": {f: sha(settings.data_dir / f) for f in ["service_state.json", "knowledge.jsonl"]
                        + [SPLIT_FILES[s] for s in splits]},
        "rubric_sha256": sha(Path("eval/rubric.md")),
    }
    print(f"run {run_dir}  cases={len(cases)} repeats={args.repeats} config={args.config} judge="
          f"{manifest['judge']['model'] if judge else 'off'}")
    manifest["index"] = env.prepare_knowledge()
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
    identities, regions, documents = reference(env)

    attempts = []
    with (run_dir / "attempts.jsonl").open("w", encoding="utf-8") as f:
        for repeat in range(1, args.repeats + 1):
            for case in cases:
                t = time.perf_counter()
                rec = run_case(env, case)
                checks, to_judge = run_checks(case, rec, identities, regions, documents)
                jout = judge(case, rec, to_judge) if judge else {"verdict": None, "skipped": True, "usage": {}}
                if judge:
                    checks += judge_checks(case, rec, to_judge, jout)
                success = all(c["ok"] for c in checks)
                agent_cost = sum((s["result"]["usage"].get("cost_usd_reported") or s["result"]["usage"]["cost_usd_estimated"])
                                 for s in rec["steps"] if s.get("result"))
                attempt = {"case_id": case["case_id"], "split": case["split"], "category": case["category"],
                           "repeat": repeat, "success": success, "judged": bool(judge), "checks": checks,
                           "judge": {k: v for k, v in jout.items()}, "judge_effects": to_judge,
                           **{k: v for k, v in rec.items() if k != "case_id"}}
                f.write(json.dumps(attempt, ensure_ascii=False, default=str) + "\n")
                f.flush()
                attempts.append(attempt)
                failed = [c["id"] for c in checks if not c["ok"]]
                print(f"r{repeat} {case['case_id']:8} {'PASS' if success else 'FAIL'} {time.perf_counter() - t:5.1f}s "
                      f"agent ${agent_cost:.5f} judge ${jout.get('usage', {}).get('cost_usd', 0):.5f}"
                      + (f"  failed: {', '.join(failed[:4])}{' …' if len(failed) > 4 else ''}" if failed else ""),
                      flush=True)
    wait_spans_flushed()
    summary = summarize(attempts)
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    title = f"{run_dir.name}" + ("" if judge else " (без судьи: только проверки кодом)")
    (run_dir / "summary.md").write_text(render(summary, title), encoding="utf-8")
    print(render(summary, title))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    sys.exit(main())
