"""Re-score a saved run WITHOUT running the agent again (its answers, tool calls and DB snapshots are kept).

    make eval-rescore RUN=reports/eval/<run> [REJUDGE=1]

- code checks are recomputed from the stored attempt with the current src/evaluation/checks.py;
- judge verdicts are reused; with --rejudge, attempts whose verdict is missing or incomplete (a step,
  fact or effect without an answer) are judged again (paid, judge only, a fraction of a cent);
- the original file is kept as attempts.orig.jsonl (first rescore only), every rescore is logged in
  manifest.json["rescored"] with the reason, the code version and the attempts re-judged.
Refuses to run if the data files differ from the hashes recorded in the manifest.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from common.db import make_engine
from common.settings import Settings
from evaluation.checks import run_checks
from evaluation.judge import Judge, JudgeConfig, judge_checks, missing
from evaluation.report import render, summarize
from evaluation.run import load_cases, reference

REC_KEYS = ("case_id", "fault_injected", "steps", "before", "after", "duration_ms")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rejudge", action="store_true")
    ap.add_argument("--reason", default="reclassified action checks (missed vs violation); judge completeness")
    args = ap.parse_args()
    run = Path(args.run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    settings = Settings()
    for name, digest in manifest["data_sha256"].items():
        if hashlib.sha256((settings.data_dir / name).read_bytes()).hexdigest() != digest:
            print(f"ERROR: data/{name} changed since the run; re-run the evaluation instead")
            return 2
    src = run / "attempts.orig.jsonl"
    if not src.exists():
        (run / "attempts.jsonl").rename(src)
    attempts = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    cases = {c["case_id"]: c for c in load_cases(settings.data_dir, manifest["splits"], None)}
    env = SimpleNamespace(data_dir=settings.data_dir, app_engine=make_engine(os.environ["EVAL_APP_DATABASE_URL"]))
    ref = reference(env)
    judge = Judge(settings.openrouter_api_key.get_secret_value(), settings.openrouter_base_url, JudgeConfig()) \
        if args.rejudge else None
    rejudged, cost, out = [], 0.0, []
    for a in attempts:
        case, rec = cases[a["case_id"]], {k: a[k] for k in REC_KEYS if k in a}
        checks, to_judge = run_checks(case, rec, *ref)
        jout = a.get("judge") or {}
        if a.get("judged"):
            gaps = ["no verdict"] if not jout.get("verdict") else missing(case, rec, to_judge, jout["verdict"])
            if gaps and judge:
                new = judge(case, rec, to_judge)
                cost += new["usage"].get("cost_usd", 0)
                rejudged.append({"attempt": f"{a['case_id']}#r{a['repeat']}", "before": gaps,
                                 "after": new.get("incomplete") if new.get("verdict") else ["no verdict"]})
                a["judge_previous"], jout = jout, new
                a["judge"] = new
            checks += judge_checks(case, rec, to_judge, jout)
        a |= {"checks": checks, "judge_effects": to_judge, "success": all(c["ok"] for c in checks)}
        out.append(a)
        flag = "PASS" if a["success"] else "FAIL " + ", ".join(c["id"] for c in checks if not c["ok"])[:120]
        print(f"r{a['repeat']} {a['case_id']:8} {flag}")
    (run / "attempts.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False, default=str) + "\n" for a in out),
                                        encoding="utf-8")
    manifest.setdefault("rescored", []).append({
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reason": args.reason,
        "git_sha": os.environ.get("GIT_SHA", settings.git_sha), "rejudged": rejudged,
        "rejudge_cost_usd": round(cost, 6), "original": "attempts.orig.jsonl"})
    (run / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    summary = summarize(out)
    (run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    title = run.name + " (пересчитан: см. manifest.rescored)"
    (run / "summary.md").write_text(render(summary, title), encoding="utf-8")
    print(render(summary, title))
    print(f"rejudged {len(rejudged)} attempts, judge cost ${cost:.5f}; original kept in {src}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
