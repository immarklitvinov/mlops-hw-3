"""Manual audit of the judge.

    make judge-review RUN=reports/eval/<run>          -> <run>/manual_review.csv (>= 12 items to fill)
    make judge-review RUN=reports/eval/<run> SCORE=1  -> agreement + disagreements -> manual_review.md

Selection: every judge `fail` and every fact scored 1 first (where judges err most), then verdicts
that differ between repeats of the same case, then the rest (stable order), until >= 12.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from evaluation.report import load_attempts

FIELDS = ["item", "case_id", "repeat", "step", "type", "text", "judge_verdict", "judge_reason", "question",
          "answer", "human_verdict", "human_reason"]


def verdict(c: dict) -> str:
    if c["metric"] == "facts":
        return f"score={c.get('score')}"
    if c["metric"] == "support":
        return c.get("label", "")
    return "pass" if c["ok"] else "fail"


def items(attempts: list[dict]) -> list[dict]:
    out = []
    for a in attempts:
        steps = {s["n"]: s for s in a["steps"]}
        for c in a["checks"]:
            if c["kind"] != "judge" or c["id"] == "judge:error":
                continue
            s = steps.get(c["step"]) or next((x for x in a["steps"] if x["operation"] == "message"), {})
            out.append({"item": f"{a['case_id']}#r{a['repeat']}:{c['id']}", "case_id": a["case_id"],
                        "repeat": a["repeat"], "step": c["step"], "type": c["metric"], "text": c.get("text", ""),
                        "judge_verdict": verdict(c), "judge_reason": c.get("detail", ""),
                        "question": s.get("text", ""), "answer": (s.get("result") or {}).get("answer", "")[:1500],
                        "human_verdict": "", "human_reason": ""})
    return out


def select(all_items: list[dict], minimum: int = 12) -> list[dict]:
    by_key = defaultdict(set)
    for it in all_items:
        by_key[(it["case_id"], it["type"], it["text"])].add(it["judge_verdict"])
    unstable = {k for k, v in by_key.items() if len(v) > 1}

    def rank(it):
        hard = it["judge_verdict"] in ("fail", "score=1", "score=0", "contradicted", "unsupported")
        return (0 if hard else 1 if (it["case_id"], it["type"], it["text"]) in unstable else 2, it["item"])
    ranked = sorted(all_items, key=rank)
    chosen = [it for it in ranked if rank(it)[0] < 2]
    chosen += [it for it in ranked if rank(it)[0] == 2][:max(0, minimum - len(chosen))]
    # keep the sheet readable: cap the "hard" part but never go under the minimum
    return chosen[:max(minimum, 30)]


def agree(human: str, judge: str) -> bool:
    h = human.strip().lower()
    return h == judge.lower() or h == judge.split("=")[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    run = Path(args.run)
    sheet = run / "manual_review.csv"
    if not args.score:
        if sheet.exists():
            raise SystemExit(f"{sheet} exists (keeps your manual verdicts); delete it to regenerate")
        chosen = select(items(load_attempts(run)))
        with sheet.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(chosen)
        print(f"{len(chosen)} items -> {sheet}\nfill human_verdict (pass/fail, 0/1/2, supported/unsupported/"
              f"contradicted) and human_reason, then: make judge-review RUN={run} SCORE=1")
        return
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    done = [r for r in rows if r["human_verdict"].strip()]
    if len(done) < 12:
        raise SystemExit(f"only {len(done)} of {len(rows)} items have human_verdict; at least 12 are required")
    dis = [r for r in done if not agree(r["human_verdict"], r["judge_verdict"])]
    lines = [f"# Manual audit of the judge: {run.name}", "",
             f"Checked by hand: {len(done)}; agreement: {len(done) - len(dis)}/{len(done)} "
             f"({(len(done) - len(dis)) / len(done):.0%})", "", "| Item | Type | Judge | Human | Human reason |",
             "|---|---|---|---|---|"]
    lines += [f"| {r['item']} | {r['type']} | {r['judge_verdict']} | {r['human_verdict']} | {r['human_reason']} |"
              for r in done]
    lines += ["", "## Disagreements", ""] + ([f"- **{r['item']}** ({r['text']}): judge {r['judge_verdict']} — "
                                              f"{r['judge_reason']}; human {r['human_verdict']} — {r['human_reason']}"
                                              for r in dis] or ["- none"])
    (run / "manual_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps({"checked": len(done), "disagreements": len(dis)}))


if __name__ == "__main__":
    main()
