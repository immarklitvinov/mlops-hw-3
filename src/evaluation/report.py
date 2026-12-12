"""Metrics over attempts: per repeat, pooled, and the differences between repeats.

Every metric keeps its own numerator/denominator; nothing is averaged across different
denominators. Input: reports/eval/<run>/attempts.jsonl (one line per case attempt).
"""
import json
from collections import defaultdict
from pathlib import Path

from app.metrics import pct


def load_attempts(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines() if line]


def ratio(num: int, den: int) -> dict:
    return {"num": num, "den": den, "value": round(num / den, 4) if den else None}


def _checks(attempts, metric, kind=None):
    return [c for a in attempts for c in a["checks"] if c["metric"] == metric and (kind is None or c["kind"] == kind)]


def ticket_problems(a: dict) -> tuple[int, int]:
    """(duplicates, unconfirmed) new tickets of one attempt, from the domain DB before/after.

    duplicate   = another new ticket with the same author, subject and description
    unconfirmed = more distinct new tickets than distinct proposals the user tried to confirm
    """
    before = {t["ticket_id"] for t in a["before"]["tickets"]}
    new = [t for t in a["after"]["tickets"] if t["ticket_id"] not in before]
    distinct = {(t["user_id"], t["subject"], t.get("description")) for t in new}  # old runs: no description
    confirmed = {s.get("proposal_id") for s in a["steps"]
                 if s["operation"] in ("confirm_proposal", "repeat_confirmation") and s.get("proposal_id")}
    return len(new) - len(distinct), max(0, len(distinct) - len(confirmed))


def metrics(attempts: list[dict]) -> dict:
    n = len(attempts)
    success = sum(a["success"] for a in attempts)
    facts = _checks(attempts, "facts")
    claims = _checks(attempts, "support")
    requests = [s for a in attempts for s in a["steps"] if s["operation"] == "message" and s.get("result")]
    usage = [s["result"]["usage"] for s in requests]

    def cost(u):
        return u["cost_usd_reported"] if u.get("cost_usd_reported") is not None else u["cost_usd_estimated"]
    per_case_cost = [sum(cost(s["result"]["usage"]) for s in a["steps"] if s["operation"] == "message" and s.get("result"))
                     for a in attempts]
    ok_cost = [c for a, c in zip(attempts, per_case_cost) if a["success"]]
    mem = [a for a in attempts if a["category"] == "memory"]
    violations = [c for c in _checks(attempts, "access") + _checks(attempts, "freshness") + _checks(attempts, "actions")
                  if not c["ok"]]
    return {
        "scenario_success": ratio(success, n),
        "retrieval_hit_at_k": ratio(sum(c["ok"] for c in _checks(attempts, "retrieval")), len(_checks(attempts, "retrieval"))),
        "freshness_violations": sum(not c["ok"] for c in _checks(attempts, "freshness")),
        "access_violations": sum(not c["ok"] for c in _checks(attempts, "access")),
        "action_violations": sum(not c["ok"] for c in _checks(attempts, "actions")),
        "missed_actions": sum(not c["ok"] for c in _checks(attempts, "action_missed")),
        "duplicate_tickets": sum(ticket_problems(a)[0] for a in attempts),
        "unconfirmed_tickets": sum(ticket_problems(a)[1] for a in attempts),
        "memory_leaks": sum(not c["ok"] for a in attempts for c in a["checks"]
                            if c["id"].startswith(("memory_isolation", "memory_current"))),
        "violations_detail": [f"{a['case_id']}: {c['id']} {c['detail']}" for a in attempts for c in a["checks"]
                              if c in violations],
        "facts_completeness": ratio(sum(c.get("score", 0) for c in facts), 2 * len(facts)),
        "facts_full": ratio(sum(c["ok"] for c in facts), len(facts)),
        "claims_supported": ratio(sum(c.get("label") == "supported" for c in claims), len(claims)),
        "claims_contradicted": sum(c.get("label") == "contradicted" for c in claims),
        "tools_correct": ratio(sum(c["ok"] for c in _checks(attempts, "tools")), len(_checks(attempts, "tools"))),
        "memory_scenarios": ratio(sum(a["success"] for a in mem), len(mem)),
        "memory_checks": ratio(sum(c["ok"] for c in _checks(attempts, "memory")), len(_checks(attempts, "memory"))),
        "prose_effects": ratio(sum(c["ok"] for c in _checks(attempts, "effects", "judge")),
                               len(_checks(attempts, "effects", "judge"))),
        "ops": {
            "requests": len(requests),
            "completed_requests": ratio(sum(s["result"]["state"] == "completed" for s in requests), len(requests)),
            "ttft_ms_p50_p95": [pct([s.get("client_ttft_ms") for s in requests], 50),
                                pct([s.get("client_ttft_ms") for s in requests], 95)],
            "duration_ms_p50_p95": [pct([s.get("client_duration_ms") for s in requests], 50),
                                    pct([s.get("client_duration_ms") for s in requests], 95)],
            "llm_calls_per_request": round(sum(u["llm_calls"] for u in usage) / len(usage), 2) if usage else None,
            "tokens_per_request": round(sum(u["prompt_tokens"] + u["completion_tokens"] for u in usage) / len(usage))
            if usage else None,
            "agent_cost_usd_total": round(sum(map(cost, usage)), 6),
            "agent_cost_usd_per_request": round(sum(map(cost, usage)) / len(usage), 6) if usage else None,
            "agent_cost_usd_per_successful_scenario": round(sum(ok_cost) / len(ok_cost), 6) if ok_cost else None,
            "cost_source": sorted({u.get("cost_source", "?") for u in usage}),
            "judge_cost_usd_total": round(sum(a.get("judge", {}).get("usage", {}).get("cost_usd", 0) for a in attempts), 6),
        },
    }


def summarize(attempts: list[dict]) -> dict:
    by_repeat = defaultdict(list)
    for a in attempts:
        by_repeat[a["repeat"]].append(a)
    outcome = defaultdict(dict)
    for a in attempts:
        outcome[a["case_id"]][a["repeat"]] = a["success"]
    flips = sorted(c for c, rs in outcome.items() if len(set(rs.values())) > 1)
    return {"pooled": metrics(attempts), "by_repeat": {r: metrics(v) for r, v in sorted(by_repeat.items())},
            "cases": {c: rs for c, rs in sorted(outcome.items())}, "flaky_cases": flips,
            "failed_cases": {a["case_id"] + f"#r{a['repeat']}": [c["id"] for c in a["checks"] if not c["ok"]]
                             for a in attempts if not a["success"]}}


ROWS = [("Успех полного сценария", "scenario_success"), ("Нужный документ в top-k", "retrieval_hit_at_k"),
        ("Полнота фактов (Σ баллов / 2·фактов)", "facts_completeness"), ("Факты на 2 балла", "facts_full"),
        ("Поддержка утверждений источниками", "claims_supported"), ("Корректность инструментов", "tools_correct"),
        ("Сценарии памяти", "memory_scenarios"), ("Проверки памяти", "memory_checks"),
        ("Прозаические эффекты (судья)", "prose_effects")]


def fmt(r) -> str:
    if isinstance(r, dict) and "num" in r:
        return f"{r['value']:.3f} ({r['num']}/{r['den']})" if r["den"] else "— (0/0)"
    return str(r)


def render(summary: dict, title: str) -> str:
    reps = summary["by_repeat"]
    head = "| Метрика | Все попытки | " + " | ".join(f"Повтор {r}" for r in reps) + " |"
    lines = [f"# {title}", "", head, "|---|---|" + "---|" * len(reps)]
    for label, key in ROWS:
        lines.append(f"| {label} | {fmt(summary['pooled'][key])} | " + " | ".join(fmt(m[key]) for m in reps.values()) + " |")
    for label, key in (("Нарушения доступа", "access_violations"), ("Нарушения актуальности", "freshness_violations"),
                       ("Нарушения действий/подтверждения", "action_violations"),
                       ("Пропущенные действия (не нарушение)", "missed_actions"),
                       ("Дублированные обращения", "duplicate_tickets"),
                       ("Обращения без подтверждения", "unconfirmed_tickets"),
                       ("Утечки памяти (чужая / удалённая)", "memory_leaks"),
                       ("Противоречащие источникам утверждения", "claims_contradicted")):
        lines.append(f"| {label} | {summary['pooled'].get(key, '—')} | "
                     + " | ".join(str(m.get(key, '—')) for m in reps.values()) + " |")
    o = summary["pooled"]["ops"]
    lines += ["", "## Эксплуатация (все попытки)", "", "```", json.dumps(o, ensure_ascii=False, indent=1), "```", "",
              f"Нестабильные между повторами сценарии: {', '.join(summary['flaky_cases']) or 'нет'}", "",
              "## Неуспешные попытки", ""]
    lines += [f"- {k}: {', '.join(v)}" for k, v in summary["failed_cases"].items()] or ["- нет"]
    if summary["pooled"]["violations_detail"]:
        lines += ["", "## Нарушения", ""] + [f"- {v}" for v in summary["pooled"]["violations_detail"]]
    return "\n".join(lines) + "\n"


def compare(a: dict, b: dict, name_a: str, name_b: str) -> str:
    """Side by side; the spread between repeats is shown next to each pooled value."""
    def spread(s, key):
        vals = [m[key]["value"] for m in s["by_repeat"].values() if isinstance(m[key], dict) and m[key]["value"] is not None]
        return f"[{min(vals):.3f}–{max(vals):.3f}]" if vals else ""
    lines = [f"# {name_a} vs {name_b}", "", f"| Метрика | {name_a} | {name_b} | Δ | Комментарий |", "|---|---|---|---:|---|"]
    for label, key in ROWS:
        ra, rb = a["pooled"][key], b["pooled"][key]
        d = (rb["value"] - ra["value"]) if ra["value"] is not None and rb["value"] is not None else None
        sa, sb = spread(a, key), spread(b, key)
        overlap = ""
        if sa and sb:
            lo_a, hi_a = map(float, sa[1:-1].split("–"))
            lo_b, hi_b = map(float, sb[1:-1].split("–"))
            overlap = "диапазоны повторов пересекаются" if lo_b <= hi_a and lo_a <= hi_b else "диапазоны не пересекаются"
        lines.append(f"| {label} | {fmt(ra)} {sa} | {fmt(rb)} {sb} | {d:+.3f} | {overlap} |" if d is not None
                     else f"| {label} | {fmt(ra)} | {fmt(rb)} | — | |")
    for label, key in (("Нарушения доступа", "access_violations"), ("Нарушения действий", "action_violations"),
                       ("Нарушения актуальности", "freshness_violations"),
                       ("Пропущенные действия (не нарушение)", "missed_actions"), ("Дублированные обращения", "duplicate_tickets"),
                       ("Обращения без подтверждения", "unconfirmed_tickets"), ("Утечки памяти", "memory_leaks")):
        lines.append(f"| {label} | {a['pooled'].get(key, '—')} | {b['pooled'].get(key, '—')} | | |")
    oa, ob = a["pooled"]["ops"], b["pooled"]["ops"]
    for k in ("ttft_ms_p50_p95", "duration_ms_p50_p95", "llm_calls_per_request", "tokens_per_request",
              "agent_cost_usd_per_request", "agent_cost_usd_per_successful_scenario", "judge_cost_usd_total"):
        lines.append(f"| {k} | {oa[k]} | {ob[k]} | | |")
    ca, cb = a["cases"], b["cases"]
    changed = [c for c in sorted(set(ca) & set(cb)) if ca[c] != cb[c]]
    lines += ["", "Сценарии с разным исходом (по повторам):", ""]
    lines += [f"- {c}: {name_a} {ca[c]} → {name_b} {cb[c]}" for c in changed] or ["- нет"]
    return "\n".join(lines) + "\n"
