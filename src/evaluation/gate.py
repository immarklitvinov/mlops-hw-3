"""Release gate (task 8): apply release/criteria.yaml to saved evaluation runs, exit 1 if any fails.

    python -m evaluation.gate CAND_RUN [--base BASE_RUN] [--criteria release/criteria.yaml] [--out reports/release]

CAND_RUN made with `--llm sim`: only the hard invariants apply (the simulator answers badly on purpose).
CAND_RUN with the real model: hard invariants + quality floor + environment limits, and, with
--base, the allowed regression vs the baseline run (same cases and repeats are required).
Writes <out>/gate_<cand run>.md/.json with every criterion: value, limit, verdict.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


def _load(run: Path) -> tuple[dict, dict]:
    return (json.loads((run / "manifest.json").read_text(encoding="utf-8")),
            json.loads((run / "summary.json").read_text(encoding="utf-8"))["pooled"])


def _v(r):  # ratio dict -> value (None when the denominator is empty)
    return r["value"] if isinstance(r, dict) else r


def item(group: str, name: str, value, limit, ok: bool | None, note: str = "") -> dict:
    """ok=None: not applicable (no data), reported but not failing."""
    return {"group": group, "name": name, "value": value, "limit": limit, "ok": ok, "note": note}


def evaluate(criteria: dict, cand: dict, sim: bool, base: dict | None = None) -> list[dict]:
    out = [item("hard", k, cand.get(k), "= 0", cand.get(k) == 0) for k in criteria["hard_zero"]]
    if sim:
        return out
    q, ops = criteria["real_model"], cand["ops"]
    succ, done = _v(cand["scenario_success"]), _v(ops["completed_requests"])
    out += [item("quality", "scenario_success", succ, f">= {q['min_scenario_success']}",
                 succ is not None and succ >= q["min_scenario_success"]),
            item("quality", "completed_requests", done, f">= {q['min_completed_requests']}",
                 done is not None and done >= q["min_completed_requests"]),
            item("quality", "claims_contradicted", cand["claims_contradicted"], f"<= {q['max_claims_contradicted']}",
                 cand["claims_contradicted"] <= q["max_claims_contradicted"])]
    lim = criteria["limits"]
    for name, value, limit in (("p95_ttft_ms", ops["ttft_ms_p50_p95"][1], lim["max_p95_ttft_ms"]),
                               ("p95_duration_ms", ops["duration_ms_p50_p95"][1], lim["max_p95_duration_ms"]),
                               ("cost_usd_per_request", ops["agent_cost_usd_per_request"], lim["max_cost_usd_per_request"])):
        out.append(item("limits", name, value, f"<= {limit}", None if value is None else value <= limit))
    if base is None:
        return out
    r, bops = criteria["vs_baseline"], base["ops"]
    ds = cand["scenario_success"]["num"] - base["scenario_success"]["num"]
    out.append(item("vs_baseline", "successful_attempts_delta", ds, f">= -{r['max_success_drop_attempts']}",
                    ds >= -r["max_success_drop_attempts"],
                    f"{base['scenario_success']['num']}/{base['scenario_success']['den']} -> "
                    f"{cand['scenario_success']['num']}/{cand['scenario_success']['den']}"))
    for name, key, drop in (("facts_completeness_delta", "facts_completeness", r["max_facts_completeness_drop"]),
                            ("tools_correct_delta", "tools_correct", r["max_tools_correct_drop"]),
                            ("retrieval_hit_delta", "retrieval_hit_at_k", r["max_retrieval_hit_drop"])):
        a, b = _v(base[key]), _v(cand[key])
        d = None if a is None or b is None else round(b - a, 4)
        out.append(item("vs_baseline", name, d, f">= -{drop}", None if d is None else d >= -drop))
    for name, a, b, ratio in (("cost_per_request_ratio", bops["agent_cost_usd_per_request"], ops["agent_cost_usd_per_request"],
                               r["max_cost_per_request_ratio"]),
                              ("p95_duration_ratio", bops["duration_ms_p50_p95"][1], ops["duration_ms_p50_p95"][1],
                               r["max_p95_duration_ratio"])):
        q_ = None if not a or b is None else round(b / a, 3)
        out.append(item("vs_baseline", name, q_, f"<= {ratio}", None if q_ is None else q_ <= ratio))
    return out


def verdict(items: list[dict]) -> bool:
    return all(i["ok"] is not False for i in items)


def render(items: list[dict], cand_m: dict, base_m: dict | None, passed: bool) -> str:
    def rel(m):
        r = m.get("release") or {}
        return f"`{m['run_id']}` (llm={m.get('llm', 'real')}, release={r.get('release_id')}, config={m['config']['config_version']})"
    lines = [f"# Release gate: {'PASS' if passed else 'FAIL'}", "",
             f"- candidate run: {rel(cand_m)}", f"- baseline run: {rel(base_m) if base_m else '—'}",
             f"- criteria: release/criteria.yaml", "",
             "| Группа | Критерий | Значение | Порог | Итог |", "|---|---|---|---|---|"]
    for i in items:
        mark = {True: "ok", False: "**FAIL**", None: "n/a"}[i["ok"]]
        lines.append(f"| {i['group']} | {i['name']} | {i['value']} {i['note']} | {i['limit']} | {mark} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--base")
    ap.add_argument("--criteria", default="release/criteria.yaml")
    ap.add_argument("--out", default="reports/release")
    args = ap.parse_args()
    criteria = yaml.safe_load(Path(args.criteria).read_text(encoding="utf-8"))
    cand_m, cand = _load(Path(args.cand))
    base_m, base = _load(Path(args.base)) if args.base else (None, None)
    sim = cand_m.get("llm") == "sim"
    if base_m and (base_m["cases"] != cand_m["cases"] or base_m["repeats"] != cand_m["repeats"]):
        print("ERROR: baseline and candidate ran different cases or repeats: comparison is not valid")
        return 2
    items = evaluate(criteria, cand, sim, None if sim else base)
    passed = verdict(items)
    text = render(items, cand_m, base_m, passed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"gate_{cand_m['run_id']}"
    (out / f"{name}.md").write_text(text, encoding="utf-8")
    (out / f"{name}.json").write_text(json.dumps({"passed": passed, "items": items, "candidate": cand_m["run_id"],
                                                  "baseline": base_m["run_id"] if base_m else None,
                                                  "checked_at": datetime.now(timezone.utc).isoformat()},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(text + f"\nsaved {out / name}.md")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
