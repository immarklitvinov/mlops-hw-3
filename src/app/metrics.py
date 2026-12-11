"""Measurements over finished agent requests (app.agent_requests + app.trace_spans).

Boundaries (what each number includes) are documented in README "Measurements"; the short form:
* ttft_user   accepted HTTP request -> first non-empty answer fragment handed to the SSE stream.
              Streamed requests only; requests that never showed model text (cancelled early,
              failed, limit before any text) are excluded from percentiles and counted separately.
* llm_first_text / llm_first_chunk   per LLM call, from sending the request to the first text /
              first chunk of any kind: provider + network, as observed by the app.
* duration    accepted -> result computed (commit and `done` excluded; commit timed separately).
* own         duration - LLM calls - retry pauses - tools - queue wait: the app's own overhead.
Cost: OpenRouter's reported cost when present, else tokens x configured price (marked).
"""
import json
from collections import Counter, defaultdict
from datetime import datetime

from sqlalchemy import Engine, text


def pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile; None for an empty list."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    return round(v[min(len(v) - 1, max(0, int(round(q / 100 * len(v) + 0.5)) - 1))], 1)


def summary(values: list[float]) -> dict:
    v = [x for x in values if x is not None]
    return {"n": len(v), "p50": pct(v, 50), "p95": pct(v, 95), "max": round(max(v), 1) if v else None,
            "mean": round(sum(v) / len(v), 1) if v else None}


def _share(n: int, total: int) -> float | None:
    return round(n / total, 4) if total else None


def compute(engine: Engine, since: datetime | None = None, request_ids: list[str] | None = None,
            price_meta: dict | None = None) -> dict:
    where, params = "TRUE", {}
    if request_ids is not None:
        where, params = "request_id = ANY(:ids)", {"ids": request_ids}
    elif since is not None:
        where, params = "started_at >= :since", {"since": since}
    with engine.connect() as c:
        rows = c.execute(text(
            f"SELECT request_id, conversation_id, state, reason, streamed, ttft_ms, llm_calls, llm_retries, "
            f"prompt_tokens, completion_tokens, cost_usd_estimated, cost_usd_reported, started_at, "
            f"details->'result'->'usage' AS usage FROM app.agent_requests "
            f"WHERE state <> 'running' AND {where} ORDER BY started_at"), params).mappings().all()
        ids = [r["request_id"] for r in rows]
        spans = c.execute(text(
            "SELECT trace_id, name, status, duration_ms, attributes FROM app.trace_spans "
            "WHERE trace_id = ANY(:ids) AND name IN ('llm.call', 'retrieval.search')"), {"ids": ids}).mappings().all()
        tools = c.execute(text("SELECT name, status, latency_ms FROM app.tool_calls WHERE request_id = ANY(:ids)"),
                          {"ids": ids}).all()
        span_where = "start_ts >= :since" if (request_ids is None and since is not None) else (
            "FALSE" if request_ids is not None else "TRUE")
        rejected = c.execute(text(
            f"SELECT attributes->>'nimbus.state' AS s, count(*) FROM app.trace_spans WHERE name = 'agent.request' "
            f"AND attributes->>'nimbus.state' IN ('overloaded', 'replayed', 'rejected') AND {span_where} GROUP BY 1"),
            params if span_where.startswith("start_ts") else {}).all()

    n = len(rows)
    rejected_by = {s: k for s, k in rejected}
    states = Counter(r["state"] for r in rows)
    reasons = defaultdict(Counter)
    for r in rows:
        if r["reason"]:
            reasons[r["state"]][r["reason"]] += 1
    usage = [r["usage"] if isinstance(r["usage"], dict) else json.loads(r["usage"] or "{}") for r in rows]

    streamed = [r for r in rows if r["streamed"]]
    ttft = [r["ttft_ms"] for r in streamed if r["ttft_ms"] is not None]
    no_text = Counter(r["state"] for r in streamed if r["ttft_ms"] is None)

    completed = [(r, u) for r, u in zip(rows, usage) if r["state"] == "completed"]
    parts = ("queue_wait", "history", "memory", "context", "llm", "llm_retry_wait", "tools", "retrieval", "own",
             "commit")
    breakdown = {p: summary([u.get("timings_ms", {}).get(p) for _, u in completed]) for p in parts}

    llm_spans = [s for s in spans if s["name"] == "llm.call"]
    attr = [s["attributes"] if isinstance(s["attributes"], dict) else json.loads(s["attributes"]) for s in llm_spans]
    llm_status = Counter(a.get("nimbus.llm.status", "unknown") for a in attr)

    tool_stats = {}
    by_tool = defaultdict(list)
    for name, status, latency in tools:
        by_tool[name].append((status, latency))
    for name, items in sorted(by_tool.items()):
        tool_stats[name] = summary([lat for _, lat in items]) | {
            "error_share": _share(sum(1 for st, _ in items if st != "ok"), len(items))}

    def cost(r) -> float:
        return float(r["cost_usd_reported"] if r["cost_usd_reported"] is not None else r["cost_usd_estimated"])

    by_conv = defaultdict(list)
    for r in rows:
        by_conv[r["conversation_id"]].append(r)
    scenario = [sum(cost(r) for r in rs) for rs in by_conv.values() if rs[-1]["state"] == "completed"]

    return {
        "window": {"requests": n, "first": rows[0]["started_at"].isoformat() if rows else None,
                   "last": rows[-1]["started_at"].isoformat() if rows else None},
        "outcomes": {
            "by_state": dict(states), "reasons": {k: dict(v) for k, v in reasons.items()},
            "share": {s: _share(states.get(s, 0), n) for s in ("completed", "limit_reached", "failed", "cancelled")},
            "requests_with_llm_retry_share": _share(sum(1 for r in rows if r["llm_retries"]), n),
            "llm_retries_total": sum(r["llm_retries"] for r in rows),
            "not_started": rejected_by,  # refused before any work: 503 overloaded, 404/409/422, idempotent replays
        },
        "latency_ms": {
            "ttft_user": summary(ttft) | {"streamed_requests": len(streamed),
                                          "excluded_no_model_text": dict(no_text),
                                          "non_streamed_requests": n - len(streamed)},
            "duration_all": summary([u.get("duration_ms") for u in usage]),
            "duration_completed": summary([u.get("duration_ms") for _, u in completed]),
            "breakdown_completed": breakdown,
            "llm_call": {"first_text": summary([a.get("nimbus.llm.first_text_ms") for a in attr]),
                         "first_chunk": summary([a.get("nimbus.llm.first_chunk_ms") for a in attr]),
                         "total": summary([a.get("nimbus.llm.latency_ms") for a in attr]),
                         "by_status": dict(llm_status)},
            "retrieval_search": summary([s["duration_ms"] for s in spans if s["name"] == "retrieval.search"]),
            "tools": tool_stats,
        },
        "per_request": {
            "llm_calls": summary([r["llm_calls"] for r in rows]),
            "prompt_tokens": summary([r["prompt_tokens"] for r in rows]),
            "completion_tokens": summary([r["completion_tokens"] for r in rows]),
            "total_tokens": summary([r["prompt_tokens"] + r["completion_tokens"] for r in rows]),
        },
        "cost_usd": {
            "currency": "USD", **(price_meta or {}),
            "per_request": summary([cost(r) for r in rows]) | {"total": round(sum(cost(r) for r in rows), 6)},
            "per_request_estimated": summary([float(r["cost_usd_estimated"]) for r in rows]),
            "requests_with_reported_cost": sum(1 for r in rows if r["cost_usd_reported"] is not None),
            "per_successful_scenario": summary(scenario) | {
                "definition": "sum over a conversation (all attempts, retries included) whose last request completed"},
            "note": "reported = OpenRouter usage.cost; when absent the local estimate (tokens x configured price) is used",
        },
    }


def render(m: dict) -> str:
    """Compact human-readable report (same numbers as the JSON)."""
    def fmt(s: dict) -> str:
        return f"n={s['n']} p50={s['p50']} p95={s['p95']} max={s['max']}"
    o, lat, pr, c = m["outcomes"], m["latency_ms"], m["per_request"], m["cost_usd"]
    lines = [f"requests: {m['window']['requests']}  ({m['window']['first']} .. {m['window']['last']})",
             f"states: {o['by_state']}  reasons: {o['reasons']}",
             f"shares: {o['share']}  with LLM retry: {o['requests_with_llm_retry_share']} "
             f"(retries total {o['llm_retries_total']})  not started: {o['not_started']}",
             f"TTFT to user (streamed): {fmt(lat['ttft_user'])}  excluded (no model text): "
             f"{lat['ttft_user']['excluded_no_model_text']}  non-streamed: {lat['ttft_user']['non_streamed_requests']}",
             f"duration all: {fmt(lat['duration_all'])}   completed: {fmt(lat['duration_completed'])}",
             "breakdown of completed requests (p50 ms): " + ", ".join(
                 f"{k}={v['p50']}" for k, v in lat["breakdown_completed"].items()),
             f"LLM call first text: {fmt(lat['llm_call']['first_text'])}  first chunk: "
             f"{fmt(lat['llm_call']['first_chunk'])}  total: {fmt(lat['llm_call']['total'])}  "
             f"status: {lat['llm_call']['by_status']}",
             f"retrieval.search: {fmt(lat['retrieval_search'])}"]
    lines += [f"tool {k}: {fmt(v)} errors={v['error_share']}" for k, v in lat["tools"].items()]
    lines += [f"per request: llm_calls mean={pr['llm_calls']['mean']} tokens in mean={pr['prompt_tokens']['mean']} "
              f"out mean={pr['completion_tokens']['mean']} total p95={pr['total_tokens']['p95']}",
              f"cost per request ({c['currency']}): mean={c['per_request']['mean']} p95={c['per_request']['p95']} "
              f"total={c['per_request']['total']}  reported for {c['requests_with_reported_cost']} requests",
              f"cost per successful scenario: mean={c['per_successful_scenario']['mean']} "
              f"n={c['per_successful_scenario']['n']}",
              f"prices: {c.get('price_input_usd_per_mtok')}/{c.get('price_output_usd_per_mtok')} USD per 1M in/out, "
              f"source: {c.get('price_source')}"]
    return "\n".join(lines)
