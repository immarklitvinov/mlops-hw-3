"""Read one trace back from app.trace_spans: a tree for people, JSON for the report."""
import json

from sqlalchemy import Engine, text

SHOW = ("nimbus.state", "nimbus.reason", "llm.model_name", "nimbus.llm.attempt", "nimbus.llm.status",
        "nimbus.llm.error_kind", "nimbus.llm.decision", "llm.token_count.prompt", "llm.token_count.completion",
        "nimbus.llm.first_text_ms", "nimbus.llm.first_chunk_ms", "nimbus.cost.source", "nimbus.cost.usd_reported",
        "nimbus.cost.usd_estimated", "tool.name", "nimbus.tool.status", "nimbus.tool.error_code",
        "nimbus.retrieval.evidence", "http.response.status_code", "nimbus.ttft_ms", "nimbus.delivery.retracts",
        "nimbus.delivery.ended_by", "nimbus.queue_wait_ms")


def load(engine: Engine, trace_id: str) -> list[dict]:
    with engine.connect() as c:
        rows = c.execute(text("SELECT * FROM app.trace_spans WHERE trace_id = :t ORDER BY start_ts, end_ts"),
                         {"t": trace_id}).mappings().all()
    out = []
    for r in rows:
        d = dict(r)
        d["start_ts"], d["end_ts"] = d["start_ts"].isoformat(), d["end_ts"].isoformat()
        out.append(d)
    return out


def tree(spans: list[dict]) -> str:
    if not spans:
        return "no spans for this id (unknown id, or spans not exported yet: retry in a few seconds)"
    children: dict[str | None, list[dict]] = {}
    ids = {s["span_id"] for s in spans}
    for s in spans:
        children.setdefault(s["parent_span_id"] if s["parent_span_id"] in ids else None, []).append(s)
    t0 = min(s["start_ts"] for s in spans)
    from datetime import datetime
    base = datetime.fromisoformat(t0)
    lines = [f"trace {spans[0]['trace_id']}"]

    def walk(parent: str | None, depth: int) -> None:
        for s in children.get(parent, []):
            at = (datetime.fromisoformat(s["start_ts"]) - base).total_seconds() * 1000
            attrs = s["attributes"] if isinstance(s["attributes"], dict) else json.loads(s["attributes"])
            shown = " ".join(f"{k.split('.', 1)[-1]}={attrs[k]}" for k in SHOW if k in attrs)
            err = f" ERROR({s['status_message']})" if s["status"] == "ERROR" else ""
            lines.append(f"{'  ' * depth}+{at:8.1f}ms {s['duration_ms']:8.1f}ms  {s['name']}{err}  {shown}")
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    return "\n".join(lines)
