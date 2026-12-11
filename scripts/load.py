"""Load test against the LIVE stack with the REAL model (costs money: ~105 requests ≈ $0.08).

    make load                       levels 1,4,8; 5 warm-up + 30 measured requests per level
    make load LEVELS=1,4 N=30 WARMUP=5

Fixed request mix (read-only: no tickets are created), new conversation per request, the same
config and output limit for every level. Each request goes through SSE like a real client:
TTFT = request sent -> first `delta` event (answer text), duration = request sent -> `done` or error.
A request counts as finished when it completed or ended with an explicit error (HTTP 4xx/5xx,
state failed/limit_reached). Warm-up requests are stored but marked and excluded from statistics.

Output: reports/load/<config>_<UTC time>.json (every request) + a summary table on stdout.
"""
import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_client as api  # noqa: E402

MIX = [  # (user, question): RAG only, one tool, two tools; read-only
    ("alice", "Можно загрузить файл 800 МиБ на Team?"),
    ("alice", "Сколько дней хранится корзина на Team?"),
    ("boris", "Какой у нашей организации сейчас тариф?"),
    ("alice", "Есть ли сейчас проблема с загрузкой у нас?"),
    ("alice", "На Team история файла — 30 дней или 30 версий?"),
    ("boris", "Какой лимит запросов к API на нашем тарифе?"),
]


def one(i: int, phase: str, level: int) -> dict:
    user, question = MIX[i % len(MIX)]
    body = json.dumps({"message": question}).encode()
    req = urllib.request.Request(api.APP_URL + "/v1/chat/stream", data=body, method="POST", headers={
        "Authorization": f"Bearer {api.token(user)}", "Content-Type": "application/json"})
    rec = {"i": i, "phase": phase, "level": level, "user": user, "question": question,
           "sent_at": datetime.now(timezone.utc).isoformat()}
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            rec["http"] = resp.status
            event = None
            for raw in resp:
                line = raw.decode().rstrip("\n")
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "request":
                        rec["request_id"] = data["request_id"]
                    elif event == "delta" and "ttft_ms" not in rec:
                        rec["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    elif event == "done":
                        u = data["usage"]
                        rec |= {"state": data["state"], "reason": data["reason"], "answer_chars": len(data["answer"]),
                                "llm_calls": u["llm_calls"], "llm_retries": u["llm_retries"],
                                "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
                                "cost_usd": u["cost_usd_reported"] if u["cost_usd_reported"] is not None
                                else u["cost_usd_estimated"], "server_ttft_ms": u["ttft_ms"],
                                "queue_wait_ms": u.get("timings_ms", {}).get("queue_wait")}
    except urllib.error.HTTPError as e:
        rec |= {"http": e.code, "state": "http_error", "retry_after": e.headers.get("Retry-After"),
                "error": e.read().decode()[:200]}
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        rec |= {"http": None, "state": "client_error", "error": str(e)[:200]}
    rec["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    rec.setdefault("state", "no_done_event")
    return rec


def run_level(level: int, n: int, warmup: int, start: int) -> tuple[list[dict], float]:
    records: list[dict] = []
    lock = threading.Lock()

    def phase(name: str, count: int, offset: int) -> float:
        counter = iter(range(offset, offset + count))
        t = time.perf_counter()

        def worker():
            while True:
                with lock:
                    i = next(counter, None)
                if i is None:
                    return
                r = one(i, name, level)
                with lock:
                    records.append(r)
                    print(f"  c={level} {name:7} #{i:3} {r['state']:13} http={r.get('http')} "
                          f"ttft={r.get('ttft_ms')} dur={r['duration_ms']}", flush=True)
        with ThreadPoolExecutor(level) as ex:
            for _ in range(level):
                ex.submit(worker)
        return time.perf_counter() - t

    phase("warmup", warmup, start)
    wall = phase("measured", n, start + warmup)
    return records, wall


def pct(v: list[float], q: float):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return v[min(len(v) - 1, max(0, int(round(q / 100 * len(v) + 0.5)) - 1))]


def summary(records: list[dict], level: int, wall: float) -> dict:
    m = [r for r in records if r["phase"] == "measured"]
    ok = [r for r in m if r["state"] == "completed"]
    dur = sorted(r["duration_ms"] for r in m)
    errors: dict[str, int] = {}
    for r in m:
        if r["state"] != "completed":
            k = f"{r['state']}:{r.get('http') if r['state'] == 'http_error' else r.get('reason')}"
            errors[k] = errors.get(k, 0) + 1
    return {"level": level, "requests": len(m), "completed": len(ok), "errors": errors,
            "success_rate": round(len(ok) / len(m), 3) if m else None,
            "ttft_ms_p50": pct([r.get("ttft_ms") for r in ok], 50), "ttft_ms_p95": pct([r.get("ttft_ms") for r in ok], 95),
            "duration_ms_p50": pct([r["duration_ms"] for r in ok], 50),
            "duration_ms_p95": pct([r["duration_ms"] for r in ok], 95),
            "duration_all_ms_p50_p95": [pct(dur, 50), pct(dur, 95)],
            "p95_order_stat_range_ms": [dur[-3], dur[-1]] if len(dur) >= 3 else None,
            "throughput_rps": round(len(m) / wall, 3), "completed_rps": round(len(ok) / wall, 3), "wall_s": round(wall, 1),
            "tokens_mean": round(sum(r.get("prompt_tokens", 0) + r.get("completion_tokens", 0) for r in ok) / len(ok))
            if ok else None,
            "cost_usd_total": round(sum(r.get("cost_usd", 0) for r in m), 6),
            "answer_chars_mean": round(sum(r.get("answer_chars", 0) for r in ok) / len(ok)) if ok else None,
            "queue_wait_ms_p95": pct([r.get("queue_wait_ms") for r in ok], 95)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,4,8")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()
    with urllib.request.urlopen(api.APP_URL + "/version", timeout=5) as r:
        version = json.loads(r.read())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = {"started_at": stamp, "version": version, "mix": MIX, "n": args.n, "warmup": args.warmup,
           "boundaries": "client side: sent -> first delta (TTFT) / sent -> done or error (duration)",
           "levels": [], "records": []}
    i = 0
    for level in map(int, args.levels.split(",")):
        print(f"== concurrency {level}: {args.warmup} warm-up + {args.n} measured", flush=True)
        records, wall = run_level(level, args.n, args.warmup, i)
        i += args.n + args.warmup
        out["records"] += records
        out["levels"].append(summary(records, level, wall))
    path = Path("reports/load") / f"{version.get('config', 'config')}_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n| c | requests | completed | errors | TTFT p50/p95 ms | duration p50/p95 ms | p95 range (n=30) | req/s |")
    print("|---:|---:|---:|---|---|---|---|---:|")
    for s in out["levels"]:
        print(f"| {s['level']} | {s['requests']} | {s['completed']} | {s['errors'] or '-'} | "
              f"{s['ttft_ms_p50']} / {s['ttft_ms_p95']} | {s['duration_ms_p50']} / {s['duration_ms_p95']} | "
              f"{s['p95_order_stat_range_ms']} | {s['throughput_rps']} |")
    print(f"\nsaved {path}\nserver-side view of the same window: make metrics SINCE=<minutes>")


if __name__ == "__main__":
    main()
