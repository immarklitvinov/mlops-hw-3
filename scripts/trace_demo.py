"""Four reference traces for the report, on the live stack with the REAL model (~4-6 LLM calls).

    make traces-demo        (needs FAULTS_ENABLED=true for scenario 3)

1 normal      a plain answer from the knowledge base (search_knowledge)
2 tools       several tools in one request (get_account + get_service_status)
3 recovery    an injected 429, then a stream cut after the first fragment: retry + retract
4 cancelled   the client closes the stream after the first answer fragment

Every scenario is streamed (SSE) like a real client; the trees and JSON exports land in
reports/traces/ (one <scenario>_<request_id>.json + .txt each) plus reports/traces/demo.json.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_client as api  # noqa: E402

OUT = Path("reports/traces")
COMPOSE = os.environ.get("COMPOSE", "docker compose").split()

SCENARIOS = [
    ("1_normal", "Можно загрузить файл 800 МиБ на Team?", None, False),
    ("2_tools", "Есть ли сейчас проблема с загрузкой у нас?", None, False),
    ("3_recovery", "Сколько дней хранится корзина на Team?", [("llm_rate_limit", 1), ("llm_stream_cut", 1)], False),
    ("4_cancelled", "Подробно объясни, как работает история версий файлов на Team.", None, True),
]


def run(name: str, question: str, faults, cancel: bool) -> dict:
    if faults:
        for fault, count in faults:
            status, body = api.fault("arm", fault, count)
            if status != 200:
                raise SystemExit(f"{name}: {body['detail']}")
    request_id, events, done = None, [], None
    stream = api.stream_chat("alice", question, None, None)
    for event, data in stream:
        events.append(event)
        if event == "http_error":
            raise SystemExit(f"{name}: HTTP {data['status']} {data['detail']}")
        if event == "request":
            request_id = data["request_id"]
        if event == "delta" and cancel:
            stream.close()  # closes the connection: the server must cancel the request
            break
        if event == "done":
            done = data
    if faults:
        api.fault("reset")
    seq = " ".join(e for i, e in enumerate(events) if i == 0 or e != events[i - 1])
    print(f"{name:12} request_id={request_id} state={done['state'] if done else 'client closed'} events: {seq}")
    return {"scenario": name, "question": question, "request_id": request_id,
            "faults": faults, "client_cancelled": cancel, "state": done["state"] if done else None}


def export(item: dict) -> None:
    base = OUT / f"{item['scenario']}_{item['request_id']}"
    for flag, suffix in (([], ".txt"), (["--json"], ".json")):
        r = subprocess.run([*COMPOSE, "exec", "-T", "app", "python", "-m", "scripts.trace", *flag, item["request_id"]],
                           capture_output=True, text=True, check=True)
        base.with_suffix(suffix).write_text(r.stdout, encoding="utf-8")
    print(base.with_suffix(".txt").read_text(encoding="utf-8"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = [run(*s) for s in SCENARIOS]
    time.sleep(6)  # spans are exported in background batches (every ~5 s)
    for item in results:
        export(item)
    (OUT / "demo.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved to {OUT}/; open in Phoenix: http://127.0.0.1:6006 (project nimbusdesk), search by trace id")


if __name__ == "__main__":
    main()
