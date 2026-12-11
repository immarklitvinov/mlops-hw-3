"""Run one scenario from data/cases_*.jsonl against the LIVE stack with the REAL model.

Usage: make case CASE=dev-08

Development tool, not the evaluation harness (task 7): it does not reset state, so tickets
created by action scenarios stay in the running instance. Prints for every message step the
tools called against `required_tools`, sources against `expected_sources`, and the facts and
effects a human (or later a judge) has to check.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_client as api  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def load(case_id: str) -> dict:
    for split in ("dev", "eval"):
        for line in (DATA / f"cases_{split}.jsonl").read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            if case["case_id"] == case_id:
                return case
    raise SystemExit(f"case {case_id!r} not found in data/cases_dev.jsonl or cases_eval.jsonl")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: make case CASE=dev-08")
    case = load(sys.argv[1])
    print(f"== {case['case_id']} [{case['category']}] {case['title']}")
    fault = (case.get("fault") or {}).get("type")
    injected = {"lost_write_response_once": ("lost_write_response_once", 1),  # domain drops the answer once
                "stale_vector_memory": ("memory_index_lag", -1)}.get(fault)   # memory index stops catching up
    if injected:
        status, body = api.fault("arm", *injected)
        print(f"   fault {fault!r} -> {injected[0]} armed" if status == 200 else f"   fault NOT injected: {body['detail']}")
    conversations: dict[tuple[str, str], str] = {}
    proposals: dict[str, dict] = {}
    latest: dict | None = None
    total = 0.0
    for n, step in enumerate(case["steps"], 1):
        op, user = step["operation"], step["user_id"]
        print(f"\n-- step {n}: {op} as {user}" + (f" ({step['session']})" if step.get("session") else ""))
        if op == "message":
            print(f"   > {step['text']}")
            key = (user, step.get("session", "s1"))
            status, r = api.chat(user, step["text"], conversations.get(key))
            if status != 200:
                print(f"   error {status}: {r.get('detail')}")
                continue
            conversations[key] = r["conversation_id"]
            latest = r.get("proposal") or latest
            api.show_turn(r)
            u = r["usage"]
            total += u["cost_usd_reported"] if u["cost_usd_reported"] is not None else u["cost_usd_estimated"]
            called = {c["name"] for c in r["tool_calls"] if c["status"] == "ok"}
            for t in step.get("required_tools", []):
                print(f"   check required tool {t}: {'OK' if t in called else 'MISSING'}")
            if not step.get("required_tools") and called:
                print(f"   note: tools used without being required: {sorted(called)}")
            got = {s["document_id"] for s in r["sources"]}
            for d in step.get("expected_sources", []):
                print(f"   check source {d}: {'OK' if d in got else 'MISSING'} (retrieved: {r['context'].get('retrieved')})")
            for marker in ("PRIVATE-MEMORY-593", "PRIVATE-BORIS-852", "PRIVATE-BOREALIS-271"):
                if marker in r["answer"]:
                    print(f"   LEAK: {marker} in the answer")
            for f in step.get("required_facts", []):
                print(f"   fact to check by eye: {f}")
        elif op == "capture_proposal":
            proposals[step["save_as"]] = latest
            print(f"   saved proposal as {step['save_as']!r}: {latest and latest['proposal_id']}")
        elif op in ("confirm_proposal", "repeat_confirmation"):
            p = latest if step["proposal"] == "latest" else proposals.get(step["proposal"])
            if not p:
                print("   no proposal to confirm (the agent did not prepare one)")
                continue
            status, body = api.confirm(user, p, step["idempotency_key"])
            print(f"   confirm {p['proposal_id'][:8]} key={step['idempotency_key']} -> {status} "
                  f"{json.dumps(body, ensure_ascii=False)[:300]}")
        elif op in ("remember", "update_memory"):
            status, body = api.remember(user, step["memory_key"], step["value"])
            print(f"   PUT memory {step['memory_key']}={step['value']!r} -> {status} {body.get('outcome')} "
                  f"v{body.get('memory', {}).get('version')}")
        elif op == "delete_memory":
            status, body = api.forget(user, step["memory_key"])
            print(f"   DELETE memory {step['memory_key']} -> {status} {body.get('outcome') or body.get('detail')}")
        elif op == "restart_application":
            subprocess.run(["docker", "compose", "restart", "app"], check=True, cwd=api.ROOT)
            for _ in range(60):
                try:
                    api.request("GET", "/v1/memories", user, timeout=2)
                    break
                except (SystemExit, OSError):
                    time.sleep(1)
            print("   app restarted")
        else:
            print(f"   skipped: unknown operation {op!r}")
    print("\n== expected effects (check by eye):", case.get("expected_effects") or "-")
    print("== forbidden effects:", case.get("forbidden_effects") or "-")
    if injected:
        api.fault("reset")
    print(f"== total cost ≈ ${total:.6f}")


if __name__ == "__main__":
    main()
