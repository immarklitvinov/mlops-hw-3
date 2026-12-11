"""Controlled fault injection from the host. Usage:
    make fault NAME=llm_rate_limit COUNT=2     arm (COUNT=-1: until reset)
    make faults                                show what is armed
    make fault-reset                           disarm everything

app:    llm_rate_limit, llm_server_error, llm_timeout, llm_stream_cut, vector_store_down, memory_index_lag
domain: tool_http_error, lost_write_response_once
Works only when the stack runs with FAULTS_ENABLED=true (.env), otherwise the endpoints do not exist.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_client as api  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("arm", "reset", "show"):
        raise SystemExit(__doc__)
    action = sys.argv[1]
    name = sys.argv[2] if action == "arm" else None
    count = int(sys.argv[3]) if action == "arm" and len(sys.argv) > 3 else 1
    status, body = api.fault(action, name, count)
    if status != 200:
        raise SystemExit(body["detail"])
    for url, armed in body.items():
        print(f"{url}: {json.dumps(armed) if armed else 'nothing armed'}")


if __name__ == "__main__":
    main()
