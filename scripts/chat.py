"""Interactive chat with the agent (real LLM, costs money). Usage: make chat WHO=alice

Answers stream as they are generated; service events are shown in [brackets].
Ctrl-C during an answer closes the connection: the server cancels the request.

Commands: /retry                 resend the last message with the same Idempotency-Key
          /confirm               create the last proposed ticket (repeat = same ticket)
          /new                   start a new conversation
          /trace                 tool calls, retrievals and memory of the last request
          /remember KEY VALUE    save or change a memory fact (KEY: a-z, 0-9, _)
          /forget KEY            delete a memory fact
          /memories              list your memory
          /quit
"""
import argparse
import json
import sys
import uuid

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import agent_client as api  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="alice")
    args = ap.parse_args()
    conversation, proposal, last_request = None, None, None
    last_message, last_key = None, None
    print(f"chat as {args.user} via {api.APP_URL}. /help for commands")
    while True:
        try:
            line = input(f"{args.user}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line == "/quit":
            return
        if line == "/help":
            print(__doc__.split("Commands:")[1])
            continue
        if line.startswith("/remember "):
            _, key, *value = line.split(maxsplit=2)
            status, body = api.remember(args.user, key, value[0] if value else "")
            print(f"  {status}: {body.get('outcome') or body.get('detail')}"
                  + (f" {key} v{body['memory']['version']}" if "memory" in body else ""))
            continue
        if line.startswith("/forget "):
            status, body = api.forget(args.user, line.split()[1])
            print(f"  {status}: {body.get('outcome') or body.get('detail')}")
            continue
        if line == "/memories":
            status, body = api.request("GET", "/v1/memories", args.user)
            for m in body.get("memories", []):
                print(f"  {m['key']} v{m['version']}: {m['value']}")
            if not body.get("memories"):
                print("  (empty)")
            continue
        if line == "/new":
            conversation, proposal = None, None
            print("  new conversation")
            continue
        if line == "/trace":
            if last_request:
                status, body = api.request("GET", f"/v1/requests/{last_request}", args.user)
                print(json.dumps(body, ensure_ascii=False, indent=2)[:6000])
                print(f"  span tree: make trace ID={last_request}   Phoenix: http://127.0.0.1:6006 (trace id = request id)")
            continue
        if line == "/confirm":
            if not proposal:
                print("  no proposal to confirm")
                continue
            status, body = api.confirm(args.user, proposal, key=f"cli-{proposal['proposal_id']}")
            if status in (200, 201):
                t = body["ticket"]
                print(f"  ticket {t['ticket_id']} {'(already created earlier)' if body['replayed'] else 'created'}: "
                      f"{t['subject']} [{t['status']}]")
            else:
                print(f"  confirmation refused ({status}): {body.get('detail')}")
            continue
        if line == "/retry":
            if not last_message:
                print("  nothing to retry")
                continue
            line, key = last_message, last_key
        else:
            key = uuid.uuid4().hex
        last_message, last_key = line, key
        r = None
        try:
            for event, data in api.stream_chat(args.user, line, conversation, key):
                if event == "http_error":
                    print(f"  error {data['status']}: {data['detail']}")
                elif event == "request":
                    conversation = data["conversation_id"]
                    if data.get("replayed"):
                        print("  [replay of an already completed request: no new LLM call]")
                    elif data.get("attempt", 1) > 1:
                        print(f"  [attempt {data['attempt']}: generated from scratch]")
                elif event == "status" and data["stage"] == "retrying":
                    print(f"\n  [LLM {data['error']}: retry {data['attempt']} in {data['delay_s']} s]", flush=True)
                elif event == "tool":
                    mark = "ok" if data["status"] == "ok" else f"ERROR {data['error_code']}"
                    print(f"  [tool] {data['name']}({json.dumps(data['arguments'], ensure_ascii=False)}) -> {mark}",
                          flush=True)
                elif event == "delta":
                    sys.stdout.write(data["text"])
                    sys.stdout.flush()
                elif event == "retract":
                    print(f"\n  [stream broke: discard the {data['chars']} characters above, regenerating]", flush=True)
                elif event == "proposal":
                    proposal = data
                elif event == "error":
                    print(f"\n  [server error {data['code']}]")
                elif event == "done":
                    r = data
        except KeyboardInterrupt:
            print("\n  [cancelled: connection closed, the server stops the request; /retry to ask again]")
            continue
        if r is None:
            continue
        print("\n")
        last_request = r["request_id"]
        proposal = r.get("proposal") or None  # a new message voids an earlier proposal on the server too
        api.show_turn(r, print_answer=False)


if __name__ == "__main__":
    main()
