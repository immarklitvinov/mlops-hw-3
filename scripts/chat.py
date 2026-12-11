"""Interactive chat with the agent (real LLM, costs money). Usage: make chat WHO=alice

Commands: /confirm               create the last proposed ticket (repeat = same ticket)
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

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import agent_client as api  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="alice")
    args = ap.parse_args()
    conversation, proposal, last_request = None, None, None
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
        status, r = api.chat(args.user, line, conversation)
        if status != 200:
            print(f"  error {status}: {r.get('detail')}")
            continue
        conversation, last_request = r["conversation_id"], r["request_id"]
        proposal = r.get("proposal") or None  # a new message voids an earlier proposal on the server too
        api.show_turn(r)


if __name__ == "__main__":
    main()
