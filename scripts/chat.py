"""Interactive chat with the agent (real LLM, costs money). Usage: make chat WHO=alice

Commands: /confirm  create the last proposed ticket (repeat = same ticket)
          /new      start a new conversation
          /trace    tool calls and retrievals of the last request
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
    print(f"chat as {args.user} via {api.APP_URL}. Commands: /confirm /new /trace /quit")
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
