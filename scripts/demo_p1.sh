#!/usr/bin/env bash
# Task 1 acceptance demo: idempotent ticket creation, access isolation,
# persistence across `make down && make up`, and re-seed keeping new data.
# Run after `make up && make seed`. Uses curl + the stack's own psql.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a

DOMAIN=http://127.0.0.1:8001
KEY="demo-$(date +%s)"
BODY='{"service_id":"upload","subject":"Demo: не грузится файл","description":"Файл 2 ГиБ на тарифе Team","priority":"P3"}'
FAILED=0
TMP=$(mktemp); trap 'rm -f "$TMP"' EXIT

step() { printf '\n== %s\n' "$*"; }
check() {  # check <description> <expected> <actual>
  if [ "$2" == "$3" ]; then echo "  PASS  $1 ($3)"; else echo "  FAIL  $1: expected $2, got $3"; FAILED=1; fi
}
post() { curl -s -o $TMP -w '%{http_code}' -X POST "$DOMAIN/v1/tickets" \
  -H "Authorization: Bearer $1" -H "Idempotency-Key: $2" -H 'Content-Type: application/json' -d "$3"; }
get_code() { curl -s -o /dev/null -w '%{http_code}' "$DOMAIN$2" -H "Authorization: Bearer $1"; }
field() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$TMP" "$1"; }
psql_q() { docker compose exec -T postgres psql -U postgres -d nimbus -tAc "$1"; }

step "1. alice creates a ticket (Idempotency-Key=$KEY)"
check "first POST" 201 "$(post "$NIMBUS_TOKEN_ALICE" "$KEY" "$BODY")"
TICKET=$(field ticket_id); echo "  ticket: $TICKET"

step "2. the same request is repeated (lost response, client retries)"
check "replay POST" 200 "$(post "$NIMBUS_TOKEN_ALICE" "$KEY" "$BODY")"
check "same ticket id" "$TICKET" "$(field ticket_id)"

step "3. same key, different body"
check "conflicting POST" 409 "$(post "$NIMBUS_TOKEN_ALICE" "$KEY" "${BODY/P3/P1}")"

step "4. access rules"
check "alice reads own $TICKET" 200 "$(get_code "$NIMBUS_TOKEN_ALICE" "/v1/tickets/$TICKET")"
check "operator olga reads $TICKET" 200 "$(get_code "$NIMBUS_TOKEN_OLGA" "/v1/tickets/$TICKET")"
check "anton (same org) reads $TICKET" 404 "$(get_code "$NIMBUS_TOKEN_ANTON" "/v1/tickets/$TICKET")"
check "boris (other org) reads $TICKET" 404 "$(get_code "$NIMBUS_TOKEN_BORIS" "/v1/tickets/$TICKET")"
check "no token" 401 "$(get_code "" "/v1/account")"

step "5. a conversation row is stored in app.conversations"
CONV=$(psql_q "INSERT INTO app.conversations (user_id) VALUES ('alice') RETURNING id" | head -1)
echo "  conversation: $CONV"

step "6. make down && make up (data must survive)"
make -s down >/dev/null 2>&1 && make -s up >/dev/null 2>&1
check "ticket after restart" 200 "$(get_code "$NIMBUS_TOKEN_ALICE" "/v1/tickets/$TICKET")"
check "conversation after restart" 1 "$(psql_q "SELECT count(*) FROM app.conversations WHERE id = '$CONV'")"

step "7. make seed again (must not duplicate or delete)"
make -s seed >/dev/null 2>&1
check "ticket after re-seed" 200 "$(get_code "$NIMBUS_TOKEN_ALICE" "/v1/tickets/$TICKET")"
check "seeded tickets not duplicated" 3 "$(psql_q "SELECT count(*) FROM domain.tickets WHERE origin = 'seed'")"
check "documents not duplicated" 27 "$(psql_q "SELECT count(*) FROM app.documents")"

echo
if [ "$FAILED" = 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED"; fi
exit "$FAILED"
