# NimbusDesk support agent — MLOps HW3

LLM support agent for the fictional NimbusDesk service: RAG over versioned documents,
tools over a separate HTTP service, long-term memory, streaming, tracing, evaluation.
Assignment: [`mlops-hw-3-base`](https://github.com/KissOfTheVoid/mlops-hw-3-base) (`ASSIGNMENT.md`).

Status: **task 1 (reproducible launch)** is implemented. Tasks 2–8 are in progress.

## Quick start (clean clone)

Requirements: Docker with Compose v2, GNU make, python3 ≥ 3.10 (only for `make env`).
Nothing else is installed on the host.

```bash
git clone <this repo> && cd mlops-hw-3
make env            # creates .env with random passwords and user tokens
# put your key into .env:  OPENROUTER_API_KEY=sk-or-...
make up             # build and start; waits until every service is healthy
make seed           # load supplied data (safe to repeat)
make health         # component table; exit code 1 if a required component is down
make test           # automatic checks, no paid LLM calls
./scripts/demo_p1.sh   # end-to-end demo of task 1 guarantees
```

## Commands

| Command | Behaviour |
|---|---|
| `make env` | Create `.env` from `.env.example` with random secrets. Never overwrites an existing `.env` |
| `make up` | `docker compose up -d --build --wait`. Volumes are kept, so existing data survives |
| `make health` | App + required dependencies (postgres, pgvector, domain service); Phoenix is optional (degrades only). LLM availability is a separate line: `WARN` by default, required with `STRICT_LLM=1`. The LLM check calls OpenRouter `GET /api/v1/key`, which generates nothing and costs nothing |
| `make seed` | Insert-only load of `data/service_state.json` (schema `domain`) and `data/knowledge.jsonl` (`app.documents`). Rows that already exist are skipped, never updated: tickets created later and user changes survive. Prints inserted/skipped per table |
| `make test` | `pytest` in the `tester` container against the separate database `nimbus_test`. Any request to `openrouter.ai` from tests fails the test |
| `make eval CONFIG=baseline` | Not implemented yet (task 7), exits with code 2 |
| `make load CONFIG=baseline CONCURRENCY=4` | Not implemented yet (task 7), exits with code 2 |
| `make down` | Stop containers; volumes (data) are kept |
| `make clean` | **Deletes all data of this project** (see below). Asks for confirmation; `make clean FORCE=1` skips it |
| `make logs`, `make ps` | Follow logs / show service status |

### What `make clean` deletes

`docker compose down -v --remove-orphans --rmi local` for compose project `nimbus-hw3` only:

- volume `nimbus-hw3_pgdata`: all dialogs, memory, created tickets, documents, both databases;
- volume `nimbus-hw3_phoenixdata`: all traces;
- network `nimbus-hw3_default` and the locally built image `nimbus-hw3:local`.

It does not touch repository files (`.env`, `runs/`), other compose projects, or pulled images
(`postgres`, `phoenix`). After `make clean`, `make up && make seed` starts from the supplied state.
Changing `data/service_state.json` takes effect only after `make clean` because seed never updates rows.

## Architecture (task 1)

| Service | Image | Host port | Purpose |
|---|---|---|---|
| `postgres` | `pgvector/pgvector:0.8.7-pg17` | `127.0.0.1:55432` | DB `nimbus` (schemas `app`, `domain`), DB `nimbus_test` |
| `domain` | `nimbus-hw3:local` | `127.0.0.1:8001` | NimbusDesk HTTP API over `service_state.json` |
| `app` | `nimbus-hw3:local` | `127.0.0.1:8000` | Support agent (task 1: `/health`, `/health/llm`, `/version`) |
| `phoenix` | `arizephoenix/phoenix:version-22.1.0` | `127.0.0.1:6006` | Trace viewer (OpenTelemetry) |

Storage separation: role `app_user` owns schema `app` and has **no** privileges on `domain`;
role `domain_user` owns `domain` and has none on `app`. The agent reads plans, statuses and
tickets only through the domain HTTP API. Test roles `test_app_user`/`test_domain_user` can
connect only to `nimbus_test`. Tables are created by Alembic (`migrations/<schema>`) at container start.

### Domain API

Every request carries `Authorization: Bearer <token>`; tokens are `NIMBUS_TOKEN_*` in `.env`.
The service maps token → user and takes tenant and role from its own table; request
bodies and query parameters never change the identity.

| Endpoint | Notes |
|---|---|
| `GET /v1/account` | Plan and limits of the caller's own organisation |
| `GET /v1/services/{service_id}/status[?region=]` | Region defaults to the organisation's; unknown service → `404` |
| `GET /v1/tickets/{ticket_id}` | Author or operator of the same organisation; otherwise `404` (same as "not found", no existence leak) |
| `POST /v1/tickets` | Requires `Idempotency-Key` (unique per user). Same key + same body → `200` with the original ticket; same key + different body → `409`. Ticket and key are written in one transaction |

Identities: `alice`, `anton` (users, `aurora`), `olga` (operator, `aurora`), `boris` (user, `borealis`).

Example:

```bash
source .env
curl -s localhost:8001/v1/account -H "Authorization: Bearer $NIMBUS_TOKEN_ALICE"
```

## Configuration and secrets

- `config/<name>.yaml` — versioned agent settings (model, generation, timeouts, budgets,
  retrieval). Strict schema: an unknown or misspelled field stops the app at start.
  `CONFIG=<name>` selects the file; `GET /version` reports `config_version` and the file's SHA-256.
- `.env` — secrets only, never committed (`.gitignore`) and never copied into images (`.dockerignore`).
  Secrets are `SecretStr` in code and are not printed in logs.

LLM: OpenRouter, model `anthropic/claude-haiku-5.5` (needs streaming and tool calling).

## Layout

```
config/            versioned agent configs
docker/postgres/   first-start SQL: roles, schemas, pgvector, test DB
migrations/        Alembic per schema (app, domain)
src/common/        settings, config schema, DB helpers
src/domain/        NimbusDesk HTTP service
src/app/           agent application
scripts/           make_env, seed, health, demo_p1.sh
tests/             pytest (unit + DB tests on nimbus_test)
data/ tools/ reports/   supplied by the assignment, unchanged
docs/superpowers/  design specs and implementation plans
```
