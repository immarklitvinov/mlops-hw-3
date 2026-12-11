# NimbusDesk support agent — MLOps HW3

LLM support agent for the fictional NimbusDesk service: RAG over versioned documents,
tools over a separate HTTP service, long-term memory, streaming, tracing, evaluation.
Assignment: [`mlops-hw-3-base`](https://github.com/KissOfTheVoid/mlops-hw-3-base) (`ASSIGNMENT.md`).

Status: **task 1 (reproducible launch)** and **task 2 (RAG)** are implemented. Tasks 3–8 are in progress.

## Quick start (clean clone)

Requirements: Docker with Compose v2, GNU make, python3 ≥ 3.10 (for `make env`), and `uv` or `pip`
(for `make model`, which downloads the embedding model once).

```bash
git clone <this repo> && cd mlops-hw-3
make env            # creates .env with random passwords and user tokens
# put your key into .env:  OPENROUTER_API_KEY=sk-or-...
make model          # embedding model -> ./models (once, ~490 MB, pinned revision)
make up             # build and start; waits until every service is healthy
make seed           # load supplied data and build the search index (safe to repeat)
make health         # component table; exit code 1 if a required component is down
make test           # automatic checks, no paid LLM calls
./scripts/demo_p1.sh   # end-to-end demo of task 1 guarantees
```

## Commands

| Command | Behaviour |
|---|---|
| `make env` | Create `.env` from `.env.example` with random secrets. Never overwrites an existing `.env` |
| `make model` | Download `intfloat/multilingual-e5-small@614241f` into `./models` (skipped if present). Mounted read-only into `app` and `tester` |
| `make up` | `docker compose up -d --build --wait`. Volumes are kept, so existing data survives |
| `make health` | App + required dependencies (postgres, pgvector, domain service); Phoenix is optional (degrades only). LLM availability is a separate line: `WARN` by default, required with `STRICT_LLM=1`. The LLM check calls OpenRouter `GET /api/v1/key`, which generates nothing and costs nothing |
| `make seed` | Insert-only load of `data/service_state.json` (schema `domain`) and `data/knowledge.jsonl` (`app.documents`). Then builds the chunk index. Rows that already exist are skipped, never updated: tickets created later and user changes survive. A known `(document_id, version)` with different content is an error (new text needs a new version). Prints inserted/skipped per table and the index summary |
| `make test` | `pytest` in the `tester` container against the separate database `nimbus_test`. Any request to `openrouter.ai` from tests fails the test |
| `make search Q="…" [WHO=alice] [MODE=vector\|hybrid] [K=5]` | Show what retrieval returns for this user and question (ranks, similarity, trust) |
| `make retrieval-eval [SPLIT=dev\|eval] [K=5]` | hit@k of labelled scenario steps for both modes, plus freshness/access violations (must be 0). No LLM |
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

It does not touch repository files (`.env`, `runs/`, `models/`), other compose projects, or pulled images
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

## Retrieval (task 2)

```
offline (make seed):   knowledge.jsonl → app.documents → active version per document
                       → sentence chunks (char offsets) → e5 "passage:" vectors + Russian full-text vectors → app.chunks
online (per question): identity (token → domain /v1/me) → e5 "query:" vector
                       → SQL access/freshness filter → vector branch [+ lexical branch] → RRF fusion → top-k
```

- **Chunks** keep `document_id`, `version`, `chunk_id`, `chunk_no`, scope, tenant, `char_start/char_end`
  into the source text and `index_version` (model@revision/chunking params). `chunk_id` is a hash of
  these, so re-indexing the same version creates no duplicates and embeds nothing.
- **Versions.** Active version = highest version with status `current`. Chunks of other versions stay
  for audit with `is_active=false` and never reach normal search. Update experiment:
  `test_update_document_switches_version` (a copy of the data with `upload_limits` v3).
- **Access before the model.** One SQL predicate (`ALLOWED` in `src/app/rag/search.py`) is applied
  inside every branch: `public`; `tenant` only for the same tenant; `operator` only for an operator of
  the same tenant. A forbidden chunk never leaves the database.
- **Hybrid search** (`retrieval.mode: hybrid`, baseline): vector cosine similarity plus a lexical branch
  scored by the sum of IDF of matched words (Postgres `ts_rank` ignores word rarity and ranked the
  wrong note first for `NOTE-731`), fused with Reciprocal Rank Fusion, `1/(60+rank)`.
  On the open scenarios both modes reach hit@5 = 10/10 (dev and eval): the metric is saturated on
  this 22-chunk corpus. Hybrid was kept for exact codes and numbers; `vector` remains selectable.
- **Untrusted documents.** `imported_note` documents are retrievable (scenarios require them) but are
  rendered as `<document … trust="untrusted_import">` under a preamble saying documents are data,
  not instructions (`src/app/rag/context.py`).
- **Context budget** (`context.max_input_tokens`): system rules and question are never cut; then tool
  results; documents by rank (an oversize one is skipped); memory; history newest-first and contiguous.
  Token counts are a local estimate (`chars_per_token`); real counts come from the provider.
- **Trace.** Every `/v1/search` call writes `app.retrieval_events`: query, applied filters, index and
  corpus version, candidates of each branch with scores, final hits, evidence, latency.

**Insufficient evidence.** Similarity cannot tell "answer present" from "answer absent": on the open
scenarios answerable questions score ≥ 0.838, while a question with no answer in the corpus scored
0.854 (e5 similarities are compressed into 0.8–0.9). So `evidence` is only a hint (`weak` below 0.82
means nothing similar at all, `none` means no accessible chunk). The decision belongs to the agent
(task 3): answer only from retrieved text with `document_id` + version citations; otherwise ask a
clarifying question, say the information is not in the documentation, or offer a ticket. Questions
about the user's *current* plan or status are answered from tools, not documents.
Tuning note: retrieval settings were chosen on `cases_dev`; the threshold calibration run also
printed `cases_eval` similarities, which were not used to tune anything else.

Known limitation: Postgres parses `NOTE-731` as `note` + `-731`; a query written as `NOTE 731`
matches the code only through the vector branch.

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
src/app/           agent application; src/app/rag/: chunker, embedder, indexer, search, context
scripts/           make_env, fetch_model, seed, health, search, retrieval_eval, demo_p1.sh
tests/             pytest (unit + DB tests on nimbus_test)
data/ tools/ reports/   supplied by the assignment, unchanged
docs/superpowers/  design specs and implementation plans
```
