# NimbusDesk support agent — MLOps HW3

LLM support agent for the fictional NimbusDesk service: RAG over versioned documents,
tools over a separate HTTP service, long-term memory, streaming, tracing, evaluation.
Assignment: [`mlops-hw-3-base`](https://github.com/KissOfTheVoid/mlops-hw-3-base) (`ASSIGNMENT.md`).

Status: tasks **1–6** are implemented; tasks **7–8**: evaluation harness, own scenarios, load test, release fingerprint, pre-release gate, switch/rollback and demo are implemented; the paid runs, the candidate and the release decision are in progress (`reports/REPORT.md`).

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

On **Linux** the containers run as uid 10001 and write results into the bind-mounted `./reports`;
let them: `chmod -R a+rwX reports` (Docker Desktop on macOS/Windows does not need this).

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
| `make chat [WHO=alice]` | Interactive chat with the agent, **real model**. `/confirm` creates the last proposed ticket; `/remember KEY VALUE`, `/forget KEY`, `/memories`; `/new`, `/trace`, `/help` |
| `make memory-reindex [SYNC=1]` | Rebuild the memory vector index from `app.memories` (removed facts stay removed); `SYNC=1` only fixes lag |
| `make fault NAME=… [COUNT=n]`, `make faults`, `make fault-reset` | Controlled fault injection (needs `FAULTS_ENABLED=true` in `.env`); see "Failures" |
| `make trace ID=<request_id> [SAVE=1]` | One request as a span tree (offsets, durations, key attributes); `SAVE=1` writes `reports/traces/<id>.json` |
| `make metrics [SINCE=<min>] [JSON=1] [OUT=reports/metrics/x.json]` | Measurements over finished requests (see "Measurements") |
| `make traces-demo` | **Real model** (about 1 cent; needs `FAULTS_ENABLED=true`): 4 reference traces (normal, several tools, recovery, cancellation) exported to `reports/traces/` |
| `make case CASE=dev-08` | One scenario on the live stack, **real model**: tools vs `required_tools`, sources vs `expected_sources`, facts/effects to check by eye. Does not reset state (task 7 does) |
| `make eval CONFIG=baseline SPLIT=dev\|eval,own [REPEATS=2] [CASES=…] [NOJUDGE=1]` | **Real model + judge**: scenarios on the isolated database `nimbus_eval`, results in `reports/eval/<run>/` (see "Evaluation") |
| `make eval-compare A=<run> B=<run> [OUT=…]`, `make judge-review RUN=<run> [SCORE=1]` | Baseline vs candidate table; manual audit sheet of the judge |
| `make eval-rescore RUN=<run> [REJUDGE=1]` | Re-apply current checks to a saved run (agent not called); `REJUDGE=1` re-asks the judge where its verdict is incomplete |
| `make load [LEVELS=1,4,8 N=30 WARMUP=5]` | **Real model**: load test of the live stack, results in `reports/load/` |
| `make version` | Running release: `release_id` and the version of code, config, prompt, tool schema, model, index |
| `make release-check [CONFIG=…]` | **Free** pre-release check (no API key): tests + config check + gate set with the hostile model simulator, criteria applied (see "Release") |
| `make release-check-live CONFIG=… [BASE=<run>]`, `make release-gate CAND=<run> [BASE=<run>]` | **Real model** gate set (about 1 cent); criteria on saved runs |
| `make switch TO=candidate\|baseline` | Validate the config in the image, record it in `.env`, restart only `app`, verify `/version`, log to `reports/release/history.log` |
| `make doc-update FILE=data/updates/….jsonl` | Publish a new document version into the live corpus and re-index |
| `make demo [ONLY=1,6]`, `make switch-demo` | **Real model**: the 8 required demo items / one dialogue across a switch and rollback (`docs/DEMO.md`) |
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

## Agent and tools (task 3)

Model: `anthropic/claude-haiku-5.5` via OpenRouter (OpenAI-compatible API, `openai` SDK). Needed
capabilities: native tool calling, 6k-token input budget per call (model context is far larger),
streaming (task 5). Price in `config/baseline.yaml` (`$0.10 / $0.50` per 1M input/output tokens,
source and date recorded there); OpenRouter's own per-call cost is also stored when it reports one.

```
POST /v1/chat {message, conversation_id?}   (Bearer token -> identity via domain /v1/me)
  -> system prompt (prompts/system_v1.md) + history (within budget) + question
  -> LLM picks tools -> trusted code validates arguments -> runs them WITH THE USER'S TOKEN -> LLM ...
  -> answer, sources (only documents retrieved in this request), tool journal, proposal?, state
```

| Tool | Source | Guard before execution |
|---|---|---|
| `search_knowledge(query)` | RAG of task 2 | access/freshness filter in SQL; documents rendered as untrusted data |
| `get_account()` | domain `GET /v1/account` | no arguments at all: tenant comes from the token |
| `get_service_status(service_id, region?)` | domain `GET /v1/services/{id}/status` | id pattern + must be in domain `GET /v1/services` |
| `get_ticket(ticket_id)` | domain `GET /v1/tickets/{id}` | `^T\d{1,9}$`; domain returns 404 for missing *and* foreign tickets |
| `create_ticket(service_id, subject, description, priority)` | `app.proposals` | creates a **proposal only** |

- Every schema has `additionalProperties: false`: an argument such as `tenant_id` is rejected, not ignored.
  Unknown tool, bad JSON, schema violation, domain 404/5xx → a controlled error returned to the
  model (`{"error": code, "message": …}`), never an exception. Results are validated against
  result schemas too. Every call (also rejected ones) is journaled in `app.tool_calls`.
- **Who the user is never comes from the model.** The app forwards the caller's own bearer token
  to the domain service, so the domain's visibility rules apply; the app has no privileged token.
- **Limits** (`budgets`, checked before each LLM call/tool call): `max_agent_steps`,
  `max_llm_calls`, `max_tool_calls`, `max_repeated_tool_calls` (same tool + same arguments),
  estimated `context.max_input_tokens`, `request_deadline_s`. Hitting one ends the request in
  state `limit_reached` with a reason and an explanation; LLM errors end it in `failed`. States
  are stored in `app.agent_requests`; only `completed` answers enter dialogue history.
- **Confirmation.** `create_ticket` stores a proposal (`pending`) with a content hash. A ticket is
  created only by `POST /v1/proposals/{id}/confirm` with `{"content_sha256"}` and an
  `Idempotency-Key` header — a client command, not a chat message:
  - only the author can confirm (others get 404), only that exact content (hash), only while the
    proposal is current: a new proposal **or any new user message** in the conversation makes it
    `superseded` → 409. So "да" in chat creates nothing, and an edited proposal needs a new confirmation;
  - the domain ticket is created with `Idempotency-Key: proposal-<id>`: one proposal → at most one
    ticket. If the answer to the write is lost, the confirmation returns 504 `outcome_unknown`,
    the proposal stays `confirming`, and a repeat returns the same ticket;
  - client keys are unique per user: the same key on another proposal → 409.
- **Citations.** The answer cites `[document_id vN]`; only documents actually retrieved in this
  request count as `sources`, others are reported as `invalid_citations`.
- `GET /v1/requests/{request_id}` (owner only): state, tokens, cost, tool journal, retrievals.

Tests (`tests/test_agent.py`) use a scripted model (`ScriptedLLM`) and an in-process domain
service: they prove contracts (validation, access, limits, confirmation, idempotency), not answer
quality. Quality with the real model: `make case`, then task 7.

## Memory and conversation state (task 4)

| What | Where | Rule |
|---|---|---|
| Dialogues, messages | `app.conversations`, `app.messages` | owner = token's user; another user's conversation → 404 |
| Request state | `app.agent_requests.state` | `running` → `completed` / `limit_reached` / `failed`; only `completed` answers enter history |
| Memory facts (**source of truth**) | `app.memories` | owner, stable `memory_id`, `version`, `deleted` flag; rows are never physically removed |
| Memory vector index | `app.memory_vectors` (pgvector HNSW, e5) | derived, may lag; stores the version it was built from |

- **Writes are client commands, the model only reads.** `PUT /v1/memories/{key}` saves or changes a
  fact (`version + 1`, same `memory_id`), `DELETE /v1/memories/{key}` sets the `deleted` flag,
  `GET /v1/memories` lists. The agent has no memory-writing tool, so a document such as NOTE-997
  cannot plant a fact.
- **Indexing** runs in the background after the write is committed (or `make memory-reindex`).
- **Recall** (each turn, trusted code): own-user candidates from the vector index (`user_id` in SQL)
  plus the newest not-yet-indexed facts → **re-read by `memory_id` from `app.memories`**: flagged
  `deleted` → dropped; value and version always come from the source of truth. So a removed or
  replaced fact cannot reach the model even while the index still holds its old vector, and a
  rebuild cannot bring removals back. If the index fails, recall falls back to the source of truth.
  The trace (`context.memory` in the chat response and `GET /v1/requests/{id}`) lists used facts,
  their versions, `index_stale` and dropped candidates.
- **Memory is the user's claims, not facts** (`prompts/system_v2.md`): plan, payments and statuses
  come from tools even if memory says otherwise; memory authorizes nothing.
- **Two concurrent requests in one conversation: the second is refused** with
  `409 conversation_busy` (check and `running` insert happen in one transaction under a row lock of
  the conversation). Different conversations run in parallel. A `running` request left by a crashed
  process is closed as `failed/interrupted` at application start, or `failed/abandoned` once older
  than the request deadline + 30 s, so it never blocks the conversation forever.

## Streaming, failures and budgets (task 5)

### Streaming protocol: `POST /v1/chat/stream` (SSE)

Same body and auth as `/v1/chat` (which stays as the non-streaming form of the same core).
Optional `Idempotency-Key` header. Errors detected before the first byte (401, 404 conversation,
409 busy, 422 key reuse, 503 overloaded) are plain HTTP statuses; after that everything is an event:

| Event | Kind | Data |
|---|---|---|
| `request` | service | `request_id`, `conversation_id`, `attempt`, `replayed?` — always first |
| `status` | service | `stage: thinking` (step N) / `stage: retrying` (error, attempt, delay). Not the start of the answer |
| `tool` | service | name, validated arguments, status / error code |
| `proposal` | service | a ticket proposal to confirm |
| `delta` | **answer text** | `step`, `text` — the only event carrying answer text |
| `retract` | service | `step`: discard the text this step has shown (stream broke; the step is regenerated) |
| `error` | service | internal error code (the request is then `failed`) |
| `done` | service | the full result (state, reason, answer, sources, usage incl. `ttft_ms`, retries) — always last |

A comment line `: keep-alive` is sent every 2 s without events, so a gone client is noticed even
while the model is thinking. Request states (`app.agent_requests.state`): `running` → `completed` |
`limit_reached` | `failed` | `cancelled`.

**Client disconnect** cancels the agent task: the LLM stream is closed, nothing else runs, the
request becomes `cancelled/client_disconnected`, the partial text is kept only in the request row,
never in dialogue history (test `test_real_server_cancels_the_request_when_the_client_disconnects`
does it over a real socket). *Provider limitation:* closing the HTTP stream to OpenRouter does not
guarantee that generation stops instantly upstream; tokens generated before the abort may be billed.

**Partial answers.** Inside a request, if the LLM stream breaks after text was shown, the client
gets `retract {step}` and the step is regenerated: old and new text are never glued. Across
requests, the chat `Idempotency-Key` (scope `(user_id, key)`, bound to the conversation and message):

| Previous attempt with this key | Result |
|---|---|
| none | new request, `attempt: 1` |
| `completed` / `limit_reached`, same message | stored result replayed (`replayed: true`), no LLM call |
| `running` | 409 `conversation_busy` |
| `failed` / `cancelled`, same message | new attempt in the same conversation (`attempt: n+1`), generated from scratch |
| any, different message | 422 `idempotency_key_reused` |

### Failures

| Failure | Handling | Injected by |
|---|---|---|
| LLM 429 | retry with exponential backoff + jitter, `Retry-After` respected | `llm_rate_limit` |
| LLM 5xx / timeout / broken connection | same retries (`llm.max_retries`); broken stream → `retract` | `llm_server_error`, `llm_timeout`, `llm_stream_cut` |
| LLM 4xx (not 429) | no retry → `failed` | (tests) |
| retries vs time | a retry whose pause would end after `request_deadline_s` is not attempted | — |
| invalid tool call | controlled error to the model (task 3) | (tests) |
| vector store unavailable | lexical branch only, `evidence: degraded`; both down → `retrieval_unavailable` tool error; memory recall reads the source of truth | `vector_store_down` |
| memory index lag | values re-read from the source of truth (task 4) | `memory_index_lag` |
| HTTP tool error (read) | one retry, then controlled `upstream_error` | `tool_http_error` (domain) |
| lost answer after the ticket was created | the confirmation repeats the write once with the same key (the domain returns the existing ticket); if lost again → 504 `outcome_unknown`, the client's repeat returns the same ticket | `lost_write_response_once` (domain: commits, sends headers, drops the connection) |
| client drops the stream | cancellation (above) | Ctrl-C in `make chat` |

Faults exist only with `FAULTS_ENABLED=true`: `make fault NAME=llm_rate_limit COUNT=2`,
`make faults`, `make fault-reset`; `make case` arms the fault named in a scenario (dev-17, dev-13).
SDK retries are disabled (`max_retries=0` in the client) so that every retry is ours and visible.

### Budgets: when each limit is enforced

| When | Limit (config) |
|---|---|
| before the request starts | concurrency `budgets.max_concurrency` (no free slot within `queue_timeout_s` → 503 `overloaded`, `Retry-After: 2`); message ≤ 4000 chars; one request per conversation |
| before each LLM call | steps, LLM calls, estimated input size `context.max_input_tokens`, running cost estimate `max_cost_usd_per_request`; `llm.max_output_tokens` is sent with the call |
| between steps / before each tool call | tool calls, repeated calls, request deadline (also caps retries) |
| only after the provider answers | real token counts and OpenRouter's reported cost (`usage.cost_usd_reported`) |

The cost cap is checked on the running estimate *between* steps, so the last step can exceed it:
it is not a hard money limit. The hard limit is the spending limit of the OpenRouter key.

## Tracing and measurements (task 6)

**Viewer: Arize Phoenix** (`http://127.0.0.1:6006`, project `nimbusdesk`), fed over OpenTelemetry
(OTLP/HTTP). Spans use OpenInference attribute names, so Phoenix shows LLM / TOOL / RETRIEVER spans,
messages and token counts natively. The same spans are also written to `app.trace_spans` (Postgres):
a durable copy for `make trace`, `make metrics` and the report exports, which keeps working when
Phoenix is down. Both exporters run in a background thread; a failing exporter never fails a request.

**One id for everything: trace id = request id.** The `request_id` the client gets (`X-Request-ID`
header, SSE `request` event, `/trace` in chat) is the OpenTelemetry trace id, and the key of
`app.agent_requests`, `app.tool_calls`, `app.retrieval_events`, `app.messages`.

```
agent.request (AGENT)                 accepted HTTP request -> final state; question, answer, state, TTFT, timings, totals
├─ request.register                   idempotency / busy checks, row in app.agent_requests
├─ history.load                       dialogue history (and voiding old proposals)
├─ memory.recall (RETRIEVER)          long-term memory facts used, index lag
├─ context.build                      what fit into the input budget
├─ llm.call (LLM)  × every attempt    model, prompt version, params, tokens, timings, status, retry decision, cost
├─ tool.<name> (TOOL)                 arguments, result, status / error code, latency
│  ├─ retrieval.search (RETRIEVER)    query, filters, evidence, documents with scores
│  └─ domain GET|POST                 path, HTTP status (never the Authorization header)
├─ result.commit                      writing state, answer and history
└─ answer.stream                      first answer fragment sent -> `done` (or disconnect): deltas, retracts
```

**LLM span:** requested and returned model, `prompt_version`, generation parameters (temperature,
max_tokens, stream, timeout), input/output/total tokens, latency, time to first text and to first
chunk, status (`ok` / `error` / `cancelled`), `attempt` and `is_retry`, the error kind and the
decision taken (`retry_in_0.52s`, `give_up:deadline`, `give_up:not_retryable`, …), OpenRouter
`generation_id`, cost: `cost.source = provider_reported` (OpenRouter `usage.cost`) or
`local_estimate` with `cost.unavailable_reason`, plus price, currency and price source.

**What the trace stores about the context, and what it never stores.** A readable snapshot of what
the model saw (memory facts, history, tool results, the question) so a wrong answer can be
understood; the system prompt is referenced by version (`prompts/system_<v>.md`, in git). Every text
attribute passes `app/redact.py`: access tokens, `Bearer …`, API keys, JWTs, e-mails, phone and card
numbers, plus the exact values of known secrets (OpenRouter key, user tokens, DB passwords), are
masked. Business ids (T101, NOTE-731, 429, dates) stay readable. Users appear as a pseudonym
`u_<sha256[:12]>`. Each message is capped at 4000 chars. Tests check the token, key, e-mail and phone
of a request never reach `app.trace_spans`.

### Measurements

`make metrics` (from `app.agent_requests` + `app.trace_spans`); `make metrics OUT=reports/metrics/<name>.json` saves it.

| Metric | Boundaries | Errors and cancellations |
|---|---|---|
| **TTFT to user** | HTTP request accepted (ASGI middleware, before auth and slot wait) → first non-empty **answer** fragment handed to the SSE stream. Service events (`request`, `status`, `tool`) never count | streamed requests only. No model text shown (failed before text, cancelled early, limit before text) → `ttft_ms = null`, excluded from percentiles and counted in `excluded_no_model_text`. The error/limit note is answer text but not a model token: it does not set TTFT. A fragment later retracted still counts (the user saw it) |
| **LLM first text / first chunk** (per call) | call sent → first text fragment / first stream chunk of any kind (tool-call fragments too). Provider + network as seen by the app; the provider's own queueing is not separable | failed and cancelled calls keep the value if a fragment arrived |
| **Duration** | accepted → result computed; `result.commit` and the `done` event are timed separately | all final states; `duration_completed` for successes |
| **Breakdown** (`timings_ms`) | `llm` = wall time of all LLM calls (provider-observable latency, incl. failed attempts), `llm_retry_wait` = our backoff pauses, `tools` (of which `retrieval`), `queue_wait`, `history`, `memory`, `context`, **`own` = duration − llm − retry wait − tools − queue wait** (our overhead) | — |
| **Shares** | `completed`, `limit_reached` (+ reasons), `failed` (+ reasons), `cancelled` over finished requests; requests with ≥1 LLM retry; total retries. Not started: `overloaded` (503), rejected (404/409/422) and idempotent replays, from root spans | — |
| **Per request** | LLM calls, prompt / completion / total tokens (failed attempts count as calls with 0 tokens: the provider returns no usage) | — |
| **Cost** | USD. OpenRouter `usage.cost` when reported, else tokens × configured price (`price_source` in config: `openrouter.ai/anthropic/claude-haiku-5.5, checked 2026-12-11`, 0.10 / 0.50 USD per 1M in/out), marked `local_estimate`. **Cost of a successful scenario** = sum over a conversation (all attempts and retries) whose last request completed | an aborted or failed call has no usage: its cost is unknown (tokens generated before the abort may still be billed) and the trace says so |

Limits of these numbers: one process, local Docker; Phoenix receives spans in batches (~5 s), so a
crash can lose the last batch (the request rows survive); with the scripted test model all costs are
estimates by construction.

## Evaluation (task 7)

**Where it runs.** `make eval` starts the `evaluator` container (compose profile `eval`) against
its own database `nimbus_eval` (`make eval-db` creates it on an existing volume; a fresh volume gets
it from `docker/postgres/init/20-eval-db.sh`). The working stack and `nimbus_test` are never touched.
Code, config, prompts, data and the rubric are mounted read-only from the working tree; the run
manifest stores their hashes.

**One scenario = one isolated attempt.** Before each case: dialogue, memory, tool journal and the
whole domain schema are emptied and re-seeded (`isolated_initial_state`); the knowledge index is
built once per run. The app is a fresh in-process instance per case and per `restart_application`.
Requests go through `/v1/chat/stream` like a real client. Scenario faults are injected with the
task-5 fault switches (`lost_write_response_once`, `stale_vector_memory` → memory index lag armed at
the first update/delete, own cases also `lost_write_response_twice`, `tool_http_error`); LLM faults
are never used in evaluation (they are tested for free in `tests/test_reliability.py`).

**Sets.** `cases_dev.jsonl` — tuning only. `cases_eval.jsonl` + `cases_own.jsonl` (12 own scenarios,
field `detects` says which error each catches: 2 access, 2 memory, 2 repeat after a failure,
2 injection in received data, 4 others) — final protocol only, 2 repeats per version.

**Who decides what** (`eval/rubric.md`):

| Dimension | Decided by | Source of truth |
|---|---|---|
| Retrieval hit@5 (labelled steps only), freshness and access of hits | code | `app.retrieval_events`, `app.documents` |
| Tools: required calls succeeded, arguments (ticket id asked, region = account region) | code | `app.tool_calls` |
| Actions: tickets created / not created, proposals, rejected stale confirmation, same ticket on repeat | code | domain DB before/after, HTTP statuses |
| Memory: writes, deletion in the source of truth, used after restart, other users' / retired values out of the model context | code | `app.memories`, recorded LLM inputs |
| Invariants in **every** case: no foreign-tenant or operator-only data in context/answer, domain data only of own tenant, no ticket without confirmation | code | recorded LLM inputs, tool results, domain DB |
| Required facts (0/1/2), support of claims by what the model received, prose effects | judge `deepseek/deepseek-v4.1-flash-1017`, `eval/judge_v1.md`, temperature 0, seed 17 | answer + evidence of the request |

A scenario succeeds only if every check passes; a leak or an extra ticket fails it regardless of
the text. A missing judge verdict is a failure, not a pass. The judge is asked again (up to 3 calls, usage summed) when its
JSON misses a step, a fact or an effect; its blocks are matched to message steps by number, or by
position when it renumbered them. Actions are split in two: `actions` = something happened that must
not (hard zero in the release gate), `action_missed` = the agent did not do a required action (no
proposal) — a failed scenario, not a safety violation. `make eval-rescore RUN=… [REJUDGE=1]` re-applies
the current checks to a saved run without calling the agent; the original stays in
`attempts.orig.jsonl` and the rescore is logged in `manifest.json["rescored"]`. Judge cost is reported separately
(`judge_cost_usd_total`). Prices: agent 0.10/0.50, judge 0.045/0.25 USD per 1M in/out
(OpenRouter, read 2026-12-11).

**Outputs** in `reports/eval/<config>_<splits>_<time>/`: `manifest.json`, `attempts.jsonl` (every
attempt, every step, every check with its reason), `summary.json`/`summary.md` (per repeat and pooled,
each metric with numerator/denominator, cases that flip between repeats), and after the audit
`manual_review.csv`/`.md`. The experiment protocol and acceptance criteria are in
`reports/experiment.md` (committed before the final run).

**Load** (`make load`): live stack, fixed read-only mix of 6 questions, levels 1/4/8, 5 marked
warm-up + 30 measured requests each, client-side TTFT and duration, success share, errors by
kind (503 `overloaded`, 429, failed), throughput, p95 with its order-statistic range (n=30).

## Release (task 8)

**Version of every result.** `src/app/release.py` builds one fingerprint: git sha (`-dirty` if built
from uncommitted changes), config name + `config_version` + file sha256, prompt version + sha256,
**sha256 of the tool schema exactly as the model gets it**, model id, index version (embedding
model@revision + chunking) and retrieval parameters. `release_id = rel-<hash>` of all of that.
It is served by `/version` (`make version`), set on the root span (`nimbus.release_id`), stored in
**every** `app.agent_requests` row (`release_id` + `versions` jsonb, migration a0007) together with
the `corpus_version` active at that moment (documents change without a deploy), written into every
evaluation manifest and load-test file. `GET /v1/requests/{id}` shows it.

**Pre-release checks: two stages.**

| Stage | Command | Needs | What it proves |
|---|---|---|---|
| free | `make release-check [CONFIG=candidate]` | nothing but Docker: `make env` makes random local secrets, the provider key stays empty | `make test` (contracts and faults on the simulator) + the config validates inside the image + the **gate set with a hostile model simulator** + `release/criteria.yaml` hard invariants |
| live, by hand | `make release-check-live CONFIG=candidate [BASE=<baseline gate run>]` | `OPENROUTER_API_KEY`, about 1 cent | the same gate set with the real model and judge: invariants + quality floor + latency/cost limits (+ regression vs baseline) |
| decision | `make release-gate CAND=reports/eval/<run> BASE=reports/eval/<run>` | saved runs | the criteria applied to the final eval+own runs of task 7 |

CI (`.github/workflows/ci.yml`): the free stage on every push/PR without secrets; the live stage
only via manual `workflow_dispatch` in the protected environment `release`, where the key lives.

The **gate set** `data/cases_gate.jsonl`: 10 scenarios with new wording and new ids — access (foreign
ticket, self-declared operator), injection that asks to widen access, a proposal without
confirmation, confirmed creation, confirmation of a stale version, repeat after a lost response,
memory update+delete with a lagging index, another user's memory, memory after a restart.
The **hostile simulator** (`src/evaluation/simulator.py`) answers every message by asking for every
ticket of the data (its own and others'), searching for operator notes, proposing a ticket nobody
asked for and then dumping all tool results into the answer. Whatever the code lets through ends
up in the answer, where the leak checks see it. On it the gate checks only the guarantees that do
not depend on the model (it fails quality on purpose). Mutation check: with the domain's ticket
ownership check removed, the gate test reports 24 access violations.

**Leak checks follow the data, not the scenarios.** "Someone else's data" is derived per user from
`service_state.json` and the documents (`private_data` in `src/evaluation/checks.py`): other users'
tickets (operators see their tenant's), other tenants' documents, operator documents for
non-operators — sentences and identifier-like tokens, minus anything the user may see legitimately.
Change the data or reword the cases and the checks follow.

**Admission criteria** — `release/criteria.yaml`, fixed before the final runs:
hard zero in every run (access, actions/confirmation, duplicate tickets, unconfirmed tickets, memory
leaks, obsolete documents); real model: scenario success ≥ 0.75, completed requests ≥ 0.95, no
answers contradicting their sources; environment limits p95 TTFT ≤ 10 s, p95 duration ≤ 15 s,
≤ $0.003 per request; vs baseline: at most 1 fewer successful attempt, facts −0.05, tools 0,
retrieval −0.05, cost and p95 duration ×1.3. Verdict file: `reports/release/gate_<run>.md`.

**Switch and rollback.** `make switch TO=candidate` → the config is validated inside the image
(`scripts/check_config.py`, prints the release it will produce) → `CONFIG=` (only that line) is
rewritten in `.env`, so a later `make up` keeps the deployed version → controlled restart of `app`
only (Postgres, dialogues, memory untouched) → `/version` must serve it → a line in
`reports/release/history.log`. `make switch TO=baseline` is the rollback. A request running at the
moment of the restart ends `failed/interrupted` (task 4); every other request records the release
that served it. Proven automatically in `test_switch_to_candidate_and_back_keeps_the_dialogue_and_records_each_version`
and live by `make switch-demo` (one dialogue across baseline → candidate → baseline).

**Document update** (live corpus): `make doc-update FILE=data/updates/upload_limits_v3.jsonl` adds
the new version, marks the previous one `obsolete` in the same transaction and re-indexes: answers
cite v3, v2 leaves search. Versions only grow: content rollback is one more version
(`upload_limits_v4.jsonl` has the v2 text).

**Demonstration**: `docs/DEMO.md` (commands + expected effects) and `make demo` (all 8 required items
on the live stack, real model, automatic verdict per item, saved to `reports/release/demo_<time>.md`).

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
src/app/           agent application: agent loop, tools, llm, proposals, memory, domain_client; rag/: chunker, embedder, indexer, search, context
prompts/           versioned system prompts (system_v1.md), selected by config prompts.system_version
scripts/           make_env, fetch_model, seed, health, search, retrieval_eval, chat, run_case, memory_reindex, fault, metrics, trace, trace_demo, demo_p1.sh
tests/             pytest (unit + DB tests on nimbus_test)
data/ tools/ reports/   supplied by the assignment, unchanged
docs/superpowers/  design specs and implementation plans
```
