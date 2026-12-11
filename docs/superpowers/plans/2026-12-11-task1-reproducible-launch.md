# Task 1 — Reproducible Launch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** From a clean clone, `make env && make up && make seed && make health` brings up app + domain service + Postgres/pgvector + Phoenix; data survives restarts; re-seed is idempotent.

**Architecture:** One Python image runs two FastAPI services (`app`, `domain`) with different commands. One Postgres DB `nimbus` with schemas `app` and `domain` owned by separate roles; a mirror DB `nimbus_test` with separate test roles. Alembic migrations per schema run at container start. Tests run in a `tester` compose service (profile `test`).

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, SQLAlchemy 2 (Core) + psycopg 3, Alembic, pydantic-settings, PyYAML, httpx, pytest; uv for locking; Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-11-task1-reproducible-launch-design.md`

## Global Constraints

- Images: `pgvector/pgvector:0.8.7-pg17`, `arizephoenix/phoenix:version-22.1.0`, `python:3.12.16-slim-bookworm`.
- Compose project name `nimbus-hw3`; host ports bound to `127.0.0.1`: postgres `55432`, domain `8001`, app `8000`, phoenix `6006`.
- Python deps locked by `uv.lock` with `[tool.uv] exclude-newer = "2026-11-27T00:00:00Z"`.
- Secrets only in `.env` (gitignored and dockerignored); `SecretStr` for key and passwords.
- `app_user` has no privileges on schema `domain`; `domain_user` none on `app`.
- Tests never call `openrouter.ai`; `OPENROUTER_API_KEY` empty in `tester`.
- `data/`, `tools/`, `reports/` copied verbatim from `../mlops-hw-3-base`.
- Ticket ids: `T` + sequence value; after seed the sequence is ≥ max numeric id (currently 200 → first new `T201`).

## Review Focus

1. Concurrent `POST /v1/tickets` with same `(user, Idempotency-Key)` → exactly one ticket. Test: `test_idempotent_concurrent_same_key` (Task 4).
2. `make env` run twice → `.env` unchanged (tokens stable). Test: `test_make_env_does_not_overwrite` (Task 1).
3. `make seed` run before `make up` / on empty DB after `make clean` → works (migrations applied by `run`). Covered by acceptance script (Task 7).
4. Unknown `service_id` / region in path → `404`/`422`, never `500`. Test: `test_status_unknown_service_404`, `test_status_bad_region_422` (Task 4).
5. Missing/empty `Authorization` header or `Bearer` with whitespace → `401`. Test: `test_auth_missing_or_unknown_401` (Task 4).

---

## File Structure

```
Makefile, docker-compose.yml, Dockerfile, .dockerignore, .env.example, pyproject.toml, uv.lock, README.md
config/baseline.yaml
docker/postgres/init/10-init.sh          roles, schemas, vector ext, nimbus_test
src/common/settings.py                   pydantic-settings: env + secrets
src/common/config.py                     AgentConfig model + load_config(name)
src/common/db.py                         make_engine(url) helpers
src/domain/main.py                       FastAPI app factory create_app(settings)
src/domain/auth.py                       token → Identity
src/domain/tickets.py                    create/get ticket + idempotency
src/domain/schemas.py                    pydantic request/response models
src/app/main.py                          FastAPI: /health, /health/llm, /version
src/app/health.py                        component checks
migrations/{app,domain}/{env.py,versions/0001_init.py}, alembic_{app,domain}.ini
scripts/make_env.py, scripts/seed.py, scripts/health.py, scripts/demo_p1.sh
tests/conftest.py, tests/test_make_env.py, tests/test_config.py, tests/test_db_roles.py,
tests/test_domain_api.py, tests/test_seed.py, tests/test_app_health.py, tests/test_no_llm_calls.py
```

---

### Task 1: Repo bootstrap, deps, image, `.env` generation

**Files:** Create `pyproject.toml`, `uv.lock`, `Dockerfile`, `.dockerignore`, `.env.example`, `scripts/make_env.py`, `tests/test_make_env.py`; copy `data/ tools/ reports/`.

**Interfaces — Produces:** `.env` keys: `POSTGRES_PASSWORD, APP_DB_PASSWORD, DOMAIN_DB_PASSWORD, TEST_APP_DB_PASSWORD, TEST_DOMAIN_DB_PASSWORD, NIMBUS_TOKEN_ALICE, NIMBUS_TOKEN_ANTON, NIMBUS_TOKEN_OLGA, NIMBUS_TOKEN_BORIS, OPENROUTER_API_KEY, CONFIG=baseline, FAULTS_ENABLED=false`. `scripts.make_env.main(root: Path) -> int`.

- [ ] Step 1: copy data, run `python3 tools/validate_data.py` → `OK: 27 documents; ...`.
- [ ] Step 2: tests `test_make_env_creates_with_random_secrets` (all secret keys non-empty, `len>=32`, pairwise distinct; `OPENROUTER_API_KEY=` empty) and `test_make_env_does_not_overwrite` (second call returns 0, file bytes identical).
- [ ] Step 3: implement `make_env.py` (stdlib only, `secrets.token_urlsafe(32)`, fills every `KEY=` line whose name ends with `_PASSWORD` or starts with `NIMBUS_TOKEN_`).
- [ ] Step 4: `pyproject.toml` (deps + dev group pytest), `uv lock`; Dockerfile: install uv, `uv sync --frozen --no-install-project`, `PYTHONPATH=/srv/src:/srv`, `ARG GIT_SHA` → `ENV GIT_SHA`. `.dockerignore` excludes `.env*` (keeps `.env.example`), `.git`, `.venv`, `runs`.
- [ ] Step 5: `uv run pytest tests/test_make_env.py` PASS; commit.

### Task 2: Settings and versioned config

**Files:** `src/common/settings.py`, `src/common/config.py`, `config/baseline.yaml`, `tests/test_config.py`.

**Interfaces — Produces:**
- `class Settings(BaseSettings)`: `app_database_url: SecretStr|None`, `domain_database_url: SecretStr|None`, `openrouter_api_key: SecretStr = ""`, `config: str = "baseline"`, `config_dir: Path = Path("config")`, `domain_base_url = "http://domain:8001"`, `phoenix_base_url = "http://phoenix:6006"`, `tokens: dict[str,str]` built from `NIMBUS_TOKEN_*` env (token→user_id, user_id lowercased), `faults_enabled: bool = False`, `git_sha: str = "unknown"`.
- `class AgentConfig(BaseModel, extra="forbid")` with nested `llm, prompts, retrieval, budgets` exactly as spec §5.6; `load_config(name: str, config_dir: Path) -> tuple[AgentConfig, str]` returns config and sha256 hex of file bytes.

- [ ] Step 1: tests `test_baseline_loads` (`config_version == "baseline-0.1.0"`, model `anthropic/claude-haiku-5.5`), `test_unknown_field_rejected` (tmp yaml with `llm.temprature` → `ValidationError`), `test_settings_repr_hides_key` (key `sk-or-secret` not in `repr(settings)` nor `str`), `test_tokens_from_env` (`NIMBUS_TOKEN_ALICE=t1` → `{"t1":"alice"}`).
- [ ] Step 2: implement; tests PASS; commit.

### Task 3: Postgres init, roles, migrations, tester service

**Files:** `docker/postgres/init/10-init.sh`, `docker-compose.yml` (postgres + tester only for now), `migrations/app/*`, `migrations/domain/*`, `alembic_app.ini`, `alembic_domain.ini`, `src/common/db.py`, `tests/conftest.py`, `tests/test_db_roles.py`.

**Interfaces — Produces:**
- DBs `nimbus` (roles `app_user`, `domain_user`) and `nimbus_test` (roles `test_app_user`, `test_domain_user`); each role owns its schema; `REVOKE ALL ON SCHEMA public FROM PUBLIC`; extension `vector` in both DBs.
- Tables exactly per spec §5.3, plus `domain.ticket_seq` sequence. Alembic `version_table_schema` = own schema.
- `common.db.make_engine(url: str) -> Engine`; `run_migrations(schema: Literal["app","domain"], url: str) -> None` (alembic command API).
- conftest fixtures: `app_engine`, `domain_engine` (session-scoped, run migrations on test DB), autouse `clean_db` truncating all tables + reset sequence.

- [ ] Step 1: test `test_app_role_cannot_read_domain` (`SELECT * FROM domain.accounts` as test_app_user → `ProgrammingError` containing `permission denied`), and symmetric `test_domain_role_cannot_read_app`, `test_vector_extension_present`.
- [ ] Step 2: run `make test` → FAIL (no tables). Implement init + migrations. Re-run → PASS. Commit.

### Task 4: Domain HTTP service

**Files:** `src/domain/{main,auth,schemas,tickets}.py`, `tests/test_domain_api.py`.

**Interfaces — Produces:** `domain.main.create_app(settings: Settings, engine: Engine) -> FastAPI`; module-level `app` for uvicorn. Endpoints per spec §5.4. `Identity(user_id, tenant_id, role)`. `TicketIn(service_id: str, subject: str[1..200], description: str[1..4000], priority: Literal["P1","P2","P3","P4"])`. Request hash = sha256 of `json.dumps(body.model_dump(), sort_keys=True, ensure_ascii=False)`.

Create algorithm (one transaction): `nextval` → insert ticket → `INSERT idempotency_keys … ON CONFLICT DO NOTHING RETURNING ticket_id`; if nothing returned → rollback, read existing key row: same hash → `200` + existing ticket, else `409`. Unknown `service_id` in body → `422`.

- [ ] Step 1: tests with seeded fixture rows (identities/accounts/statuses/T100,T101,T200 inserted directly): `test_auth_missing_or_unknown_401`, `test_account_is_own_tenant_ignores_query`, `test_status_default_region` (alice → upload/eu → `degraded`), `test_status_unknown_service_404`, `test_status_bad_region_422`, `test_ticket_visibility` (matrix from spec §5.10.5), `test_create_requires_idempotency_key_400`, `test_create_then_replay_200_same_id`, `test_same_key_other_body_409`, `test_same_key_other_user_creates_new`, `test_idempotent_concurrent_same_key` (8 threads, same key/body → one row, all responses same ticket_id).
- [ ] Step 2: FAIL → implement → PASS; commit.

### Task 5: Seed

**Files:** `scripts/seed.py`, `tests/test_seed.py`.

**Interfaces — Produces:** `seed_domain(engine, data_dir: Path) -> dict[str, tuple[int,int]]` and `seed_app(engine, data_dir) -> dict[...]` returning `{table: (inserted, skipped)}`; CLI `python -m scripts.seed {domain|app}` uses `DOMAIN_DATABASE_URL`/`APP_DATABASE_URL`, runs migrations first, prints the dict as a table.

- [ ] Step 1: tests `test_seed_twice_no_duplicates` (second run: inserted 0 everywhere; counts 4/2/6/3 and 27 docs), `test_seed_keeps_api_ticket` (create via API → seed → still present, `origin='api'`), `test_seed_sets_sequence` (after seed first created ticket id `T201`).
- [ ] Step 2: FAIL → implement → PASS; commit.

### Task 6: App skeleton, health, full compose, Makefile

**Files:** `src/app/{main,health}.py`, `scripts/health.py`, `docker-compose.yml` (all services), `Makefile`, `tests/test_app_health.py`, `tests/test_no_llm_calls.py`.

**Interfaces — Produces:** `GET /health` → `{"status":"ok"|"degraded"|"fail","components":{"postgres":..,"vector":..,"domain":..,"phoenix":..}}` (required: postgres, vector, domain; phoenix only degrades); `GET /health/llm` → `{"status":"ok"|"no_key"|"unauthorized"|"unreachable","latency_ms":int}` via `GET https://openrouter.ai/api/v1/key`; `GET /version` → `{"git_sha","config_version","config_sha256"}`. `scripts/health.py` exit codes per spec §5.8 (`STRICT_LLM`).

- [ ] Step 1: tests `test_version_reports_config_hash`, `test_health_llm_no_key` (empty key → `no_key`, no HTTP made), `test_no_llm_calls` (autouse fixture in conftest patches `httpx` transport to raise on host `openrouter.ai`; this test asserts the guard fires).
- [ ] Step 2: implement; Makefile targets per spec §5.8 (`up` checks `.env`, passes `GIT_SHA`; `clean` confirms unless `FORCE=1`; `eval`/`load` exit 2); compose healthchecks + `depends_on: service_healthy`, phoenix with `PHOENIX_WORKING_DIR` volume.
- [ ] Step 3: `make up && make seed && make health` → all green except LLM if no key; `make test` PASS; commit.

### Task 7: README, demo script, acceptance run

**Files:** `README.md`, `scripts/demo_p1.sh`.

- [ ] Step 1: `demo_p1.sh` automates spec §5.11 (create ticket as alice via curl → down/up → ticket persists → seed → still persists; insert row in `app.conversations` before restart and read it after).
- [ ] Step 2: README: quickstart, command table, `make clean` consequences, roles/ports, how to fill key.
- [ ] Step 3: full acceptance from fresh `git clone` into tmp dir; commit.
