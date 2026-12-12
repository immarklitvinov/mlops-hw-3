# NimbusDesk support agent — MLOps HW3.
# Requires Docker (with Compose v2) and make on the host; `make env`, `make chat`, `make case` need python3 >= 3.10.

SHELL := /bin/bash
COMPOSE := docker compose
# The deployed config lives in .env (CONFIG=...), written by `make switch`; `make up` must not silently revert it.
CONFIG ?= $(or $(shell sed -n 's/^CONFIG=//p' .env 2>/dev/null | tail -1),baseline)
CONCURRENCY ?= 4
GIT_SHA := $(shell git describe --always --dirty --abbrev=7 2>/dev/null || echo unknown)
export GIT_SHA CONFIG

.DEFAULT_GOAL := help
.PHONY: help env model _require_model up health seed test search retrieval-eval chat case memory-reindex fault fault-reset faults metrics trace traces-demo eval-db eval eval-compare eval-rescore judge-review load version release-check release-check-live release-gate switch doc-update demo switch-demo down clean logs ps _require_env

help: ## Show available commands
	@grep -E '^[a-z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

env: ## Create .env with random secrets (never overwrites an existing one)
	@python3 scripts/make_env.py

MODEL_DIR := models/multilingual-e5-small

model: ## Download the embedding model once into ./models (pinned revision, ~490 MB; skipped if present)
	@if command -v uv >/dev/null; then uv run --no-project --with huggingface-hub==2.5.0 python scripts/fetch_model.py $(MODEL_DIR); \
	else python3 -m pip install --quiet --user huggingface-hub==2.5.0 && python3 scripts/fetch_model.py $(MODEL_DIR); fi

_require_model:
	@test -f $(MODEL_DIR)/REVISION || { echo "Embedding model missing. Run: make model"; exit 1; }

_require_env:
	@test -f .env || { echo "No .env found. Run: make env (then put OPENROUTER_API_KEY into .env)"; exit 1; }

up: _require_env _require_model ## Build and start everything; existing data is kept
	$(COMPOSE) up -d --build --wait

health: _require_env ## Check app and required dependencies; LLM shown separately (STRICT_LLM=1 makes it required)
	@$(COMPOSE) exec -T -e STRICT_LLM=$(STRICT_LLM) app python -m scripts.health

seed: _require_env ## Load supplied data; idempotent, keeps tickets created later
	$(COMPOSE) run --rm --no-deps domain python -m scripts.seed domain
	$(COMPOSE) run --rm --no-deps app python -m scripts.seed app

test: _require_env _require_model ## Automatic checks without paid LLM calls (uses database nimbus_test)
	$(COMPOSE) --profile test run --rm --build tester

search: ## Try retrieval: make search Q="вопрос" WHO=alice [MODE=vector|hybrid] [K=5]
	@$(COMPOSE) exec -T app python -m scripts.search --user $(or $(WHO),alice) \
	  $(if $(MODE),--mode $(MODE)) $(if $(K),--k $(K)) "$(Q)"

retrieval-eval: ## Retrieval hit@k on labelled scenarios, both modes, no LLM: [SPLIT=dev|eval] [K=5]
	@$(COMPOSE) exec -T app python -m scripts.retrieval_eval --split $(or $(SPLIT),dev) $(if $(K),--k $(K))

memory-reindex: ## Rebuild the memory vector index from the source of truth [SYNC=1: only fix lag]
	@$(COMPOSE) exec -T app python -m scripts.memory_reindex $(if $(SYNC),--sync)

fault: ## Inject a fault (needs FAULTS_ENABLED=true): make fault NAME=llm_rate_limit [COUNT=2; -1 = until reset]
	@test -n "$(NAME)" || { echo "usage: make fault NAME=<fault> [COUNT=n]; see README 'Faults'"; exit 2; }
	@python3 scripts/fault.py arm $(NAME) $(or $(COUNT),1)

fault-reset: ## Disarm all injected faults
	@python3 scripts/fault.py reset

faults: ## Show armed faults
	@python3 scripts/fault.py show

metrics: ## Measurements over finished requests: [SINCE=<minutes>] [JSON=1] [OUT=reports/metrics/x.json]
	@$(COMPOSE) exec -T app python -m scripts.metrics $(if $(SINCE),--since-minutes $(SINCE)) $(if $(or $(JSON),$(OUT)),--json) $(if $(OUT),> $(OUT))
	@$(if $(OUT),echo "saved $(OUT)")

trace: ## One request as a span tree: make trace ID=<request_id> [SAVE=1 -> reports/traces/<id>.json]
	@test -n "$(ID)" || { echo "usage: make trace ID=<request_id> (X-Request-ID / request event / /trace in chat)"; exit 2; }
	@$(COMPOSE) exec -T app python -m scripts.trace $(ID)
	@$(if $(SAVE),mkdir -p reports/traces && $(COMPOSE) exec -T app python -m scripts.trace --json $(ID) > reports/traces/$(ID).json && echo "saved reports/traces/$(ID).json")

traces-demo: _require_env ## REAL model (about 1 cent): 4 reference traces for the report -> reports/traces/
	@COMPOSE="$(COMPOSE)" python3 scripts/trace_demo.py

chat: _require_env ## Talk to the agent, REAL model (costs money): make chat [WHO=alice]; /help for commands
	@python3 scripts/chat.py --user $(or $(WHO),alice)

case: _require_env ## Run one scenario on the live stack, REAL model (costs money): make case CASE=dev-08
	@test -n "$(CASE)" || { echo "usage: make case CASE=dev-08"; exit 2; }
	@python3 scripts/run_case.py $(CASE)

eval-db: _require_env ## Create the isolated evaluation database nimbus_eval if missing (idempotent)
	@$(COMPOSE) up -d --wait postgres >/dev/null
	@$(COMPOSE) exec -T postgres bash < docker/postgres/init/20-eval-db.sh

eval: _require_env _require_model eval-db ## REAL model + judge (costs money): make eval CONFIG=baseline SPLIT=dev|eval,own [REPEATS=2] [CASES=a,b] [NOJUDGE=1]
	@$(COMPOSE) --profile eval run --rm evaluator python -m evaluation.run --config $(or $(CONFIG),baseline) \
		--split $(or $(SPLIT),dev) --repeats $(or $(REPEATS),1) $(if $(CASES),--cases $(CASES)) $(if $(NOJUDGE),--no-judge)

eval-compare: ## Compare two runs: make eval-compare A=reports/eval/<baseline> B=reports/eval/<candidate> [OUT=reports/eval/compare.md]
	@test -n "$(A)" -a -n "$(B)" || { echo "usage: make eval-compare A=<run dir> B=<run dir>"; exit 2; }
	@$(COMPOSE) --profile eval run --rm --no-deps evaluator python -m evaluation.compare $(A) $(B) $(if $(OUT),--out $(OUT))

eval-rescore: ## Re-score a saved run without re-running the agent: make eval-rescore RUN=reports/eval/<run> [REJUDGE=1: re-ask the judge where its verdict is incomplete, paid, <1 cent]
	@test -n "$(RUN)" || { echo "usage: make eval-rescore RUN=reports/eval/<run> [REJUDGE=1]"; exit 2; }
	@$(COMPOSE) --profile eval run --rm evaluator python -m evaluation.rescore $(RUN) $(if $(REJUDGE),--rejudge)

judge-review: ## Manual audit of the judge: make judge-review RUN=reports/eval/<run> [SCORE=1]
	@test -n "$(RUN)" || { echo "usage: make judge-review RUN=reports/eval/<run> [SCORE=1]"; exit 2; }
	@$(COMPOSE) --profile eval run --rm --no-deps evaluator python -m evaluation.review $(RUN) $(if $(SCORE),--score)

LEVELS ?= 1,4,8
load: _require_env ## REAL model (about 8 cents): live stack, concurrency 1/4/8, 5 warm-up + 30 measured each [LEVELS=1,4,8 N=30 WARMUP=5]
	@python3 scripts/load.py --levels $(LEVELS) --n $(or $(N),30) --warmup $(or $(WARMUP),5)

# --- task 8: release ---------------------------------------------------------------------------
version: ## What is running now: release_id and the full version set (code, config, prompt, tools, index)
	@python3 scripts/release.py show

release-check: _require_env _require_model eval-db ## FREE pre-release check (no API key): tests + config check + gate set with a hostile model simulator
	$(MAKE) test
	@$(COMPOSE) --profile eval run --rm --no-deps evaluator python -m scripts.check_config $(CONFIG)
	@$(COMPOSE) --profile eval run --rm evaluator sh -c 'python -m evaluation.run --llm sim --config $(CONFIG) \
		--split gate --out reports/release/runs && python -m evaluation.gate $$(ls -d reports/release/runs/$(CONFIG)_gate_sim_* | tail -1)'

release-check-live: _require_env _require_model eval-db ## REAL model (about 1 cent), run by hand: gate set + criteria [BASE=<earlier live gate run of baseline>]
	@$(COMPOSE) --profile eval run --rm evaluator sh -c 'python -m evaluation.run --config $(CONFIG) --split gate \
		--out reports/release/runs && python -m evaluation.gate $$(ls -d reports/release/runs/$(CONFIG)_gate_2* | tail -1) \
		$(if $(BASE),--base $(BASE))'

release-gate: ## Apply release/criteria.yaml to saved runs: make release-gate CAND=reports/eval/<run> [BASE=reports/eval/<run>]
	@test -n "$(CAND)" || { echo "usage: make release-gate CAND=<run dir> [BASE=<run dir>]"; exit 2; }
	@$(COMPOSE) --profile eval run --rm --no-deps evaluator python -m evaluation.gate $(CAND) $(if $(BASE),--base $(BASE))

switch: _require_env ## Switch the running app to another config, controlled restart, dialogues kept: make switch TO=candidate|baseline
	@test -n "$(TO)" || { echo "usage: make switch TO=baseline|candidate"; exit 2; }
	@$(COMPOSE) run --rm --no-deps -T app python -m scripts.check_config $(TO)
	@python3 scripts/release.py set-config $(TO)
	@CONFIG=$(TO) $(COMPOSE) up -d --no-deps --wait app
	@python3 scripts/release.py verify $(TO)

doc-update: _require_env ## Publish a new document version into the LIVE corpus and re-index: make doc-update FILE=data/updates/upload_limits_v3.jsonl
	@test -f "$(FILE)" || { echo "usage: make doc-update FILE=<jsonl with new document versions>"; exit 2; }
	@$(COMPOSE) exec -T app python -m scripts.doc_update < $(FILE)

demo: _require_env ## REAL model (1-2 cents): the 8 required demo items on the live stack [ONLY=1,6]; item 5 needs FAULTS_ENABLED=true
	@python3 scripts/demo.py $(if $(ONLY),--only $(ONLY))

switch-demo: _require_env ## REAL model (<1 cent): one dialogue across baseline -> candidate -> back, version of every request shown
	@python3 scripts/demo.py --only 8

down: ## Stop services, keep data
	$(COMPOSE) --profile test down

clean: ## Delete ALL data of this project (volumes, network, built image). FORCE=1 skips the question
	@if [ "$(FORCE)" != "1" ]; then \
	  read -r -p "Delete all volumes of project nimbus-hw3 (dialogs, memory, tickets, traces)? [y/N] " a; \
	  [ "$$a" = "y" ] || { echo "Aborted."; exit 1; }; \
	fi
	$(COMPOSE) --profile test down -v --remove-orphans --rmi local

logs: ## Follow logs of all services
	$(COMPOSE) logs -f --tail=100

ps: ## Show service status
	$(COMPOSE) ps
