# NimbusDesk support agent — MLOps HW3.
# Requires only Docker (with Compose v2) and make on the host; `make env` also needs python3 >= 3.10.

SHELL := /bin/bash
COMPOSE := docker compose
CONFIG ?= baseline
CONCURRENCY ?= 4
GIT_SHA := $(shell git describe --always --dirty --abbrev=7 2>/dev/null || echo unknown)
export GIT_SHA CONFIG

.DEFAULT_GOAL := help
.PHONY: help env up health seed test eval load down clean logs ps _require_env

help: ## Show available commands
	@grep -E '^[a-z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

env: ## Create .env with random secrets (never overwrites an existing one)
	@python3 scripts/make_env.py

_require_env:
	@test -f .env || { echo "No .env found. Run: make env (then put OPENROUTER_API_KEY into .env)"; exit 1; }

up: _require_env ## Build and start everything; existing data is kept
	$(COMPOSE) up -d --build --wait

health: _require_env ## Check app and required dependencies; LLM shown separately (STRICT_LLM=1 makes it required)
	@$(COMPOSE) exec -T -e STRICT_LLM=$(STRICT_LLM) app python -m scripts.health

seed: _require_env ## Load supplied data; idempotent, keeps tickets created later
	$(COMPOSE) run --rm --no-deps domain python -m scripts.seed domain
	$(COMPOSE) run --rm --no-deps app python -m scripts.seed app

test: _require_env ## Automatic checks without paid LLM calls (uses database nimbus_test)
	$(COMPOSE) --profile test run --rm --build tester

eval: ## Quality evaluation with the real model (task 7)
	@echo "make eval CONFIG=$(CONFIG): not implemented yet (task 7)"; exit 2

load: ## Load test (task 7)
	@echo "make load CONFIG=$(CONFIG) CONCURRENCY=$(CONCURRENCY): not implemented yet (task 7)"; exit 2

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
