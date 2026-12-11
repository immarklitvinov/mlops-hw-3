#!/bin/bash
# Idempotent: creates the evaluation database nimbus_eval (a third mirror, like nimbus_test).
# Reuses the test roles, so no new secrets are needed. Runs inside the postgres container:
#   make eval-db   (= docker compose exec -T postgres bash < docker/postgres/init/20-eval-db.sh)
# On a fresh volume the postgres entrypoint runs it automatically after 10-init.sh.
set -euo pipefail

exists=$(psql -tA --username "$POSTGRES_USER" --dbname postgres -c "SELECT 1 FROM pg_database WHERE datname = 'nimbus_eval'")
if [ "$exists" = "1" ]; then
  echo "nimbus_eval: exists"
  exit 0
fi
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<SQL
CREATE DATABASE nimbus_eval;
REVOKE ALL ON DATABASE nimbus_eval FROM PUBLIC;
GRANT CONNECT ON DATABASE nimbus_eval TO test_app_user, test_domain_user;
SQL
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname nimbus_eval <<SQL
REVOKE ALL ON SCHEMA public FROM PUBLIC;
CREATE EXTENSION IF NOT EXISTS vector;
GRANT USAGE ON SCHEMA public TO test_app_user;
CREATE SCHEMA app AUTHORIZATION test_app_user;
CREATE SCHEMA domain AUTHORIZATION test_domain_user;
ALTER ROLE test_app_user IN DATABASE nimbus_eval SET search_path = app, public;
ALTER ROLE test_domain_user IN DATABASE nimbus_eval SET search_path = domain;
SQL
echo "nimbus_eval: created"
