#!/bin/bash
# Runs once, when the postgres volume is created for the first time.
# Creates roles, schemas and the vector extension for the working database
# (nimbus) and its test mirror (nimbus_test). Tables are created by Alembic.
set -euo pipefail

: "${APP_DB_PASSWORD:?}" "${DOMAIN_DB_PASSWORD:?}" "${TEST_APP_DB_PASSWORD:?}" "${TEST_DOMAIN_DB_PASSWORD:?}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<SQL
CREATE ROLE app_user LOGIN PASSWORD '${APP_DB_PASSWORD}';
CREATE ROLE domain_user LOGIN PASSWORD '${DOMAIN_DB_PASSWORD}';
CREATE ROLE test_app_user LOGIN PASSWORD '${TEST_APP_DB_PASSWORD}';
CREATE ROLE test_domain_user LOGIN PASSWORD '${TEST_DOMAIN_DB_PASSWORD}';
CREATE DATABASE nimbus_test;
REVOKE ALL ON DATABASE nimbus FROM PUBLIC;
REVOKE ALL ON DATABASE nimbus_test FROM PUBLIC;
GRANT CONNECT ON DATABASE nimbus TO app_user, domain_user;
GRANT CONNECT ON DATABASE nimbus_test TO test_app_user, test_domain_user;
SQL

setup_db() {
  local db=$1 app_role=$2 domain_role=$3
  psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$db" <<SQL
REVOKE ALL ON SCHEMA public FROM PUBLIC;
CREATE EXTENSION IF NOT EXISTS vector;
GRANT USAGE ON SCHEMA public TO ${app_role};
CREATE SCHEMA app AUTHORIZATION ${app_role};
CREATE SCHEMA domain AUTHORIZATION ${domain_role};
ALTER ROLE ${app_role} IN DATABASE ${db} SET search_path = app, public;
ALTER ROLE ${domain_role} IN DATABASE ${db} SET search_path = domain;
SQL
}

setup_db nimbus app_user domain_user
setup_db nimbus_test test_app_user test_domain_user
