#!/usr/bin/env bash
# Проверка здоровья деплоя на VPS:
#   - контейнер PostgreSQL, pg_isready и SELECT 1;
#   - контейнеры ботов (если профиль bots запущен);
#   - Airflow webserver/scheduler (если стек Airflow запущен).
# Использование: bash scripts/healthcheck.sh
# Код возврата: 0 — всё проверенное в порядке, 1 — есть ошибка.

set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

env_value() {
  local key="$1" default_value="$2" line=""
  if [[ -f .env ]]; then
    line="$(grep -E "^[[:space:]]*${key}=" .env | tail -n 1 || true)"
  fi
  if [[ -n "$line" ]]; then
    line="${line#*=}"
    line="${line%$'\r'}"
    line="${line%\"}"
    line="${line#\"}"
    line="${line%\'}"
    line="${line#\'}"
  fi
  printf '%s' "${line:-$default_value}"
}

DB_CONTAINER="${DB_CONTAINER:-art_exhibitions_db}"
POSTGRES_USER="$(env_value POSTGRES_USER user)"
POSTGRES_PASSWORD="$(env_value POSTGRES_PASSWORD password)"
POSTGRES_DB="$(env_value POSTGRES_DB exhibitions)"

FAILED=0
ok()   { echo "[OK]   $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; FAILED=1; }

container_status() {
  docker inspect --format '{{.State.Status}}' "$1" 2>/dev/null || true
}

container_health() {
  docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$1" 2>/dev/null || true
}

# --- PostgreSQL ---
if docker ps --format '{{.Names}}' | grep -qx "$DB_CONTAINER"; then
  ok "контейнер БД $DB_CONTAINER запущен"
  if docker exec "$DB_CONTAINER" pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB" >/dev/null 2>&1; then
    ok "pg_isready ($POSTGRES_USER/$POSTGRES_DB)"
  else
    fail "pg_isready не прошёл"
  fi
  if [[ "$(docker exec -e "PGPASSWORD=${POSTGRES_PASSWORD}" "$DB_CONTAINER" \
      psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tAc 'SELECT 1' 2>/dev/null | tr -d '[:space:]')" == "1" ]]; then
    ok "SELECT 1"
  else
    fail "psql SELECT 1 не выполнен"
  fi
else
  fail "контейнер БД $DB_CONTAINER не запущен"
fi

# --- Боты (профиль bots) ---
for bot in art_exhibitions_vk_bot art_exhibitions_vk_recs_bot; do
  if docker ps -a --format '{{.Names}}' | grep -qx "$bot"; then
    status="$(container_status "$bot")"
    if [[ "$status" == "running" ]]; then
      ok "бот $bot запущен"
    else
      fail "бот $bot в состоянии '${status:-unknown}' (см. docker compose logs $bot)"
    fi
  else
    warn "бот $bot не создан (профиль bots не запущен) — пропуск"
  fi
done

# --- Airflow ---
airflow_seen=0
for svc in airflow-webserver airflow-scheduler; do
  name="$(docker ps -a --format '{{.Names}}' | grep -E "airflow-${svc}-[0-9]+" | head -n 1 || true)"
  if [[ -n "$name" ]]; then
    airflow_seen=1
    status="$(container_status "$name")"
    if [[ "$status" != "running" ]]; then
      fail "$svc ($name) в состоянии '${status:-unknown}'"
      continue
    fi
    health="$(container_health "$name")"
    if [[ "$health" == "healthy" || "$health" == "none" ]]; then
      ok "$svc ($name) запущен (health: $health)"
    else
      fail "$svc ($name) health: $health"
    fi
    if [[ "$svc" == "airflow-webserver" ]]; then
      if docker exec "$name" curl --fail --silent --max-time 10 \
          http://localhost:8080/health >/dev/null 2>&1; then
        ok "Airflow /health отвечает"
      else
        fail "Airflow /health не отвечает"
      fi
    fi
  fi
done
if [[ "$airflow_seen" -eq 0 ]]; then
  warn "стек Airflow не запущен — пропуск"
fi

if [[ "$FAILED" -ne 0 ]]; then
  echo "Итог: есть ошибки."
  exit 1
fi
echo "Итог: всё проверенное в порядке."
