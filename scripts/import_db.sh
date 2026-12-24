#!/usr/bin/env bash
# Импорт дампа PostgreSQL (pg_dump -Fc) в контейнер art_exhibitions_db на VPS.
# Перед восстановлением остановите ботов и, при необходимости, планировщик Airflow.
# Использование:
#   bash scripts/import_db.sh path/to/exhibitions_YYYYmmdd_HHMMSS.dump
# Переменные: DB_CONTAINER, RESTORE_CLEAN (по умолчанию 1 — pg_restore --clean --if-exists;
# 0 — восстанавливать без --clean); POSTGRES_USER/PASSWORD/DB читаются из .env.
# Требуется контейнер БД уже запущенным (docker compose up -d).

set -euo pipefail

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
RESTORE_CLEAN="${RESTORE_CLEAN:-1}"

DUMP_FILE="${1:-}"
if [[ -z "$DUMP_FILE" ]]; then
  echo "Использование: bash scripts/import_db.sh <dump-file>" >&2
  exit 1
fi
if [[ ! -f "$DUMP_FILE" ]]; then
  echo "Ошибка: файл дампа не найден: $DUMP_FILE" >&2
  exit 1
fi

if ! docker ps --format '{{.Names}}' | grep -qx "$DB_CONTAINER"; then
  echo "Ошибка: контейнер $DB_CONTAINER не запущен." >&2
  exit 1
fi

REMOTE="/tmp/restore_${POSTGRES_DB}_$$.dump"
cleanup() {
  docker exec "$DB_CONTAINER" rm -f "$REMOTE" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Копирование дампа ${DUMP_FILE} в контейнер ${DB_CONTAINER}..."
docker cp "$DUMP_FILE" "${DB_CONTAINER}:${REMOTE}"

if ! docker exec "$DB_CONTAINER" pg_restore --list "$REMOTE" >/dev/null 2>&1; then
  echo "Ошибка: файл не является корректным custom-форматом pg_dump." >&2
  exit 1
fi

RESTORE_ARGS=(--no-owner)
if [[ "$RESTORE_CLEAN" != "0" ]]; then
  RESTORE_ARGS+=(--clean --if-exists)
fi

echo "Восстановление ${POSTGRES_DB} из ${DUMP_FILE}..."
if ! docker exec -e "PGPASSWORD=${POSTGRES_PASSWORD}" "$DB_CONTAINER" \
  pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" "${RESTORE_ARGS[@]}" "$REMOTE"; then
  echo "Ошибка: pg_restore завершился с ошибкой." >&2
  exit 1
fi

echo "Импорт завершён. Проверьте данные и запустите healthcheck:"
echo "  bash scripts/healthcheck.sh"
