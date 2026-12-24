#!/usr/bin/env bash
# Экспорт БД PostgreSQL (pg_dump -Fc) из контейнера art_exhibitions_db для переноса на VPS.
# Использование:
#   bash scripts/export_db.sh [path/to/output.dump]
# Без аргумента сохраняет в BACKUP_DIR (по умолчанию backups/) с меткой времени.
# Переменные: DB_CONTAINER, BACKUP_DIR; POSTGRES_USER/PASSWORD/DB читаются из .env.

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
BACKUP_DIR="${BACKUP_DIR:-$ROOT_DIR/backups}"

if ! docker ps --format '{{.Names}}' | grep -qx "$DB_CONTAINER"; then
  echo "Ошибка: контейнер $DB_CONTAINER не запущен." >&2
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
TARGET="${1:-${BACKUP_DIR}/${POSTGRES_DB}_${STAMP}.dump}"
mkdir -p "$(dirname "$TARGET")"

REMOTE="/tmp/export_${POSTGRES_DB}_${STAMP}.dump"
TMP="${TARGET}.tmp"

cleanup() {
  rm -f "$TMP"
  docker exec "$DB_CONTAINER" rm -f "$REMOTE" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Экспорт ${POSTGRES_DB} из ${DB_CONTAINER} -> ${TARGET}"
if ! docker exec -e "PGPASSWORD=${POSTGRES_PASSWORD}" "$DB_CONTAINER" \
  pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc -f "$REMOTE"; then
  echo "Ошибка: pg_dump завершился с ошибкой." >&2
  exit 1
fi

docker cp "${DB_CONTAINER}:${REMOTE}" "$TMP"
mv "$TMP" "$TARGET"
ls -lh "$TARGET"
echo "Готово. Для импорта на VPS: bash scripts/import_db.sh ${TARGET}"
