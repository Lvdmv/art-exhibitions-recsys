#!/usr/bin/env bash
# Бэкап PostgreSQL из контейнера art_exhibitions_db.
# Использование: bash scripts/backup_db.sh
# Переменные: DB_CONTAINER, BACKUP_DIR, KEEP_DAYS (по умолчанию 14 дней).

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
KEEP_DAYS="${KEEP_DAYS:-14}"

if ! docker ps --format '{{.Names}}' | grep -qx "$DB_CONTAINER"; then
  echo "Ошибка: контейнер $DB_CONTAINER не запущен." >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"

STAMP="$(date +%Y%m%d_%H%M%S)"
REMOTE="/tmp/backup_${POSTGRES_DB}_${STAMP}.dump"
TARGET="${BACKUP_DIR}/${POSTGRES_DB}_${STAMP}.dump"
TMP="${TARGET}.tmp"

cleanup() {
  rm -f "$TMP"
  docker exec "$DB_CONTAINER" rm -f "$REMOTE" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Бэкап ${POSTGRES_DB} из ${DB_CONTAINER} -> ${TARGET}"
if ! docker exec -e "PGPASSWORD=${POSTGRES_PASSWORD}" "$DB_CONTAINER" \
  pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc -f "$REMOTE"; then
  echo "Ошибка: pg_dump завершился с ошибкой." >&2
  exit 1
fi

docker cp "${DB_CONTAINER}:${REMOTE}" "$TMP"
mv "$TMP" "$TARGET"
ls -lh "$TARGET"

# Ротация старых бэкапов
find "$BACKUP_DIR" -maxdepth 1 -type f -name "${POSTGRES_DB}_*.dump" \
  -mtime +"$KEEP_DAYS" -print -delete
