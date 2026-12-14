#!/usr/bin/env bash
# On the server: restore deploy/crypto_rag.dump into the empty database of a fresh install.
# Run it after `docker compose ... up -d db` and BEFORE starting the other services
# (otherwise `migrate` creates empty tables first and the restore conflicts with them).
# Usage: bash deploy/restore_db.sh
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a

DUMP=deploy/crypto_rag.dump
[ -f "$DUMP" ] || { echo "$DUMP not found" >&2; exit 1; }
psql_db() { docker exec -i crypto_rag_v2_db psql -U "$DB_USER" -d "$DB_NAME" -v ON_ERROR_STOP=1 "$@"; }

TABLES=$(psql_db -At -c "select count(*) from pg_tables where schemaname = 'public'")
if [ "$TABLES" != "0" ]; then
  echo "The database already has $TABLES tables: restore only into a fresh one. Stopping." >&2
  exit 1
fi

docker cp "$DUMP" crypto_rag_v2_db:/tmp/crypto_rag.dump
# TimescaleDB needs these two calls around a restore.
psql_db -c "CREATE EXTENSION IF NOT EXISTS timescaledb; SELECT timescaledb_pre_restore();"
docker exec crypto_rag_v2_db pg_restore -U "$DB_USER" -d "$DB_NAME" --no-owner -j 4 /tmp/crypto_rag.dump \
  || echo "pg_restore reported errors (above); TimescaleDB usually only warns about extension comments - check the counts below." >&2
psql_db -c "SELECT timescaledb_post_restore();"
docker exec crypto_rag_v2_db rm /tmp/crypto_rag.dump

echo "Check:"
psql_db -At -c "select 'articles', count(*) from articles union all select 'chunks', count(*) from chunks union all select 'candles', count(*) from candles union all select 'forecasts', count(*) from forecasts"
