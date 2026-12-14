#!/usr/bin/env bash
# On the laptop: dump the whole database (custom format) to deploy/crypto_rag.dump.
# Usage: bash deploy/dump_db.sh
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a

OUT=deploy/crypto_rag.dump
echo "Dumping ${DB_NAME} to ${OUT} (several GB, takes a few minutes)..."
docker exec crypto_rag_v2_db pg_dump -U "$DB_USER" -d "$DB_NAME" -Fc -Z 6 -f /tmp/crypto_rag.dump
docker cp crypto_rag_v2_db:/tmp/crypto_rag.dump "$OUT"
docker exec crypto_rag_v2_db rm /tmp/crypto_rag.dump
ls -lh "$OUT"
echo "Copy it to the server: scp $OUT ubuntu@<server-ip>:~/rag-crypto-market-analysis/deploy/"
