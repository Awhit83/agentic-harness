#!/usr/bin/env bash
# backup.sh — snapshot episodic + semantic SQLite DBs to a timestamped archive.
# Usage: ./scripts/backup.sh [--episodic-db path] [--semantic-db path] [--backup-dir path]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EPISODIC_DB="${HARNESS_DB_PATH:-$REPO_ROOT/data/harness.db}"
SEMANTIC_DB="${HARNESS_SEMANTIC_DB_PATH:-$REPO_ROOT/data/semantic.db}"
BACKUP_DIR="${HARNESS_BACKUP_DIR:-$REPO_ROOT/backups}"

while [ $# -gt 0 ]; do
  case "$1" in
    --episodic-db) shift; EPISODIC_DB="$1";;
    --semantic-db) shift; SEMANTIC_DB="$1";;
    --backup-dir)  shift; BACKUP_DIR="$1";;
    *) echo "Unknown option: $1"; exit 1;;
  esac
  shift
done

mkdir -p "$BACKUP_DIR"

TIMESTAMP="$(date --utc +%Y%m%dT%H%M%SZ)"
ARCHIVE="$BACKUP_DIR/harness-backup-$TIMESTAMP.tar.gz"

# Verify source files exist before archiving.
MISSING=()
[ -f "$EPISODIC_DB" ] || MISSING+=("$EPISODIC_DB")
[ -f "$SEMANTIC_DB" ] || MISSING+=("$SEMANTIC_DB")
if [ "${#MISSING[@]}" -gt 0 ]; then
  echo "ERROR: source DB file(s) not found:"
  for f in "${MISSING[@]}"; do echo "  $f"; done
  exit 1
fi

tar czf "$ARCHIVE" -C "$(dirname "$EPISODIC_DB")" "$(basename "$EPISODIC_DB")" \
                     -C "$(dirname "$SEMANTIC_DB")" "$(basename "$SEMANTIC_DB")"

echo "Backup created: $ARCHIVE"
echo "  episodic: $(basename "$EPISODIC_DB") ($(stat --printf=%s "$EPISODIC_DB") bytes)"
echo "  semantic: $(basename "$SEMANTIC_DB") ($(stat --printf=%s "$SEMANTIC_DB") bytes)"
echo "  archive:  $(stat --printf=%s "$ARCHIVE") bytes"
