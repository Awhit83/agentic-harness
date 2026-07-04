#!/usr/bin/env bash
# restore.sh — restore episodic + semantic SQLite DBs from a backup archive.
# Usage: ./scripts/restore.sh <backup-archive> [--episodic-db path] [--semantic-db path]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EPISODIC_DB="${HARNESS_DB_PATH:-$REPO_ROOT/data/harness.db}"
SEMANTIC_DB="${HARNESS_SEMANTIC_DB_PATH:-$REPO_ROOT/data/semantic.db}"

if [ $# -lt 1 ]; then
  echo "Usage: $0 <backup-archive.tar.gz> [--episodic-db path] [--semantic-db path]"
  exit 1
fi
ARCHIVE="$1"
shift

while [ $# -gt 0 ]; do
  case "$1" in
    --episodic-db) shift; EPISODIC_DB="$1";;
    --semantic-db) shift; SEMANTIC_DB="$1";;
    *) echo "Unknown option: $1"; exit 1;;
  esac
  shift
done

if [ ! -f "$ARCHIVE" ]; then
  echo "ERROR: backup archive not found: $ARCHIVE"
  exit 1
fi

# Ensure target directories exist.
mkdir -p "$(dirname "$EPISODIC_DB")" "$(dirname "$SEMANTIC_DB")"

# List contents before extracting so the user can see what's in the archive.
echo "Contents of $ARCHIVE:"
tar tzf "$ARCHIVE" | sed 's/^/  /'

# Extract to a temp dir, then move files into place atomically (or as close as
# possible with cp). Using a temp dir avoids leaving partial state if tar fails.
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

tar xzf "$ARCHIVE" -C "$TMPDIR"

# Determine which files were extracted and map them to target paths.
# A typical archive contains two files: harness.db and semantic.db (or whatever
# basenames the DBs had at backup time).
EXTRACTED=("$TMPDIR"/*)
if [ "${#EXTRACTED[@]}" -eq 0 ]; then
  echo "ERROR: no files extracted from archive"
  exit 1
fi

# Simple heuristic: if exactly two files match the expected basenames, map
# directly. Otherwise use the first two files in the archive listing.
EPISODIC_BACKUP=""
SEMANTIC_BACKUP=""
for f in "${EXTRACTED[@]}"; do
  bn="$(basename "$f")"
  if [ "$bn" = "$(basename "$EPISODIC_DB")" ]; then
    EPISODIC_BACKUP="$f"
  elif [ "$bn" = "$(basename "$SEMANTIC_DB")" ]; then
    SEMANTIC_BACKUP="$f"
  fi
done

if [ -z "$EPISODIC_BACKUP" ] || [ -z "$SEMANTIC_BACKUP" ]; then
  # Fall back to positional order.
  EPISODIC_BACKUP="${EXTRACTED[0]}"
  if [ "${#EXTRACTED[@]}" -gt 1 ]; then
    SEMANTIC_BACKUP="${EXTRACTED[1]}"
  fi
fi

cp "$EPISODIC_BACKUP" "$EPISODIC_DB"
echo "Restored episodic DB: $EPISODIC_DB ($(stat --printf=%s "$EPISODIC_DB") bytes)"

if [ -n "$SEMANTIC_BACKUP" ]; then
  cp "$SEMANTIC_BACKUP" "$SEMANTIC_DB"
  echo "Restored semantic DB: $SEMANTIC_DB ($(stat --printf=%s "$SEMANTIC_DB") bytes)"
fi

echo "Restore complete from: $ARCHIVE"
