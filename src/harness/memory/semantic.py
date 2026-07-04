"""Semantic memory store: long-term, ranked-by-relevance fact storage.

Uses sqlite-vec (a small SQLite extension, no extra service to run) for
vector similarity search, embedded in the same DB file as everything else.

Two tables:
- `facts`: the human-readable fact text + metadata (tags, source episodic id).
- `vec_facts`: a vec0 virtual table holding the embedding for each fact,
  keyed by the same rowid as `facts.id`.

`search_memory()` is the only entry point callers need for retrieval.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import sqlite_vec

FACTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    tags TEXT,
    source_episodic_id TEXT,
    created_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class FactMatch:
    id: int
    text: str
    tags: str | None
    source_episodic_id: str | None
    distance: float


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: str | Path, embedding_dim: int = 768) -> sqlite3.Connection:
    """Open (creating if needed) the semantic memory DB, load sqlite-vec, and
    ensure both the facts table and the vec0 virtual table exist.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))

    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    conn.executescript(FACTS_SCHEMA)
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_facts USING vec0(embedding float[{embedding_dim}])"
    )
    conn.commit()
    return conn


def insert_fact(
    conn: sqlite3.Connection,
    text: str,
    embedding: list[float],
    tags: str | None = None,
    source_episodic_id: str | None = None,
) -> int:
    """Insert a fact + its embedding. Returns the new fact id."""
    cur = conn.execute(
        "INSERT INTO facts (text, tags, source_episodic_id, created_at) VALUES (?, ?, ?, ?)",
        (text, tags, source_episodic_id, _now()),
    )
    fact_id = cur.lastrowid
    conn.execute(
        "INSERT INTO vec_facts (rowid, embedding) VALUES (?, ?)",
        (fact_id, sqlite_vec.serialize_float32(embedding)),
    )
    conn.commit()
    return fact_id


def count_by_source(conn: sqlite3.Connection, source_episodic_id: str) -> int:
    """Count how many facts were promoted from a given episodic session."""
    row = conn.execute(
        "SELECT COUNT(*) FROM facts WHERE source_episodic_id = ?",
        (source_episodic_id,),
    ).fetchone()
    return row[0]


def search_memory(
    conn: sqlite3.Connection, query_embedding: list[float], k: int = 5
) -> list[FactMatch]:
    """Return the top-k facts ranked by embedding distance (ascending = closer)."""
    rows = conn.execute(
        """
        SELECT f.id, f.text, f.tags, f.source_episodic_id, v.distance
        FROM vec_facts v
        JOIN facts f ON f.id = v.rowid
        WHERE v.embedding MATCH ? AND k = ?
        ORDER BY v.distance ASC
        """,
        (sqlite_vec.serialize_float32(query_embedding), k),
    ).fetchall()
    return [FactMatch(*row) for row in rows]
