"""Episodic memory store: SQLite-backed sessions/turns log.

Design goals (see plan.md Phase 5): simple, robust, deterministic.
- One session = one row in `sessions`.
- Every turn (user/assistant/tool message) = one row in `turns`, ordered by
  `turn_index` within a session.
- `recall_session()` returns the exact transcript back out — no summarization,
  no lossy transforms. Higher-level memory tiers (semantic store, working
  memory) build on top of this but this module stays dumb on purpose.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    meta TEXT
);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id),
    UNIQUE (session_id, turn_index)
);

CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, turn_index);
"""


@dataclass(frozen=True)
class Turn:
    session_id: str
    turn_index: int
    role: str
    content: str
    created_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) the episodic memory DB and ensure schema exists."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def ensure_session(conn: sqlite3.Connection, session_id: str, meta: str | None = None) -> None:
    """Create the session row if it doesn't already exist. Idempotent."""
    conn.execute(
        "INSERT OR IGNORE INTO sessions (id, created_at, meta) VALUES (?, ?, ?)",
        (session_id, _now(), meta),
    )
    conn.commit()


def log_turn(
    conn: sqlite3.Connection,
    session_id: str,
    role: str,
    content: str,
    turn_index: int | None = None,
) -> int:
    """Append a turn to a session. Creates the session if needed.

    If turn_index is omitted, it is assigned as the next sequential index for
    that session (max existing + 1, starting at 0).

    Returns the turn_index that was used.
    """
    ensure_session(conn, session_id)

    if turn_index is None:
        row = conn.execute(
            "SELECT MAX(turn_index) FROM turns WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        turn_index = 0 if row[0] is None else row[0] + 1

    conn.execute(
        "INSERT INTO turns (session_id, turn_index, role, content, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (session_id, turn_index, role, content, _now()),
    )
    conn.commit()
    return turn_index


def recall_session(conn: sqlite3.Connection, session_id: str) -> list[Turn]:
    """Return the exact transcript for a session, ordered by turn_index."""
    rows = conn.execute(
        "SELECT session_id, turn_index, role, content, created_at "
        "FROM turns WHERE session_id = ? ORDER BY turn_index ASC",
        (session_id,),
    ).fetchall()
    return [Turn(*row) for row in rows]


def list_sessions(conn: sqlite3.Connection) -> list[str]:
    """Return all known session ids, most recently created first."""
    rows = conn.execute(
        "SELECT id FROM sessions ORDER BY created_at DESC"
    ).fetchall()
    return [row[0] for row in rows]
