"""Phase 5 tests: episodic memory store.

Per plan.md DoD: write a fake session, recall it, diff exact match.
Must pass twice, including once after simulating a process restart
(close the connection and reopen from the same file path).
"""

from __future__ import annotations

from pathlib import Path

from harness.memory import episodic

FAKE_TURNS = [
    ("user", "hello, remember my favorite color is teal"),
    ("assistant", "Got it, I'll remember teal is your favorite color."),
    ("user", "what's 2+2?"),
    ("assistant", "4"),
]


def _write_fake_session(db_path: Path, session_id: str) -> None:
    conn = episodic.get_connection(db_path)
    for role, content in FAKE_TURNS:
        episodic.log_turn(conn, session_id, role, content)
    conn.close()


def _assert_exact_match(db_path: Path, session_id: str) -> None:
    conn = episodic.get_connection(db_path)
    recalled = episodic.recall_session(conn, session_id)
    conn.close()

    assert len(recalled) == len(FAKE_TURNS)
    for turn, (role, content) in zip(recalled, FAKE_TURNS):
        assert turn.role == role
        assert turn.content == content
        assert turn.session_id == session_id


def test_write_and_recall_exact_match(tmp_path: Path) -> None:
    db_path = tmp_path / "harness.db"
    session_id = "test-session-1"

    _write_fake_session(db_path, session_id)
    _assert_exact_match(db_path, session_id)


def test_recall_survives_process_restart(tmp_path: Path) -> None:
    """Simulate a process restart: write with one connection, fully close it,
    then open a brand new connection from the same file path and recall.
    """
    db_path = tmp_path / "harness.db"
    session_id = "test-session-restart"

    _write_fake_session(db_path, session_id)
    # Connection from _write_fake_session is already closed at this point.
    # Re-open fresh, simulating a new process starting up.
    _assert_exact_match(db_path, session_id)


def test_ensure_session_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "harness.db"
    conn = episodic.get_connection(db_path)
    episodic.ensure_session(conn, "s1")
    episodic.ensure_session(conn, "s1")  # must not raise
    assert episodic.list_sessions(conn) == ["s1"]
    conn.close()


def test_log_turn_auto_increments_index(tmp_path: Path) -> None:
    db_path = tmp_path / "harness.db"
    conn = episodic.get_connection(db_path)
    idx0 = episodic.log_turn(conn, "s1", "user", "first")
    idx1 = episodic.log_turn(conn, "s1", "assistant", "second")
    assert idx0 == 0
    assert idx1 == 1
    conn.close()


def test_multiple_sessions_isolated(tmp_path: Path) -> None:
    db_path = tmp_path / "harness.db"
    conn = episodic.get_connection(db_path)
    episodic.log_turn(conn, "s1", "user", "hi from s1")
    episodic.log_turn(conn, "s2", "user", "hi from s2")
    conn.close()

    conn = episodic.get_connection(db_path)
    s1_turns = episodic.recall_session(conn, "s1")
    s2_turns = episodic.recall_session(conn, "s2")
    conn.close()

    assert [t.content for t in s1_turns] == ["hi from s1"]
    assert [t.content for t in s2_turns] == ["hi from s2"]
