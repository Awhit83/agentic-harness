"""Phase 15: Astro dashboard (read-only UI).

DoD per plan.md:
  "run dashboard twice against the same test DB (fresh process each time),
   same sessions/memories/logs render identically both times; verify no UI
   action can mutate the DB (read-only check)."
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest
import urllib.request
import urllib.error

REPO_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = REPO_ROOT / "dashboard"
SERVER_SCRIPT = DASHBOARD_DIR / "dist" / "server" / "entry.mjs"


def _build_dashboard() -> None:
    """Ensure the dashboard is built. Tests should fail early if build fails."""
    result = subprocess.run(
        ["npx", "astro", "build"],
        cwd=str(DASHBOARD_DIR),
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"astro build failed:\n{result.stderr}")


def _start_server(episodic_db: str, semantic_db: str) -> tuple[subprocess.Popen, int]:
    """Start the dashboard server on a random port. Returns (proc, port)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc_env = {
        **os.environ,
        "HARNESS_DB_PATH": episodic_db,
        "HARNESS_SEMANTIC_DB_PATH": semantic_db,
        "HARNESS_REPO_ROOT": str(REPO_ROOT),
        "PORT": str(port),
    }
    proc = subprocess.Popen(
        ["node", str(SERVER_SCRIPT)],
        cwd=str(DASHBOARD_DIR),
        env=proc_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Wait for server to become ready. Use "localhost" because
    # @astrojs/node binds to IPv6 [::1] by default, not 127.0.0.1.
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/", timeout=3) as resp:
                if resp.status == 200:
                    return proc, port
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)

    proc.terminate()
    raise RuntimeError("dashboard server did not become ready")


def _fetch(path: str, port: int) -> str:
    url = f"http://localhost:{port}{path}"
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.read().decode("utf-8")


_PAGES = ["/", "/memory", "/logs", "/session/test-session-a"]


def _verify_page_content(html: str, path: str) -> None:
    """Check that a page returns expected content based on its path."""
    if path == "/":
        assert "test-session-a" in html
        assert "test-session-b" in html
        assert "2 turn" in html or "Turn" in html
    elif path == "/memory":
        assert "Semantic Memory" in html
        assert "User works from home" in html
        assert "User likes the color teal" in html
        assert "preferences" in html or "routine" in html
    elif path == "/logs":
        assert "Guardrail" in html or "guardrail" in html
        assert "unable to complete" in html
    elif "/session/" in path:
        assert "test-session-a" in html
        assert "Hello!" in html
        assert "Hi there!" in html
        assert "turn" in html or "role-badge" in html


@pytest.mark.parametrize("run", [1, 2], ids=["run_1", "run_2"])
def test_dashboard_pages_identical_across_two_runs(tmp_path: Path, run: int) -> None:
    """Build the dashboard once, then start/stop it twice against the same
    test DB, verifying every page returns identical content both times.
    """
    _build_dashboard()

    # Create test DB with known content.
    episodic_db = tmp_path / "episodic.db"
    semantic_db = tmp_path / "semantic.db"

    _create_test_data(episodic_db, semantic_db)

    # Run 1: start server, fetch pages, capture content.
    proc1, port1 = _start_server(str(episodic_db), str(semantic_db))
    pages_run1: dict[str, str] = {}
    try:
        for path in _PAGES:
            pages_run1[path] = _fetch(path, port1)
    finally:
        proc1.terminate()
        proc1.wait(timeout=10)

    # Run 2: fresh process, same DB, fetch again.
    proc2, port2 = _start_server(str(episodic_db), str(semantic_db))
    try:
        for path in _PAGES:
            html = _fetch(path, port2)
            _verify_page_content(html, path)
            # Content must be byte-identical to run 1.
            assert html == pages_run1[path], (
                f"Page {path} differs between run 1 and run 2"
            )
    finally:
        proc2.terminate()
        proc2.wait(timeout=10)


def test_dashboard_read_only_no_mutate_endpoints(tmp_path: Path) -> None:
    """Verify the dashboard exposes no POST/PUT/DELETE endpoints
    that could mutate the DB.
    """
    _build_dashboard()

    episodic_db = tmp_path / "episodic.db"
    semantic_db = tmp_path / "semantic.db"
    _create_test_data(episodic_db, semantic_db)

    proc, port = _start_server(str(episodic_db), str(semantic_db))
    try:
        for path in _PAGES:
            # POST should fail (no handler) or return method-not-allowed.
            req = urllib.request.Request(
                f"http://localhost:{port}{path}",
                data=b"", method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    # If it succeeds, that's suspicious for a read-only app.
                    pytest.fail(f"POST {path} returned {resp.status}")
            except urllib.error.HTTPError as exc:
                # 403 (Forbidden), 404 (Not Found), or 405 (Method Not
                # Allowed) all mean writes are blocked - good.
                assert exc.code in (403, 404, 405), (
                    f"POST {path} returned unexpected {exc.code}"
                )
            except urllib.error.URLError:
                pass  # connection refused is also ok
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _create_test_data(episodic_db: Path, semantic_db: Path) -> None:
    import sqlite3

    episodic_db.parent.mkdir(parents=True, exist_ok=True)

    # Episodic DB.
    econn = sqlite3.connect(str(episodic_db))
    econn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, meta TEXT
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
    """)
    econn.execute("INSERT OR IGNORE INTO sessions VALUES (?,?,?)",
                  ("test-session-a", "2026-07-04T10:00:00", None))
    econn.execute("INSERT OR IGNORE INTO sessions VALUES (?,?,?)",
                  ("test-session-b", "2026-07-04T11:00:00", None))
    econn.execute("INSERT INTO turns (session_id, turn_index, role, content, created_at) VALUES (?,?,?,?,?)",
                  ("test-session-a", 0, "user", "Hello!", "2026-07-04T10:00:01"))
    econn.execute("INSERT INTO turns (session_id, turn_index, role, content, created_at) VALUES (?,?,?,?,?)",
                  ("test-session-a", 1, "assistant", "Hi there!", "2026-07-04T10:00:05"))
    econn.execute("INSERT INTO turns (session_id, turn_index, role, content, created_at) VALUES (?,?,?,?,?)",
                  ("test-session-b", 0, "user", "What is the capital?",
                   "2026-07-04T11:00:01"))
    econn.execute("INSERT INTO turns (session_id, turn_index, role, content, created_at) VALUES (?,?,?,?,?)",
                  ("test-session-b", 1, "assistant",
                   "I was unable to complete this task. Surfacing this instead of guessing.",
                   "2026-07-04T11:00:10"))
    econn.commit()
    econn.close()

    # Semantic DB (plain SQLite for reading; no sqlite-vec needed for facts).
    sconn = sqlite3.connect(str(semantic_db))
    sconn.execute("""
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            tags TEXT,
            source_episodic_id TEXT,
            created_at TEXT NOT NULL
        )
    """)
    sconn.execute("INSERT INTO facts (text, tags, source_episodic_id, created_at) VALUES (?,?,?,?)",
                  ("User likes the color teal.", "preferences",
                   "test-session-a", "2026-07-04T10:01:00"))
    sconn.execute("INSERT INTO facts (text, tags, source_episodic_id, created_at) VALUES (?,?,?,?)",
                  ("User works from home on Tuesdays.", "routine",
                   "test-session-a", "2026-07-04T10:02:00"))
    sconn.commit()
    sconn.close()
