"""Phase 14: memory backup & restore.

DoD per plan.md:
  "a backup.sh that snapshots the episodic+semantic SQLite file(s) to a
   timestamped archive, and a restore.sh that restores from a chosen archive"

Test x2: run backup then restore twice into a scratch location, confirm
byte-identical DB restored both times.
"""

from __future__ import annotations

import sqlite3
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKUP_SCRIPT = REPO_ROOT / "scripts" / "backup.sh"
RESTORE_SCRIPT = REPO_ROOT / "scripts" / "restore.sh"


def _create_test_db(path: Path, label: str) -> None:
    """Create a minimal SQLite DB with one table and one row."""
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE IF NOT EXISTS test (value TEXT)")
    conn.execute("INSERT INTO test (value) VALUES (?)", (label,))
    conn.commit()
    conn.close()


def _read_test_db(path: Path) -> str:
    conn = sqlite3.connect(str(path))
    row = conn.execute("SELECT value FROM test").fetchone()
    conn.close()
    return row[0] if row else ""


@pytest.mark.parametrize("run", [1, 2], ids=["run_1", "run_2"])
def test_backup_then_restore_byte_identical(tmp_path: Path, run: int) -> None:
    """Create two small DBs, back them up, modify originals, restore from
    backup, and verify restored files are bit-for-bit identical to a copy
    taken before modification.
    """
    episodic_db = tmp_path / "data" / "harness.db"
    semantic_db = tmp_path / "data" / "semantic.db"
    backup_dir = tmp_path / "backups"
    restore_target = tmp_path / "restored"

    episodic_db.parent.mkdir(parents=True, exist_ok=True)
    semantic_db.parent.mkdir(parents=True, exist_ok=True)
    restore_target.mkdir()

    _create_test_db(episodic_db, f"episodic-content-run{run}")
    _create_test_db(semantic_db, f"semantic-content-run{run}")

    # Snapshot originals before any modification.
    episodic_original = tmp_path / "episodic-original.db"
    semantic_original = tmp_path / "semantic-original.db"
    episodic_original.write_bytes(episodic_db.read_bytes())
    semantic_original.write_bytes(semantic_db.read_bytes())

    # --- Backup ---
    result = subprocess.run(
        [str(BACKUP_SCRIPT),
         "--episodic-db", str(episodic_db),
         "--semantic-db", str(semantic_db),
         "--backup-dir", str(backup_dir)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"backup failed:\n{result.stderr}"

    # Find the archive (there should be exactly one).
    archives = sorted(backup_dir.glob("harness-backup-*.tar.gz"))
    assert len(archives) == 1, f"expected 1 archive, found {len(archives)}"
    archive = archives[0]
    assert archive.stat().st_size > 0

    # --- Corrupt the originals (replace with different content) ---
    episodic_db.write_text("CORRUPTED")
    semantic_db.write_text("CORRUPTED")

    assert episodic_db.read_text() == "CORRUPTED"  # sanity
    assert semantic_db.read_text() == "CORRUPTED"

    # --- Restore into a fresh location so we can compare byte-for-byte ---
    restored_episodic = restore_target / "harness.db"
    restored_semantic = restore_target / "semantic.db"

    result = subprocess.run(
        [str(RESTORE_SCRIPT), str(archive),
         "--episodic-db", str(restored_episodic),
         "--semantic-db", str(restored_semantic)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"restore failed:\n{result.stderr}"

    # --- Verify byte-identical ---
    assert restored_episodic.exists(), "restored episodic DB not found"
    assert restored_semantic.exists(), "restored semantic DB not found"

    assert restored_episodic.read_bytes() == episodic_original.read_bytes(), (
        f"restored episodic DB differs from original (run {run})"
    )
    assert restored_semantic.read_bytes() == semantic_original.read_bytes(), (
        f"restored semantic DB differs from original (run {run})"
    )

    # Verify content matches too.
    assert _read_test_db(restored_episodic) == f"episodic-content-run{run}"
    assert _read_test_db(restored_semantic) == f"semantic-content-run{run}"
