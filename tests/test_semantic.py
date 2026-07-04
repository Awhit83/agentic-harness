"""Phase 6 tests: semantic memory store (sqlite-vec + embedding model).

Fast unit tests below use synthetic embeddings (no server needed) to verify
storage/ranking mechanics in isolation. The integration test at the bottom
spins up a real llama-server with the Phase 1 embeddinggemma model and
exercises the actual DoD: insert known facts, query with two different
phrasings, confirm the correct fact comes back top-1 both times.
"""

from __future__ import annotations

import socket
import subprocess
import time
from pathlib import Path

import pytest

from harness.memory import semantic
from harness.memory.embeddings import EmbeddingClient

REPO_ROOT = Path(__file__).resolve().parent.parent
EMBEDDING_MODEL = REPO_ROOT / "models" / "embeddinggemma-300M-Q8_0.gguf"


def _fake_embedding(seed: float, dim: int = 8) -> list[float]:
    """Deterministic, cheap fake embedding for fast unit tests. Vectors with
    the same seed are identical; nearby seeds are nearby in space.
    """
    return [seed + i * 0.001 for i in range(dim)]


def test_insert_and_search_exact_match(tmp_path: Path) -> None:
    db_path = tmp_path / "semantic.db"
    conn = semantic.get_connection(db_path, embedding_dim=8)

    id_a = semantic.insert_fact(conn, "the sky is blue", _fake_embedding(1.0), tags="color")
    semantic.insert_fact(conn, "grass is green", _fake_embedding(5.0), tags="color")
    semantic.insert_fact(conn, "water boils at 100C", _fake_embedding(9.0), tags="physics")

    results = semantic.search_memory(conn, _fake_embedding(1.0), k=1)

    assert len(results) == 1
    assert results[0].id == id_a
    assert results[0].text == "the sky is blue"
    conn.close()


def test_search_returns_top_k_ranked(tmp_path: Path) -> None:
    db_path = tmp_path / "semantic.db"
    conn = semantic.get_connection(db_path, embedding_dim=8)

    semantic.insert_fact(conn, "fact near 1", _fake_embedding(1.0))
    semantic.insert_fact(conn, "fact near 1.01", _fake_embedding(1.01))
    semantic.insert_fact(conn, "fact far away", _fake_embedding(50.0))

    results = semantic.search_memory(conn, _fake_embedding(1.0), k=2)

    assert len(results) == 2
    assert results[0].text == "fact near 1"
    assert results[1].text == "fact near 1.01"
    # closer match must have smaller distance
    assert results[0].distance <= results[1].distance
    conn.close()


def test_source_episodic_id_linkage_persists(tmp_path: Path) -> None:
    db_path = tmp_path / "semantic.db"
    conn = semantic.get_connection(db_path, embedding_dim=8)

    semantic.insert_fact(
        conn, "linked fact", _fake_embedding(2.0), source_episodic_id="session-42"
    )
    results = semantic.search_memory(conn, _fake_embedding(2.0), k=1)

    assert results[0].source_episodic_id == "session-42"
    conn.close()


# ---------------------------------------------------------------------------
# Integration test: real embedding model via llama-server
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_health(client: EmbeddingClient, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            vec = client.embed("healthcheck")
            if vec:
                return
        except Exception as exc:  # noqa: BLE001 - server still warming up
            last_err = exc
        time.sleep(2)
    raise RuntimeError(f"embedding server did not become ready in time: {last_err}")


@pytest.mark.skipif(not EMBEDDING_MODEL.exists(), reason="embedding model not downloaded")
def test_real_embedding_semantic_recall_across_phrasings() -> None:
    port = _free_port()
    proc = subprocess.Popen(
        [
            "llama-server",
            "-m", str(EMBEDDING_MODEL),
            "--embedding",
            "--port", str(port),
            "--host", "127.0.0.1",
            "-ngl", "0",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        client = EmbeddingClient(host="127.0.0.1", port=port)
        _wait_for_health(client)

        facts = [
            "The user's favorite color is teal.",
            "The project deadline is next Friday.",
            "The home server is an HP ProLiant DL360 Gen9.",
        ]

        db_path = Path.cwd() / "_tmp_semantic_test.db"
        if db_path.exists():
            db_path.unlink()
        conn = semantic.get_connection(db_path, embedding_dim=768)
        try:
            for fact in facts:
                semantic.insert_fact(conn, fact, client.embed(fact))

            phrasings = [
                "what color does the user like best?",
                "which colour do they prefer?",
            ]
            for phrasing in phrasings:
                results = semantic.search_memory(conn, client.embed(phrasing), k=1)
                assert results, f"no results for phrasing: {phrasing}"
                assert results[0].text == facts[0], (
                    f"expected favorite-color fact top-1 for '{phrasing}', "
                    f"got: {results[0].text}"
                )
        finally:
            conn.close()
            if db_path.exists():
                db_path.unlink()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
