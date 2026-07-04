"""Phase 7 tests: explicit promotion tool (`remember()`).

Per plan.md DoD: simulate an agent calling the tool twice in a session,
confirm fact persisted, cap enforced, linkage intact — run twice.

Uses a fake embedding client (deterministic, no server needed) since this
phase is about the promotion/cap/linkage mechanics, not embedding quality
(that's already covered by Phase 6's real-model integration test).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.memory import semantic
from harness.memory.promotion import PromotionCapExceeded, remember


class FakeEmbeddingClient:
    """Deterministic fake: embedding = [hash(text) % 1000] repeated, so the
    same text always maps to the same vector without needing a real server.
    """

    def embed(self, text: str) -> list[float]:
        seed = float(hash(text) % 1000)
        return [seed + i * 0.001 for i in range(8)]


def _new_semantic_conn(tmp_path: Path):
    return semantic.get_connection(tmp_path / "semantic.db", embedding_dim=8)


def test_remember_persists_fact_with_linkage(tmp_path: Path) -> None:
    conn = _new_semantic_conn(tmp_path)
    client = FakeEmbeddingClient()
    session_id = "session-abc"

    fact_id = remember(conn, client, session_id, "the sky is blue", tags="color")

    results = semantic.search_memory(conn, client.embed("the sky is blue"), k=1)
    assert results[0].id == fact_id
    assert results[0].text == "the sky is blue"
    assert results[0].tags == "color"
    assert results[0].source_episodic_id == session_id
    conn.close()


def test_remember_twice_in_same_session_both_persist(tmp_path: Path) -> None:
    conn = _new_semantic_conn(tmp_path)
    client = FakeEmbeddingClient()
    session_id = "session-abc"

    id1 = remember(conn, client, session_id, "fact one", tags="a")
    id2 = remember(conn, client, session_id, "fact two", tags="b")

    assert id1 != id2
    assert semantic.count_by_source(conn, session_id) == 2
    conn.close()


def test_cap_enforced_per_session(tmp_path: Path) -> None:
    conn = _new_semantic_conn(tmp_path)
    client = FakeEmbeddingClient()
    session_id = "session-spammy"
    cap = 3

    for i in range(cap):
        remember(conn, client, session_id, f"fact {i}", cap_per_session=cap)

    assert semantic.count_by_source(conn, session_id) == cap

    with pytest.raises(PromotionCapExceeded):
        remember(conn, client, session_id, "one fact too many", cap_per_session=cap)

    # cap violation must not have written a partial/extra row
    assert semantic.count_by_source(conn, session_id) == cap
    conn.close()


def test_cap_is_per_session_not_global(tmp_path: Path) -> None:
    conn = _new_semantic_conn(tmp_path)
    client = FakeEmbeddingClient()
    cap = 2

    remember(conn, client, "session-a", "a fact", cap_per_session=cap)
    remember(conn, client, "session-a", "a fact 2", cap_per_session=cap)
    # session-b starts fresh, should not be blocked by session-a's cap
    remember(conn, client, "session-b", "b fact", cap_per_session=cap)

    assert semantic.count_by_source(conn, "session-a") == cap
    assert semantic.count_by_source(conn, "session-b") == 1
    conn.close()
