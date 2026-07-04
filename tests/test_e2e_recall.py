"""Phase 12: end-to-end multi-session recall.

Scenario:
1. Session A establishes a fact in episodic memory and promotes it into the
   semantic store via the explicit remember() tool.
2. Session B (a new session, representing a later conversation) searches the
   semantic memory for that fact and also pulls the exact daily/episodic
   transcript from session A.

The goal is to exercise the full memory pipeline end to end without needing a
real LLM or embedding server.
"""

from __future__ import annotations

from pathlib import Path

from harness.memory import episodic, semantic
from harness.memory import promotion


class FakeEmbeddingClient:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        if "color" in text.lower():
            return [1.0 + i * 0.0 for i in range(self.dim)]
        return [5.0 + i * 0.0 for i in range(self.dim)]


def test_session_a_promotes_fact_and_session_b_recalls_it(tmp_path: Path) -> None:
    episodic_conn = episodic.get_connection(tmp_path / "episodic.db")
    semantic_conn = semantic.get_connection(tmp_path / "semantic.db", embedding_dim=8)
    embed_client = FakeEmbeddingClient(dim=8)

    source_session = "session-a"
    later_session = "session-b"

    episodic.log_turn(
        episodic_conn,
        source_session,
        "user",
        "The user's favorite color is teal.",
    )
    episodic.log_turn(
        episodic_conn,
        source_session,
        "assistant",
        "I will remember that.",
    )

    fact_id = promotion.remember(
        semantic_conn,
        embed_client,
        source_session,
        "The user's favorite color is teal.",
        tags="preferences",
    )
    assert fact_id > 0

    episodic.log_turn(
        episodic_conn,
        later_session,
        "user",
        "What color do you remember the user likes?",
    )

    results = semantic.search_memory(
        semantic_conn,
        embed_client.embed("What color do you remember the user likes?"),
        k=1,
    )
    assert len(results) == 1
    assert results[0].text == "The user's favorite color is teal."
    assert results[0].source_episodic_id == source_session

    transcript = episodic.recall_session(episodic_conn, source_session)
    assert [turn.role for turn in transcript] == ["user", "assistant"]
    assert [turn.content for turn in transcript] == [
        "The user's favorite color is teal.",
        "I will remember that.",
    ]

    episodic_conn.close()
    semantic_conn.close()
