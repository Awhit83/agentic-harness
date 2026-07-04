"""Phase 8 tests: working memory assembly (`build_context()`).

Per plan.md DoD: start "new session referencing old session" twice, confirm
same recalled facts appear identically both times.
"""

from __future__ import annotations

from pathlib import Path

from harness.memory import episodic, semantic
from harness.memory.working import build_context


class FakeEmbeddingClient:
    def embed(self, text: str) -> list[float]:
        seed = float(hash(text) % 1000)
        return [seed + i * 0.001 for i in range(8)]


def _setup(tmp_path: Path):
    epi_conn = episodic.get_connection(tmp_path / "episodic.db")
    sem_conn = semantic.get_connection(tmp_path / "semantic.db", embedding_dim=8)
    client = FakeEmbeddingClient()

    # Old session: a prior conversation with a few turns.
    old_session = "old-session"
    episodic.log_turn(epi_conn, old_session, "user", "my favorite color is teal")
    episodic.log_turn(epi_conn, old_session, "assistant", "noted, teal it is")
    episodic.log_turn(epi_conn, old_session, "user", "what's 2+2?")
    episodic.log_turn(epi_conn, old_session, "assistant", "4")

    # A promoted fact relevant to a new opening message.
    semantic.insert_fact(
        sem_conn,
        "the user's favorite color is teal",
        client.embed("the user's favorite color is teal"),
        source_episodic_id=old_session,
    )

    return epi_conn, sem_conn, client, old_session


def test_build_context_includes_system_prompt_and_recalls(tmp_path: Path) -> None:
    epi_conn, sem_conn, client, old_session = _setup(tmp_path)

    ctx = build_context(
        epi_conn,
        sem_conn,
        client,
        opening_message="the user's favorite color is teal",
        system_prompt="You are a helpful assistant.",
        related_session_id=old_session,
        k_facts=3,
        n_turns=2,
    )

    assert ctx.system_prompt == "You are a helpful assistant."
    assert len(ctx.semantic_recalls) == 1
    assert ctx.semantic_recalls[0].text == "the user's favorite color is teal"
    assert len(ctx.episodic_turns) == 2  # last 2 of 4 turns
    assert ctx.episodic_turns[0].content == "what's 2+2?"
    assert ctx.episodic_turns[1].content == "4"


def test_build_context_deterministic_across_two_runs(tmp_path: Path) -> None:
    """Core DoD: run build_context twice with identical inputs, confirm
    identical recalled facts and turns both times.
    """
    epi_conn, sem_conn, client, old_session = _setup(tmp_path)

    def _run():
        return build_context(
            epi_conn,
            sem_conn,
            client,
            opening_message="the user's favorite color is teal",
            system_prompt="You are a helpful assistant.",
            related_session_id=old_session,
            k_facts=3,
            n_turns=2,
        )

    ctx1 = _run()
    ctx2 = _run()

    assert ctx1.render() == ctx2.render()
    assert [f.text for f in ctx1.semantic_recalls] == [f.text for f in ctx2.semantic_recalls]
    assert [t.content for t in ctx1.episodic_turns] == [t.content for t in ctx2.episodic_turns]


def test_build_context_without_related_session_has_no_turns(tmp_path: Path) -> None:
    epi_conn, sem_conn, client, _old_session = _setup(tmp_path)

    ctx = build_context(
        epi_conn,
        sem_conn,
        client,
        opening_message="the user's favorite color is teal",
        system_prompt="You are a helpful assistant.",
    )

    assert ctx.episodic_turns == []
    assert len(ctx.semantic_recalls) >= 1


def test_render_is_stable_text_block(tmp_path: Path) -> None:
    epi_conn, sem_conn, client, old_session = _setup(tmp_path)

    ctx = build_context(
        epi_conn,
        sem_conn,
        client,
        opening_message="the user's favorite color is teal",
        system_prompt="Sys.",
        related_session_id=old_session,
        n_turns=1,
    )

    rendered = ctx.render()
    assert "Sys." in rendered
    assert "the user's favorite color is teal" in rendered
    assert "[assistant] 4" in rendered
