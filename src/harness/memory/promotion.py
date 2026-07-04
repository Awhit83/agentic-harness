"""Explicit promotion tool: the only path from episodic memory into the
long-term semantic store.

This deliberately mirrors the MemGPT idea of agent-driven promotion, without
pulling in MemGPT/Letta as a dependency: the agent calls `remember(fact, tags)`
when it decides something is worth keeping long-term. Everything else stays
in the (cheap, exact, unranked) episodic log.

Guardrail: a hard cap on promotions per session prevents an agent from
spamming the semantic store (e.g. if it gets stuck in a loop calling the
tool repeatedly — see Phase 9's hook registry for the loop-level guardrails
that complement this one).
"""

from __future__ import annotations

import sqlite3

from harness.memory import semantic
from harness.memory.embeddings import EmbeddingClient

DEFAULT_CAP_PER_SESSION = 20


class PromotionCapExceeded(Exception):
    """Raised when a session has already promoted its max allowed facts."""


def remember(
    semantic_conn: sqlite3.Connection,
    embed_client: EmbeddingClient,
    session_id: str,
    fact: str,
    tags: str | None = None,
    cap_per_session: int = DEFAULT_CAP_PER_SESSION,
) -> int:
    """Promote a fact from episodic memory into the semantic store.

    Returns the new fact id. Raises PromotionCapExceeded if `session_id` has
    already promoted `cap_per_session` facts — the caller (agent loop) should
    treat this as a hard stop, not something to silently swallow.
    """
    existing = semantic.count_by_source(semantic_conn, session_id)
    if existing >= cap_per_session:
        raise PromotionCapExceeded(
            f"session {session_id!r} has already promoted {existing} facts "
            f"(cap is {cap_per_session})"
        )

    embedding = embed_client.embed(fact)
    return semantic.insert_fact(
        semantic_conn,
        fact,
        embedding,
        tags=tags,
        source_episodic_id=session_id,
    )
