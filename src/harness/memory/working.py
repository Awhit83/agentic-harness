"""Working memory assembly: what the agent actually sees at session start.

`build_context()` is the single entry point. It stitches together:
  1. The system prompt (as given).
  2. Top-k semantic recalls relevant to the opening message.
  3. The last N episodic turns from a related prior session, if one is given.

Deterministic given the same inputs: embedding of the same text is stable,
and both underlying queries (semantic search, episodic recall) return
results in a fixed order (distance ASC for semantic, turn_index ASC for
episodic), so re-running with identical arguments produces identical output.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from harness.memory import episodic, semantic
from harness.memory.embeddings import EmbeddingClient

DEFAULT_K_FACTS = 5
DEFAULT_N_TURNS = 10


@dataclass(frozen=True)
class WorkingContext:
    system_prompt: str
    semantic_recalls: list[semantic.FactMatch]
    episodic_turns: list[episodic.Turn]

    def render(self) -> str:
        """Flatten into a single deterministic text block suitable for a
        system/context message. Kept simple and inspectable on purpose.
        """
        lines = [self.system_prompt]

        if self.semantic_recalls:
            lines.append("\n# Relevant remembered facts")
            for match in self.semantic_recalls:
                lines.append(f"- {match.text}")

        if self.episodic_turns:
            lines.append("\n# Recent related conversation")
            for turn in self.episodic_turns:
                lines.append(f"[{turn.role}] {turn.content}")

        return "\n".join(lines)


def build_context(
    episodic_conn: sqlite3.Connection,
    semantic_conn: sqlite3.Connection,
    embed_client: EmbeddingClient,
    opening_message: str,
    system_prompt: str,
    related_session_id: str | None = None,
    k_facts: int = DEFAULT_K_FACTS,
    n_turns: int = DEFAULT_N_TURNS,
) -> WorkingContext:
    """Assemble working memory for a new session.

    `related_session_id`, if given, pulls the last `n_turns` episodic turns
    from that prior session (e.g. the user picking up where they left off).
    If omitted, no episodic turns are included.
    """
    query_embedding = embed_client.embed(opening_message)
    semantic_recalls = semantic.search_memory(semantic_conn, query_embedding, k=k_facts)

    episodic_turns: list[episodic.Turn] = []
    if related_session_id is not None:
        all_turns = episodic.recall_session(episodic_conn, related_session_id)
        episodic_turns = all_turns[-n_turns:]

    return WorkingContext(
        system_prompt=system_prompt,
        semantic_recalls=semantic_recalls,
        episodic_turns=episodic_turns,
    )
