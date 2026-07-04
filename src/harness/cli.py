"""CLI entrypoint / orchestrator: wires inference + memory + loop/hooks +
MCP tools into one runnable chat session.

Usage:
    python -m harness.cli chat --session-id my-session --message "hello"

Design per Phase 11's DoD - one command, wiring everything together:
- inference: harness.inference.client.ChatClient (llama-server chat model)
- memory:    harness.memory.{episodic,semantic,working,promotion}
- loop/hooks: harness.loop.loop.run_loop, driven through the hook registry
- MCP tools: harness.mcp.client (Context7, playwright-mcp) - registered as
  available tools the loop *could* call; not exercised by the simple
  planner below unless the LLM's own output (in a smarter planner) asks
  for them. Wiring is real and testable independently (see test_mcp.py).

Each chat turn runs a small, honest 2-step loop:
  iteration 0: call the LLM once via the `llm_generate` tool - this goes
               through pre_tool_call (schema/rate-limit) and post_tool_call
               (repetition detector) just like any other tool call.
  iteration 1: the planner reports FinishStep(claim=reply, evidence=reply).
               Because `reply` is the literal string that llm_generate just
               returned, it's already in observed_results - pre_finish's
               safe-outputs gate passes because the claim is trivially
               grounded in real observed output, not fabricated.

This keeps ordinary conversation simple and fast while still running every
turn through the same guardrail machinery a more autonomous, multi-tool task
would use.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from harness.inference.client import ChatClient
from harness.loop.loop import AgentState, FinishStep, ToolCallStep, run_loop
from harness.memory import episodic, promotion, semantic
from harness.memory.embeddings import EmbeddingClient
from harness.memory.working import build_context
from harness.mcp.client import McpClient, context7_config, playwright_config

REPO_ROOT = Path(__file__).resolve().parents[2]

TOOL_SCHEMAS = {
    "llm_generate": ["prompt"],
    "search_memory": ["query"],
    "remember": ["fact"],
    "context7_lookup": ["query", "library_name"],
    "browser_navigate": ["url"],
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def make_executor(
    chat_client: ChatClient,
    embed_client: EmbeddingClient,
    episodic_conn,
    semantic_conn,
    session_id: str,
    domain_allowlist: set[str] | None,
):
    """Build the tool executor closure used by the agent loop for one
    session. Each tool is dispatched by name; MCP tools spin up their own
    short-lived subprocess per call (simple, if not the fastest - fine for
    a chat session's cadence).
    """

    def executor(tool_name: str, args: dict) -> Any:
        if tool_name == "llm_generate":
            return chat_client.chat([{"role": "user", "content": args["prompt"]}])

        if tool_name == "search_memory":
            query_embedding = embed_client.embed(args["query"])
            matches = semantic.search_memory(semantic_conn, query_embedding, k=args.get("k", 5))
            return [m.text for m in matches]

        if tool_name == "remember":
            fact_id = promotion.remember(
                semantic_conn, embed_client, session_id, args["fact"], tags=args.get("tags")
            )
            return f"remembered fact id={fact_id}"

        if tool_name == "context7_lookup":
            async def _lookup():
                async with McpClient(context7_config()) as client:
                    return str(
                        await client.call_tool(
                            "resolve-library-id",
                            {"query": args["query"], "libraryName": args["library_name"]},
                        )
                    )

            return asyncio.run(_lookup())

        if tool_name == "browser_navigate":
            async def _navigate():
                async with McpClient(playwright_config(headless=True)) as client:
                    return str(await client.call_tool("browser_navigate", {"url": args["url"]}))

            return asyncio.run(_navigate())

        raise ValueError(f"executor has no handler for tool: {tool_name!r}")

    return executor


def make_planner():
    """The simple, honest 2-step planner described in the module docstring."""

    def planner(state: AgentState):
        if state["iteration"] == 0:
            return ToolCallStep(tool_name="llm_generate", args={"prompt": state["_prompt"]})
        reply = state["observed_results"][-1]
        return FinishStep(claim=reply, evidence=reply)

    return planner


def run_chat_turn(
    session_id: str,
    user_message: str,
    episodic_conn,
    semantic_conn,
    chat_client: ChatClient,
    embed_client: EmbeddingClient,
    domain_allowlist: set[str] | None = None,
    system_prompt: str = "You are a helpful, honest local assistant.",
    max_tokens: int = 256,
) -> str:
    """Run exactly one chat turn: assemble working memory, run the guarded
    loop to get a reply, log both turns to the episodic store. Returns the
    assistant's reply text.

    Resuming a session is just calling this again with the same session_id -
    build_context() pulls that session's own prior turns automatically.
    """
    context = build_context(
        episodic_conn,
        semantic_conn,
        embed_client,
        opening_message=user_message,
        system_prompt=system_prompt,
        related_session_id=session_id,
    )
    prompt = f"{context.render()}\n\n[user] {user_message}"

    episodic.log_turn(episodic_conn, session_id, "user", user_message)

    executor = make_executor(
        chat_client, embed_client, episodic_conn, semantic_conn, session_id, domain_allowlist
    )
    planner = make_planner()

    def wrapped_planner(state: AgentState):
        # Stash the assembled prompt in state for iteration 0; AgentState is
        # a plain dict so this extra key is harmless to the rest of the loop.
        state = {**state, "_prompt": prompt}
        return planner(state)

    final_state = run_loop(
        session_id=session_id,
        planner=wrapped_planner,
        executor=executor,
        tool_schemas=TOOL_SCHEMAS,
        domain_allowlist=domain_allowlist,
        max_iterations=4,
        repetition_window=3,
    )

    if final_state["status"] != "done":
        reply = final_state["message"] or "(no response - guardrail halted the loop)"
    else:
        reply = final_state["message"]

    episodic.log_turn(episodic_conn, session_id, "assistant", reply)
    return reply


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness")
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="Start or resume a chat session")
    chat.add_argument("--session-id", required=True)
    chat.add_argument("--message", required=True, help="User message for this turn")
    chat.add_argument("--db-path", default=_env("HARNESS_DB_PATH", "./data/harness.db"))
    chat.add_argument(
        "--semantic-db-path", default=_env("HARNESS_SEMANTIC_DB_PATH", "./data/semantic.db")
    )
    chat.add_argument("--chat-model-path", default=_env("HARNESS_CHAT_MODEL_PATH", ""))
    chat.add_argument(
        "--embedding-model-path", default=_env("HARNESS_EMBEDDING_MODEL_PATH", "")
    )
    chat.add_argument("--chat-host", default=_env("HARNESS_LLAMA_SERVER_HOST", "127.0.0.1"))
    chat.add_argument("--chat-port", type=int, default=8080)
    chat.add_argument("--embedding-host", default="127.0.0.1")
    chat.add_argument("--embedding-port", type=int, default=8099)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "chat":
        episodic_conn = episodic.get_connection(args.db_path)
        semantic_conn = semantic.get_connection(args.semantic_db_path)
        chat_client = ChatClient(host=args.chat_host, port=args.chat_port)
        embed_client = EmbeddingClient(host=args.embedding_host, port=args.embedding_port)

        reply = run_chat_turn(
            args.session_id, args.message, episodic_conn, semantic_conn, chat_client, embed_client
        )
        print(reply)
        episodic_conn.close()
        semantic_conn.close()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
