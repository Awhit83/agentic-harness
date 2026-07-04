"""Phase 11 tests: CLI entrypoint / orchestrator.

Per plan.md DoD: run `harness chat` twice (new session then resume),
confirm it starts, responds, and logs to episodic store correctly both
times.

Starts real llama-server instances (chat model + embedding model) once for
the whole module, since each cold start has real warmup lag (see Phase 2/3
notes) - reusing them keeps this test suite reasonably fast while still
exercising the real inference path end to end.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest

from harness.inference.client import ChatClient, wait_for_ready
from harness.memory import episodic, semantic
from harness.memory.embeddings import EmbeddingClient
from harness.cli import run_chat_turn

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAT_MODEL = REPO_ROOT / "models" / "ornith-1.0-9b-Q5_K_M.gguf"
EMBEDDING_MODEL = REPO_ROOT / "models" / "embeddinggemma-300M-Q8_0.gguf"

pytestmark = pytest.mark.skipif(
    not (CHAT_MODEL.exists() and EMBEDDING_MODEL.exists()),
    reason="chat/embedding models not downloaded",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def chat_client():
    port = _free_port()
    proc = subprocess.Popen(
        ["llama-server", "-m", str(CHAT_MODEL), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = ChatClient(host="127.0.0.1", port=port, timeout=300)
    try:
        wait_for_ready(client, timeout=180)
        yield client
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)


@pytest.fixture(scope="module")
def embed_client():
    port = _free_port()
    proc = subprocess.Popen(
        [
            "llama-server", "-m", str(EMBEDDING_MODEL), "--embedding",
            "--host", "127.0.0.1", "--port", str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = EmbeddingClient(host="127.0.0.1", port=port, timeout=60)

    deadline = time.time() + 90
    last_err = None
    while time.time() < deadline:
        try:
            client.embed("healthcheck")
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(3)
    else:
        proc.terminate()
        raise RuntimeError(f"embedding server did not become ready: {last_err}")

    try:
        yield client
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)


def test_chat_new_session_then_resume(tmp_path: Path, chat_client, embed_client) -> None:
    episodic_conn = episodic.get_connection(tmp_path / "episodic.db")
    semantic_conn = semantic.get_connection(tmp_path / "semantic.db", embedding_dim=768)
    session_id = "cli-test-session"

    # --- Run 1: new session ---
    reply1 = run_chat_turn(
        session_id,
        "Hello! Please respond with a short greeting.",
        episodic_conn,
        semantic_conn,
        chat_client,
        embed_client,
    )
    assert reply1
    assert isinstance(reply1, str)

    turns_after_1 = episodic.recall_session(episodic_conn, session_id)
    assert len(turns_after_1) == 2
    assert turns_after_1[0].role == "user"
    assert turns_after_1[0].content == "Hello! Please respond with a short greeting."
    assert turns_after_1[1].role == "assistant"
    assert turns_after_1[1].content == reply1

    # --- Run 2: resume the same session ---
    reply2 = run_chat_turn(
        session_id,
        "What did I just say to you?",
        episodic_conn,
        semantic_conn,
        chat_client,
        embed_client,
    )
    assert reply2
    assert isinstance(reply2, str)

    turns_after_2 = episodic.recall_session(episodic_conn, session_id)
    assert len(turns_after_2) == 4
    assert turns_after_2[2].role == "user"
    assert turns_after_2[2].content == "What did I just say to you?"
    assert turns_after_2[3].role == "assistant"
    assert turns_after_2[3].content == reply2
    # The first two turns must be untouched by the resume.
    assert turns_after_2[0].content == turns_after_1[0].content
    assert turns_after_2[1].content == turns_after_1[1].content

    episodic_conn.close()
    semantic_conn.close()


def test_chat_domain_allowlist_wired_through(tmp_path: Path, chat_client, embed_client) -> None:
    """Sanity check that run_chat_turn accepts and threads a domain
    allowlist through to the loop, without requiring an actual browser call
    in this simple-planner smoke test.
    """
    episodic_conn = episodic.get_connection(tmp_path / "episodic2.db")
    semantic_conn = semantic.get_connection(tmp_path / "semantic2.db", embedding_dim=768)

    reply = run_chat_turn(
        "allowlist-test-session",
        "Just say hi.",
        episodic_conn,
        semantic_conn,
        chat_client,
        embed_client,
        domain_allowlist={"docs.python.org"},
    )
    assert reply

    episodic_conn.close()
    semantic_conn.close()
