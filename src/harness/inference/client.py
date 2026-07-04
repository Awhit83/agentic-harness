"""Chat inference client: thin HTTP wrapper around a llama-server instance
running with a chat model (OpenAI-compatible /v1/chat/completions endpoint),
plus a helper to make sure a server is actually up before use.

Mirrors harness.memory.embeddings.EmbeddingClient in spirit: one job, no
retry/backoff cleverness. Callers decide how to handle a down server.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


class ChatClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8080, timeout: float = 300.0) -> None:
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=5) as resp:
                return resp.status == 200
        except urllib.error.URLError:
            return False

    def chat(self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.2) -> str:
        """Send a chat completion request. `messages` is a list of
        {"role": ..., "content": ...} dicts, OpenAI-style.
        """
        payload = json.dumps(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Could not reach chat server at {self.base_url}: {exc}"
            ) from exc
        return body["choices"][0]["message"]["content"]


def wait_for_ready(client: ChatClient, timeout: float = 300.0, poll_interval: float = 5.0) -> None:
    """Poll both /health and an actual completion request, since llama-server
    can report /health "ok" while still doing its internal warmup pass (see
    Phase 2/3 notes) - a real completion request is the only reliable signal.
    """
    deadline = time.time() + timeout
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            if client.health():
                client.chat([{"role": "user", "content": "hi"}], max_tokens=1)
                return
        except Exception as exc:  # noqa: BLE001 - still warming up
            last_err = exc
        time.sleep(poll_interval)
    raise RuntimeError(f"chat server did not become ready in time: {last_err}")


def start_server_if_needed(
    model_path: str | Path,
    host: str = "127.0.0.1",
    port: int = 8080,
    extra_args: list[str] | None = None,
) -> tuple[ChatClient, subprocess.Popen | None]:
    """Return a ready ChatClient for (host, port). If a server is already
    listening there, reuse it (Popen handle is None - caller doesn't own its
    lifecycle). Otherwise start one and return its Popen handle so the
    caller can terminate it when done.
    """
    client = ChatClient(host=host, port=port)
    if client.health():
        return client, None

    args = [
        "llama-server",
        "-m", str(model_path),
        "--host", host,
        "--port", str(port),
    ] + (extra_args or [])
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_for_ready(client)
    return client, proc
