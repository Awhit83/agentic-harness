"""Embedding client: thin HTTP wrapper around a llama-server instance running
in --embedding mode (OpenAI-compatible /v1/embeddings endpoint).

Kept deliberately dumb: one function, one job. No retries/backoff magic here —
callers (e.g. semantic store tests, working memory assembly) decide how to
handle a down server.
"""

from __future__ import annotations

import urllib.error
import urllib.request
import json


class EmbeddingClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8099, timeout: float = 30.0) -> None:
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        """Return the embedding vector for a single piece of text."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of texts, in the same order."""
        payload = json.dumps({"input": texts}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Could not reach embedding server at {self.base_url}: {exc}"
            ) from exc

        # /v1/embeddings returns data items possibly out of order; sort by index.
        items = sorted(body["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]
