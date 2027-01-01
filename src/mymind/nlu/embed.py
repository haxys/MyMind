"""Embeddings: text -> a vector, so a question finds cards that say the same thing in other words.

Reached like the language model, through an OpenAI-compatible server (Ollama by default), so there is one model
manager to install and the model can move to another machine by changing a URL.
"""

from __future__ import annotations

import httpx

from ..config import EmbedConfig
from ..core.embedding import Embedder, EmbedError
from .llm import server_said

BATCH = 32  # texts per request


class OpenAICompatEmbedder:
    def __init__(
        self, base_url: str, model: str, *, query_prefix: str = "", document_prefix: str = "", timeout_s: float = 10.0
    ):
        self.url = base_url.rstrip("/") + "/embeddings"
        self.name = model
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.timeout_s = timeout_s

    def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        prefix = self.query_prefix if query else self.document_prefix
        out: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            batch = [prefix + t for t in texts[start : start + BATCH]]
            out += self._request(batch)
        return out

    def _request(self, batch: list[str]) -> list[list[float]]:
        try:
            r = httpx.post(self.url, json={"model": self.name, "input": batch}, timeout=self.timeout_s)
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            vectors = [[float(x) for x in d["embedding"]] for d in data]
        except httpx.HTTPStatusError as e:
            raise EmbedError(f"{self.name}: {server_said(e.response)}") from e
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            raise EmbedError(f"{self.name}: {e}") from e
        if len(vectors) != len(batch):
            raise EmbedError(f"{self.name}: asked for {len(batch)} vectors, got {len(vectors)}")
        return vectors


def check(embedder: Embedder) -> None:
    """Embed one short text, so the model is loaded and known to answer. Raises EmbedError if it doesn't."""
    embedder.embed(["ready?"], query=True)


def make_embedder(cfg: EmbedConfig) -> Embedder | None:
    """The configured embedder, or None for keyword search only."""
    if cfg.backend == "none":
        return None
    if cfg.backend == "openai":
        return OpenAICompatEmbedder(
            cfg.base_url,
            cfg.model,
            query_prefix=cfg.query_prefix,
            document_prefix=cfg.document_prefix,
            timeout_s=cfg.timeout_s,
        )
    raise ValueError(f"unknown embedding backend {cfg.backend!r}; choose openai or none")
