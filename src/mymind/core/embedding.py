"""Keeping every card's vector up to date. The models themselves live in `nlu.embed`; this is what the memory
needs from one."""

from __future__ import annotations

import logging
import threading
from typing import Protocol

from .index import Index, vector_blob

log = logging.getLogger(__name__)
BATCH = 64  # cards per request


class EmbedError(Exception):
    """No vectors: the server isn't running, timed out, or replied with something unexpected."""


class Embedder(Protocol):
    name: str  # the model; vectors from different models can't be compared

    def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        """One vector per text. `query`: the text is a question rather than a card (some models embed them
        differently)."""
        ...


class Vectors:
    """Embeds new and changed cards, in the background so a save never waits for the model."""

    def __init__(self, index: Index, embedder: Embedder | None):
        self.index = index
        self.embedder: Embedder | None = None
        self._lock = threading.Lock()  # one pass at a time
        self._state = threading.Lock()
        self._wanted = self._running = False
        self.use(embedder)

    def use(self, embedder: Embedder | None) -> None:
        """Switch model (or to none). A different model embeds every card again, in the background."""
        self.embedder = embedder
        if embedder:
            self.index.use_embedding_model(embedder.name)

    def missing(self) -> int:
        """Embed every card that has no vector yet. Returns how many were embedded. If the model isn't reachable,
        stops quietly: those cards are found by keyword until the next try."""
        if self.embedder is None:
            return 0
        done = 0
        with self._lock:
            while batch := self.index.unembedded(BATCH):
                try:
                    vectors = self.embedder.embed([text for _, texts in batch for text in texts])
                except EmbedError as e:
                    log.warning("embedding paused, %d card(s) waiting: %s", len(batch), e)
                    break
                parts = ((note_id, part) for note_id, texts in batch for part in range(len(texts)))
                self.index.store_vectors(
                    (note_id, part, vector_blob(v)) for (note_id, part), v in zip(parts, vectors, strict=True)
                )
                done += len(batch)
        return done

    def soon(self) -> None:
        """Embed what's missing in the background; a pass already running goes round again."""
        if self.embedder is None:
            return
        with self._state:
            self._wanted = True
            if self._running:
                return
            self._running = True
        threading.Thread(target=self._in_background, name="embed", daemon=True).start()

    def _in_background(self) -> None:
        while True:
            with self._state:
                if not self._wanted:
                    self._running = False
                    return
                self._wanted = False
            self.missing()
