"""What isn't working right now, part by part, for /api/status and the web page's warnings."""

from __future__ import annotations

import threading


class Health:
    """One problem per part (stt, tts, llm, embeddings, backup): the latest replaces the last, `fine` clears it."""

    def __init__(self) -> None:
        self._problems: dict[str, str] = {}
        self._lock = threading.Lock()

    def problem(self, part: str, message: str) -> None:
        with self._lock:
            self._problems[part] = message

    def fine(self, part: str) -> None:
        with self._lock:
            self._problems.pop(part, None)

    def listed(self) -> list[str]:
        with self._lock:
            return [f"{part}: {message}" for part, message in self._problems.items()]
