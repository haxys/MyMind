"""Staying connected: checking the server in the background, and sending it what was saved while it was away."""

from __future__ import annotations

import threading
from collections.abc import Callable

from .config import ClientConfig
from .link import Backoff, Reach, ServerLink
from .offline import OfflineQueue

RETRY_FIRST_S = 2.0  # the first retry after the server stops answering; doubles up to cfg.retry_max_s


class Watcher:
    def __init__(  # noqa: PLR0913 - what it watches, and whom it tells
        self,
        cfg: ClientConfig,
        link: ServerLink,
        saved: OfflineQueue,
        *,
        busy: Callable[[], bool],
        on_reach: Callable[[Reach], None],
        on_sent: Callable[[str], None],
    ):
        """`busy`: a capture is under way; `on_reach` hears whether the server answers, and `on_sent` the reply to each
        saved capture."""
        self.cfg = cfg
        self.link = link
        self.saved = saved
        self.busy = busy
        self.on_reach = on_reach
        self.on_sent = on_sent
        self._poke = threading.Event()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stopping.clear()
        self._thread = threading.Thread(target=self._loop, name="mymind-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        self._poke.set()
        if self._thread:
            self._thread.join(timeout=5)

    def check_now(self) -> None:
        self._poke.set()

    def _loop(self) -> None:
        backoff = Backoff(RETRY_FIRST_S, self.cfg.retry_max_s)
        while not self._stopping.is_set():
            self._poke.wait(self._check(backoff))
            self._poke.clear()

    def _check(self, backoff: Backoff) -> float:
        """Check the server once; returns how long to wait before the next check."""
        if self.busy():
            return self.cfg.check_every_s  # a capture under way says enough about the server
        if not self.link.paired and not self.link.pair_with_this_computer():
            self.on_reach(Reach.DOWN)
            return backoff.next()
        reach = self.link.check()
        self.on_reach(reach)
        if reach is Reach.UP:
            backoff.reset()
            if not self.saved.send(self.link.server, stopping=self._stopping.is_set, sent=self.on_sent):
                self.on_reach(Reach.DOWN)
            return self.cfg.check_every_s
        if reach is Reach.DOWN and backoff.at_most and self.link.follow():
            backoff.reset()
            return 0
        return backoff.next()
