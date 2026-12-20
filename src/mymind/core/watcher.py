"""Watch the vault for edits made outside MyMind (Obsidian, any editor, a file share)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

log = logging.getLogger(__name__)


class _Debouncer(FileSystemEventHandler):
    """Waits for `quiet_s` of no events on a path before reporting it (editors save repeatedly)."""

    def __init__(
        self,
        is_note: Callable[[Path], bool],
        on_change: Callable[[Path], object],
        on_delete: Callable[[Path], object],
        quiet_s: float,
    ):
        self.is_note = is_note
        self.on_change = on_change
        self.on_delete = on_delete
        self.quiet_s = quiet_s
        self._timers: dict[Path, threading.Timer] = {}
        self._lock = threading.Lock()

    def _schedule(self, path: Path) -> None:
        if not self.is_note(path):
            return
        with self._lock:
            t = self._timers.pop(path, None)
            if t:
                t.cancel()
            t = threading.Timer(self.quiet_s, self._fire, args=(path,))
            t.daemon = True
            self._timers[path] = t
            t.start()

    def _fire(self, path: Path) -> None:
        with self._lock:
            self._timers.pop(path, None)
        try:
            if path.exists():
                self.on_change(path)
            else:
                self.on_delete(path)
        except Exception:
            log.exception("watcher failed to process %s", path)

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        if event.event_type in ("created", "modified", "deleted", "closed"):
            self._schedule(Path(str(event.src_path)))
        elif event.event_type == "moved":
            self._schedule(Path(str(event.src_path)))
            self._schedule(Path(str(event.dest_path)))

    def cancel_all(self) -> None:
        with self._lock:
            for t in self._timers.values():
                t.cancel()
            self._timers.clear()


class VaultWatcher:
    def __init__(
        self,
        root: Path,
        is_note: Callable[[Path], bool],
        on_change: Callable[[Path], object],
        on_delete: Callable[[Path], object],
        quiet_s: float = 2.0,
    ):
        self.root = Path(root)
        self.handler = _Debouncer(is_note, on_change, on_delete, quiet_s)
        self.observer = Observer()

    def start(self) -> None:
        self.observer.schedule(self.handler, str(self.root), recursive=True)
        self.observer.daemon = True
        self.observer.start()
        log.info("watching %s", self.root)

    def stop(self) -> None:
        self.handler.cancel_all()
        self.observer.stop()
        self.observer.join(timeout=5)
