"""Captures kept while the server can't be reached: one WAV file each, named for when it was spoken."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from ..speech.audio import read_wav, write_wav
from .connection import Server

log = logging.getLogger(__name__)

NAME = "%Y-%m-%dT%H%M%S%z"  # a clip's file name: when it was spoken
CHUNK = 32000  # bytes per message when sending a saved clip (1 s)


class RejectedError(Exception):
    """The server got the clip but couldn't use it (not a network problem)."""


class OfflineQueue:
    def __init__(self, folder: Path):
        self.folder = folder

    def add(self, pcm16: bytes, spoken_at: datetime) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{spoken_at.strftime(NAME)}.wav"
        write_wav(path, pcm16)
        return path

    def clips(self) -> list[Path]:
        """Oldest first."""
        return sorted(self.folder.glob("*.wav")) if self.folder.exists() else []

    def __len__(self) -> int:
        return len(self.clips())

    def send(self, server: Server, *, stopping: Callable[[], bool], sent: Callable[[str], None]) -> bool:
        """Send every clip, oldest first, deleting each once the server has it; `sent` gets each reply. A clip the
        server can't use is kept and skipped. Returns False if the server went away before the end."""
        for clip in self.clips():
            if stopping():
                return True
            try:
                reply = _send(server, clip)
            except RejectedError as e:
                log.error("the server couldn't use %s (%s); kept for now", clip.name, e)
                continue
            except Exception as e:  # noqa: BLE001 - the server went away again; try later
                log.info("upload paused: %s", e)
                return False
            clip.unlink(missing_ok=True)
            log.info("sent saved capture %s: %r", clip.name, reply)
            sent(reply)
        return True


def spoken_at(clip: Path) -> datetime:
    """When a saved clip was spoken: from its name, else when the file was written."""
    try:
        return datetime.strptime(clip.stem, NAME)
    except ValueError:
        return datetime.fromtimestamp(clip.stat().st_mtime).astimezone()


def _send(server: Server, clip: Path) -> str:
    pcm = read_wav(clip)
    session = server.capture()
    session.start(spoken_at(clip), speak=False)  # said long ago: don't read the reply out now
    for i in range(0, len(pcm), CHUNK):
        session.send_audio(pcm[i : i + CHUNK])
    reply = ""
    for ev in session.finish():
        if ev.type == "error":
            raise RejectedError(ev.text)
        if ev.type == "reply":
            reply = ev.text
    return reply
