"""One recording: streamed to the server while you speak, and listened to for silence and for a dead microphone."""

from __future__ import annotations

import logging
import platform
import queue
import threading
import time
from collections.abc import Callable
from datetime import datetime

from ..speech.audio import SAMPLE_RATE
from .connection import CaptureSession, Server
from .micdiag import diagnose

log = logging.getLogger(__name__)

MIN_CLIP_BYTES = int(SAMPLE_RATE * 2 * 0.3)  # 0.3 s of 16-bit audio: shorter is a slip of the finger
SPEECH_LEVEL = 0.02  # louder than this is speech, for stopping on silence
SEND_WAIT_S = 5  # how long to wait for the last of the audio to go out


class Capture:
    def __init__(self, silence_s: float | None = None, on_silence: Callable[[], None] | None = None):
        """`on_silence` is called once, on its own thread, `silence_s` after you stop talking (None: never)."""
        self.spoken_at = datetime.now().astimezone()
        self.silence_s = silence_s
        self.on_silence = on_silence
        self._chunks: queue.Queue[bytes | None] = queue.Queue()
        self._peak = 0.0
        self._heard_speech = False
        self._silence_since: float | None = None
        self._session: CaptureSession | None = None
        self._sender: threading.Thread | None = None

    def hear(self, pcm: bytes, level: float) -> None:
        """The next piece of audio, and how loud it is (0 to 1)."""
        self._chunks.put(pcm)
        self._peak = max(self._peak, level)
        if self.on_silence and self._fell_silent(level):
            threading.Thread(target=self.on_silence, daemon=True).start()

    def _fell_silent(self, level: float) -> bool:
        if self.silence_s is None:
            return False
        now = time.monotonic()
        if level > SPEECH_LEVEL:
            self._heard_speech, self._silence_since = True, None
            return False
        if not self._heard_speech:
            return False
        self._silence_since = self._silence_since or now
        if now - self._silence_since < self.silence_s:
            return False
        self._heard_speech = False
        return True

    def stream_to(self, server: Server) -> None:
        """Connect while you speak, and send audio as it's recorded."""
        self._sender = threading.Thread(target=self._send, args=(server,), name="mymind-sender", daemon=True)
        self._sender.start()

    def _send(self, server: Server) -> None:
        try:
            self._session = server.capture()
            self._session.start(self.spoken_at)
            while (chunk := self._chunks.get()) is not None:
                self._session.send_audio(chunk)
        except Exception as e:  # noqa: BLE001 - any network/protocol failure falls back to the offline queue
            log.warning("server unreachable: %s", e)
            self._session = None

    def end(self) -> None:
        """Nothing more will be heard."""
        self._chunks.put(None)

    def sent(self) -> CaptureSession | None:
        """Wait for the audio to go out: the session to read the reply from, or None if the server couldn't be
        reached."""
        if self._sender:
            self._sender.join(timeout=SEND_WAIT_S)
        return self._session

    def mic_problem(self, pcm: bytes) -> str | None:
        """What seems wrong with the microphone ("" if nothing); None if the clip is too short to tell."""
        if len(pcm) < MIN_CLIP_BYTES:
            return None
        problem = diagnose(self._peak, platform.system()) or ""
        if problem:
            log.warning("%s (loudest level %.4f)", problem, self._peak)
        return problem
