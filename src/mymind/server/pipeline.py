"""What happens to a capture: speech-to-text, then the assistant decides and answers, then text-to-speech."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np

from ..answering import Meanwhile, Reply, quietly
from ..assistant import Assistant
from ..core.service import MemoryService
from ..speech.audio import SAMPLE_RATE, encode_opus
from ..speech.stt import STT
from ..speech.tts import TTS

log = logging.getLogger(__name__)


@dataclass
class Turn:
    device: str
    transcript: str = ""
    reply: str = ""
    asks: bool = False  # the reply asks a question: the next thing said answers it
    waits_s: float | None = None  # how long that question stays open (an interview's); None: until the next capture
    matches: list[dict[str, Any]] = field(default_factory=list)  # for a question: the cards found, best first
    audio_path: str | None = None
    timings: dict[str, float] = field(default_factory=dict)


class Pipeline:
    def __init__(  # noqa: PLR0913 - the pipeline's parts
        self,
        mymind: MemoryService,
        stt: STT,
        tts: TTS,
        assistant: Assistant,
        *,
        keep_audio: bool = False,
        language_of: Callable[[str], str] = lambda _device: "en",
        voice_for: Callable[[str], str | None] = lambda _language: None,
    ):
        self.mymind = mymind
        self.assistant = assistant
        self.stt = stt
        self.language_of = language_of  # device -> the language it speaks and hears
        self.voice_for = voice_for  # language -> its voice (None: the configured one)
        self.tts = tts
        self.keep_audio = keep_audio
        self._stt_lock = threading.Lock()  # one transcription at a time keeps memory predictable
        self._tts_lock = threading.Lock()
        self.pending_saves: list[threading.Thread] = []

    def wait_for_saves(self, timeout: float = 10.0) -> None:
        for t in self.pending_saves:
            t.join(timeout)
        self.pending_saves = [t for t in self.pending_saves if t.is_alive()]

    def hear(
        self, audio: np.ndarray, device: str, spoken_at: datetime | None = None, meanwhile: Meanwhile = quietly
    ) -> Turn:
        """`meanwhile`: says something at once, when the reply will take a while."""
        turn = Turn(device=device)
        turn.timings["audio_s"] = round(audio.size / SAMPLE_RATE, 2)
        t0 = time.perf_counter()
        names = self.mymind.index.names_by_use(date.today())
        with self._stt_lock:
            turn.transcript = self.stt.transcribe(audio, hints=names, language=self.language_of(device))
        turn.timings["stt_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if self.keep_audio and audio.size:
            # Encoding and writing Opus takes tens of ms: do it off the reply's critical path
            when = spoken_at or datetime.now().astimezone()
            rel = self.mymind.vault.audio_path(when, device)
            path = self.mymind.vault.abs(rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".part").touch()  # reserve the name so a parallel capture can't take it

            def save() -> None:
                try:
                    path.write_bytes(encode_opus(audio, SAMPLE_RATE))
                except Exception:
                    log.exception("could not save recording %s", rel)
                finally:
                    path.with_suffix(".part").unlink(missing_ok=True)

            t = threading.Thread(target=save, name="mymind-save-audio", daemon=True)
            t.start()
            self.pending_saves = [x for x in self.pending_saves if x.is_alive()] + [t]
            turn.audio_path = rel

        t1 = time.perf_counter()
        reply = self.respond(turn.transcript, device, spoken_at, meanwhile)
        turn.reply, turn.asks, turn.waits_s = reply.text, reply.asks, reply.waits_s
        turn.matches = [asdict(m) for m in reply.matches]
        turn.timings["respond_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        return turn

    def respond(
        self, text: str, device: str, spoken_at: datetime | None = None, meanwhile: Meanwhile = quietly
    ) -> Reply:
        if not text:
            return Reply(self.assistant.replies(self.language_of(device))("didnt_catch"))
        return self.assistant.handle(text, device, spoken_at, language=self.language_of(device), meanwhile=meanwhile)

    def ask(self, question: str, device: str) -> Reply:
        """Only answer `question` from the vault: nothing said is saved, and `device`'s conversation is untouched."""
        language = self.language_of(device)
        if not question:
            return Reply(self.assistant.replies(language)("didnt_catch"))
        return self.assistant.answer(question, datetime.now().astimezone(), language=language)

    def use_speech(self, stt: STT | None = None, tts: TTS | None = None) -> None:
        """Switch speech recognition and/or voice; a reply being spoken finishes in the old voice."""
        if stt:
            self.stt = stt
        if tts:
            with self._tts_lock:
                self.tts = tts

    def speak(self, text: str, device: str) -> Iterator[tuple[np.ndarray, int]]:
        """`text` spoken in the voice for `device`'s language."""
        voice = self.voice_for(self.language_of(device))
        with self._tts_lock:
            yield from self.tts.synth(text, voice)
