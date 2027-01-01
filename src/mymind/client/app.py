"""Client state machine: push-to-talk → stream audio → play reply. UI-agnostic (the tray subscribes to it)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ..speech.audio import chirp
from . import audio_io
from .capture import MIN_CLIP_BYTES, Capture
from .config import ClientConfig
from .connection import CaptureSession
from .link import Reach, ServerLink
from .offline import OfflineQueue
from .show import match_lines
from .watching import Watcher

if TYPE_CHECKING:
    from .pairing import Paired

log = logging.getLogger(__name__)

WARN_BEFORE_S = 5


class State(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    CONFIRM = "confirm"  # the reply asked a yes-or-no question: the next capture is the answer
    OFFLINE = "offline"  # server unreachable; captures are queued
    ERROR = "error"
    PAUSED = "paused"


BUSY = (State.LISTENING, State.THINKING, State.SPEAKING)
SHOWN_AS = {Reach.UP: State.IDLE, Reach.DOWN: State.OFFLINE, Reach.REFUSED: State.ERROR}


class AudioInput(Protocol):
    """A microphone that is open only between start() and stop()."""

    @property
    def active(self) -> bool: ...

    def start(self) -> None: ...

    def stop(self) -> bytes: ...


class AudioOutput(Protocol):
    def play(self, audio: np.ndarray, sample_rate: int) -> None: ...

    def on_idle(self, cb: Callable[[], None] | None) -> None: ...


MicFactory = Callable[[Callable[[bytes, float], None], str | None], AudioInput]


class ClientApp:
    def __init__(  # noqa: PLR0913 - keyword-only injection points: microphone, speaker, local pairing
        self,
        cfg: ClientConfig,
        token: str,
        cert_pem: str,
        *,
        mic: MicFactory = audio_io.Recorder,
        speaker: AudioOutput | None = None,
        pair_here: Callable[[], Paired | None] | None = None,
        find_server: Callable[[str], str | None] | None = None,
    ):
        """`token` and `cert_pem` are empty until paired; see `ServerLink` for `pair_here` and `find_server`."""
        self.cfg = cfg
        self.link = ServerLink(cfg, token, cert_pem, pair_here=pair_here, find_server=find_server)
        self.queue = OfflineQueue(cfg.queue_dir)
        self.watcher = Watcher(
            cfg, self.link, self.queue, busy=lambda: self.state in BUSY, on_reach=self._settle, on_sent=self._sent
        )
        self.state = State.IDLE
        self.last_transcript = ""
        self.last_reply = ""
        self.mic_problem = ""  # advice if the last capture sounded silent or too quiet
        self.shortcut_problem = ""  # why the shortcut can't work yet (macOS: no permission), and how to fix it
        self.last_timings: dict[str, Any] = {}
        self.listeners: list[Callable[[ClientApp], None]] = []
        self.player = speaker or audio_io.Player()
        self.recorder = mic(self._on_chunk, cfg.input_device)
        self._capture: Capture | None = None  # the one being recorded
        self._lock = threading.RLock()
        self._timers: list[threading.Timer] = []
        self.paused = False
        self._asks = False  # the last reply asked a question: the next capture answers it
        self._waits_s: float | None = None  # for how long (an interview's question); None: until the next capture

    @property
    def paired(self) -> bool:
        return self.link.paired

    @property
    def server_problem(self) -> str:
        return self.link.problem

    @property
    def backup_warning(self) -> str:
        return self.link.backup_warning

    def queued_count(self) -> int:
        return len(self.queue)

    def use_server(self, server: str, token: str, cert_pem: str) -> None:
        """Talk to this server from the next capture on (after pairing again)."""
        self.link.use(server, token, cert_pem)
        self._set(State.IDLE)
        self.watcher.check_now()

    # ------------------------------------------------------------ staying connected
    def watch(self) -> None:
        """Keep checking the server in the background: show when it's gone, and send saved captures when it's back."""
        self.watcher.start()

    def stop_watching(self) -> None:
        self.watcher.stop()

    def _settle(self, reach: Reach) -> None:
        """Show whether the server answers, unless you're busy talking or have paused."""
        state = SHOWN_AS[reach]
        with self._lock:
            if self.state in SHOWN_AS.values() and self.state != state:
                self._set(state)

    def _sent(self, reply: str) -> None:
        self.last_reply = reply
        self._set(self.state)  # the queue count changed

    # ------------------------------------------------------------ UI plumbing
    def subscribe(self, fn: Callable[[ClientApp], None]) -> None:
        self.listeners.append(fn)

    def _set(self, state: State) -> None:
        self.state = state
        for fn in self.listeners:
            try:
                fn(self)
            except Exception:
                log.exception("state listener failed")

    def report_shortcut(self, problem: str) -> None:
        """What stops the shortcut working ("" once it works), for the tray and `mymind-client shortcut`."""
        self.shortcut_problem = problem
        self._set(self.state)

    def _chirp(self, kind: str) -> None:
        self.player.play(chirp(kind), 24000)

    # ------------------------------------------------------------ shortcut events
    def shortcut_down(self) -> None:
        if self.paused:
            return
        if self.cfg.mode == "hold":
            self.start_listening()
        else:
            self.toggle()

    def shortcut_up(self) -> None:
        if self.cfg.mode == "hold":
            self.stop_listening()

    def toggle(self) -> None:
        with self._lock:
            if self.state == State.LISTENING:
                self.stop_listening()
            elif self.state in (State.IDLE, State.CONFIRM, State.OFFLINE, State.ERROR, State.SPEAKING):
                self.start_listening()

    # ------------------------------------------------------------ capture
    def start_listening(self) -> None:
        with self._lock:
            if self.state in (State.LISTENING, State.THINKING):
                return
            self._chirp("open")
            capture = Capture(self.cfg.silence_s if self.cfg.stop_on_silence else None, self.stop_listening)
            self._capture = capture
            try:
                self.recorder.start()
            except Exception as e:  # noqa: BLE001 - audio backends raise assorted types; any failure means no mic
                log.error("could not open the microphone: %s", e)
                self._chirp("error")
                self._set(State.ERROR)
                return
            self._set(State.LISTENING)
            capture.stream_to(self.link.server)
            if self.cfg.mode == "tap" and self.cfg.tap_timeout_s > 0:
                t = self.cfg.tap_timeout_s
                self._after(max(0.0, t - WARN_BEFORE_S), self._warn)
                self._after(t, self._timeout)

    def _warn(self) -> None:
        if self.state == State.LISTENING:
            self._chirp("warn")

    def _timeout(self) -> None:
        if self.state == State.LISTENING:
            log.info("tap timeout reached; closing the mic")
            self.stop_listening()

    def _after(self, seconds: float, fn: Callable[[], None]) -> None:
        t = threading.Timer(seconds, fn)
        t.daemon = True
        self._timers.append(t)
        t.start()

    def _cancel_timers(self) -> None:
        for t in self._timers:
            t.cancel()
        self._timers.clear()

    def _on_chunk(self, pcm: bytes, level: float) -> None:
        if self._capture:
            self._capture.hear(pcm, level)

    def stop_listening(self) -> None:
        with self._lock:
            capture = self._capture
            if self.state != State.LISTENING or capture is None:
                return
            self._cancel_timers()
            pcm = self.recorder.stop()
            capture.end()
            problem = capture.mic_problem(pcm)
            if problem is not None:
                self.mic_problem = problem
            self._chirp("close")
            self._set(State.THINKING)
        t_stop = time.perf_counter()
        session = capture.sent()
        if session is None:
            self._queue_capture(pcm, capture.spoken_at)
            return
        try:
            self._play_reply(session, t_stop)
        except Exception as e:  # noqa: BLE001 - whatever went wrong, keep the clip rather than lose it
            log.error("capture failed: %s", e)
            self._queue_capture(pcm, capture.spoken_at)

    def _play_reply(self, session: CaptureSession, t_stop: float) -> None:
        first_audio = None
        self._asks, self._waits_s = False, None
        for ev in session.finish():
            match ev.type:
                case "transcript":
                    self.last_transcript = ev.text
                case "reply":
                    self.last_reply = ev.text
                    self._asks = bool(ev.data.get("asks"))
                    self._waits_s = ev.data.get("waits_s")
                    for line in match_lines(ev.data.get("matches") or []):
                        log.info("found %s", line.strip())
                case "audio":
                    if first_audio is None and not ev.data.get("interim"):  # "Let me count.": still thinking
                        first_audio = time.perf_counter()
                        self._set(State.SPEAKING)
                    self.player.play(ev.audio, ev.sample_rate)
                case "error":
                    raise RuntimeError(ev.text)
                case "done":
                    self.last_timings = dict(ev.data.get("timings", {}))
                    if first_audio:
                        self.last_timings["client_stop_to_first_audio_ms"] = round((first_audio - t_stop) * 1000, 1)
        log.info("heard %r; replied %r; timings %s", self.last_transcript, self.last_reply, self.last_timings)
        if self.queued_count():
            self.watcher.check_now()  # the server is back: send what was saved meanwhile
        if first_audio is None:
            self._set(self._after_reply())
        else:
            self.player.on_idle(self._finished_speaking)

    def _finished_speaking(self) -> None:
        if self.state == State.SPEAKING:
            self._set(self._after_reply())

    def _after_reply(self) -> State:
        """Waiting for your answer (the next capture), or ready. An interview's question waits only so long."""
        if not self._asks:
            return State.IDLE
        if self._waits_s is not None:
            self._after(self._waits_s, self._stop_waiting)
        return State.CONFIRM

    def _stop_waiting(self) -> None:
        with self._lock:
            if self.state == State.CONFIRM:
                self._set(State.IDLE)

    def _queue_capture(self, pcm: bytes, spoken_at: datetime) -> None:
        """Hold the clip so nothing is lost, until the server is back (see `watch`)."""
        if len(pcm) < MIN_CLIP_BYTES:
            self._chirp("error")
            self._set(State.OFFLINE)
            return
        path = self.queue.add(pcm, spoken_at)
        log.info("server unreachable; capture saved to %s", path)
        self._chirp("queued")
        self._set(State.OFFLINE)
        self.watcher.check_now()  # it may be back already

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        if paused and self.state == State.LISTENING:
            self.stop_listening()
        self._set(State.PAUSED if paused else State.IDLE)
