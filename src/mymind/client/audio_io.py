"""Microphone and speaker. The mic stream exists only while push-to-talk is active."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..speech.audio import SAMPLE_RATE, float_to_pcm16, resample, rms

log = logging.getLogger(__name__)

PLAY_RATE = 24000
BLOCK = 1600  # 100 ms at 16 kHz


def _device(name: str | None) -> int | str | None:
    """Config gives a device by index ("3") or by part of its name ("USB")."""
    return int(name) if name and name.isdigit() else name


def list_inputs() -> list[tuple[int, str, bool]]:
    """(index, name, is_default) for every input device."""
    import sounddevice as sd

    default_in = sd.default.device[0]
    return [
        (i, str(d["name"]), i == default_in) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0
    ]


class Recorder:
    """Opens the microphone on start() and *closes* it on stop(), so the OS mic indicator is truthful."""

    def __init__(self, on_chunk: Callable[[bytes, float], None], device: str | None = None):
        self.on_chunk = on_chunk  # (pcm16 bytes, level 0..1)
        self.device = _device(device)
        self._stream: Any = None
        self._frames: list[bytes] = []

    @property
    def active(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        import sounddevice as sd

        if self._stream:
            return
        self._frames = []

        def cb(indata: np.ndarray, _frames: int, _time_info: Any, status: Any) -> None:
            if status:
                log.debug("mic status: %s", status)
            mono = indata[:, 0].copy()
            pcm = float_to_pcm16(mono)
            self._frames.append(pcm)
            self.on_chunk(pcm, rms(mono))

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK, device=self.device, callback=cb
        )
        self._stream.start()

    def stop(self) -> bytes:
        """Close the mic. Returns everything recorded (kept for the offline queue)."""
        s, self._stream = self._stream, None
        if s:
            s.stop()
            s.close()
        return b"".join(self._frames)


class Player:
    """Plays chirps and reply audio in order. The output stream is opened only while there's sound."""

    def __init__(self) -> None:
        self._q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._busy = threading.Event()
        self._idle_cb: Callable[[], None] | None = None
        threading.Thread(target=self._run, name="mymind-player", daemon=True).start()

    def play(self, audio: np.ndarray, sample_rate: int) -> None:
        self._busy.set()
        self._q.put(resample(audio, sample_rate, PLAY_RATE))

    def on_idle(self, cb: Callable[[], None] | None) -> None:
        """Called once when everything queued so far has finished playing."""
        self._idle_cb = cb
        self._q.put(None)  # marker

    def _run(self) -> None:
        import sounddevice as sd

        stream: Any = None
        while True:
            try:
                item = self._q.get(timeout=1.0)
            except queue.Empty:
                if stream is not None and self._q.empty():
                    stream.stop()
                    stream.close()
                    stream = None
                continue
            if item is None:
                if self._q.empty():
                    self._busy.clear()
                    cb, self._idle_cb = self._idle_cb, None
                    if cb:
                        try:
                            cb()
                        except Exception:
                            log.exception("idle callback failed")
                continue
            try:
                if stream is None:
                    stream = sd.OutputStream(samplerate=PLAY_RATE, channels=1, dtype="float32")
                    stream.start()
                stream.write(item.reshape(-1, 1))
            except Exception:
                log.exception("playback failed")
                if stream is not None:
                    with contextlib.suppress(Exception):
                        stream.close()
                    stream = None
                time.sleep(0.1)
