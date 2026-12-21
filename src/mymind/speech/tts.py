"""Text-to-speech backends. Synthesis is per sentence, so playback can start at the first one."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from typing import Any, Protocol

import numpy as np
import soundfile as sf

from ..config import TtsConfig
from .extras import installed

SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text.strip()) if s.strip()]


class TTS(Protocol):
    name: str

    def load(self) -> None: ...

    def synth(self, text: str, voice: str | None = None) -> Iterator[tuple[np.ndarray, int]]:
        """`voice`: another voice than the configured one (for another language)."""
        ...


class _Base:
    name = "base"

    def __init__(self, cfg: TtsConfig):
        self.cfg = cfg
        self.voice = cfg.voice
        self._voice: Any = None

    def load(self) -> None:
        pass

    def synth(self, text: str, voice: str | None = None) -> Iterator[tuple[np.ndarray, int]]:
        for s in sentences(text):
            yield self._synth_one(s, voice or self.voice)

    def _synth_one(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        raise NotImplementedError


class DummyTTS(_Base):
    """For tests: a short tone per sentence."""

    name = "dummy"

    def _synth_one(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        sr = 22050
        t = np.arange(int(sr * 0.15)) / sr
        return (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr


class SayTTS(_Base):
    """macOS built-in `say`. No download, works offline, decent voices (System Settings > Spoken Content)."""

    name = "say"

    def load(self) -> None:
        if not shutil.which("say"):
            raise RuntimeError("`say` is only available on macOS; use the piper backend elsewhere")

    def _synth_one(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            cmd = ["say", "-o", path, "--file-format=WAVE", "--data-format=LEI16@22050"]
            if voice:
                cmd += ["-v", voice]
            # argument list, no shell; "--" stops the text being read as options
            subprocess.run([*cmd, "--", text], check=True, capture_output=True, timeout=30)  # noqa: S603 - see above
            audio, sr = sf.read(path, dtype="float32")
            return audio, sr
        finally:
            os.unlink(path)


class PiperTTS(_Base):
    """Piper neural TTS. `voice` is a path to a downloaded .onnx voice (with its .onnx.json beside it)."""

    name = "piper"

    def load(self) -> None:
        if not self.voice:
            raise RuntimeError("piper needs tts.voice = path to a .onnx voice file")
        self._loaded(self.voice)

    def _loaded(self, path: str) -> Any:
        """The voice at `path`, loaded once (one per language in use)."""
        if self._voice is None:
            self._voice = {}
        if path not in self._voice:
            with installed("tts-piper"):
                from piper import PiperVoice

            self._voice[path] = PiperVoice.load(path)
        return self._voice[path]

    def _synth_one(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        v = self._loaded(voice or self.voice)
        if hasattr(v, "synthesize_stream_raw"):  # piper-tts 1.2
            raw = b"".join(v.synthesize_stream_raw(text))
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, v.config.sample_rate
        chunks = list(v.synthesize(text))  # piper-tts >= 1.3
        audio = np.concatenate([c.audio_float_array for c in chunks]) if chunks else np.zeros(0, np.float32)
        return audio.astype(np.float32), chunks[0].sample_rate if chunks else 22050


BACKENDS: dict[str, type[_Base]] = {c.name: c for c in (DummyTTS, SayTTS, PiperTTS)}


def make_tts(cfg: TtsConfig) -> TTS:
    backend = cfg.backend
    if backend not in BACKENDS:
        raise ValueError(f"unknown tts backend {backend!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[backend](cfg)
