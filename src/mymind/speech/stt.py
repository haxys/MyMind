"""Speech-to-text backends. All take 16 kHz float32 mono audio.

Every backend downloads its model on first use (needs internet once); after that it runs offline.
To stay fully offline from day one, point `model` at a local file instead.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol

import numpy as np

from ..config import SttConfig
from .audio import SAMPLE_RATE, rms
from .extras import installed

log = logging.getLogger(__name__)

MIN_SECONDS = 0.3
MAX_HINTS = 60
# Whisper tends to "hear" these in silence or noise
HALLUCINATIONS = {
    "thank you",
    "thanks for watching",
    "you",
    "bye",
    "thank you for watching",
    "blank_audio",
    "silence",
    "music",
    "subtitles by the amaraorg community",
}


class STT(Protocol):
    name: str

    def load(self) -> None: ...

    def transcribe(self, audio: np.ndarray, hints: list[str] | None = None, language: str | None = None) -> str:
        """`language`: what to listen for ("de"); None: the configured one."""
        ...


def english_only(model: str) -> bool:
    """Whisper's ".en" models only hear English."""
    return model.removesuffix("/").endswith(".en")


def mlx_repo(model: str) -> str:
    """Where MLX gets a Whisper model ("small.en"); a full repository name or path is used as it is."""
    return model if "/" in model else f"mlx-community/whisper-{model}-mlx"


def hint_prompt(hints: list[str] | None) -> str | None:
    """Whisper's initial prompt nudges spelling toward these names."""
    if not hints:
        return None
    return "Notes mentioning " + ", ".join(hints[:MAX_HINTS]) + "."


def clean(text: str, audio: np.ndarray) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    key = re.sub(r"[^a-z ]", "", text.lower()).strip()
    if key in HALLUCINATIONS and rms(audio) < 0.02:
        return ""
    return text


class _Base:
    name = "base"

    def __init__(self, cfg: SttConfig):
        self.cfg = cfg
        self.model_name = cfg.model
        self.language = cfg.language or None
        self._model: Any = None

    def load(self) -> None:
        """Load the model now (the server does this at startup so the first request is fast)."""

    def transcribe(self, audio: np.ndarray, hints: list[str] | None = None, language: str | None = None) -> str:
        if audio.size < SAMPLE_RATE * MIN_SECONDS:
            return ""
        return clean(self._transcribe(audio.astype(np.float32), hint_prompt(hints), language or self.language), audio)

    def _transcribe(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        raise NotImplementedError


class DummySTT(_Base):
    """For tests and wiring checks: returns fixed text."""

    name = "dummy"

    def _transcribe(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        return self.cfg.text or f"dummy transcript of {audio.size / SAMPLE_RATE:.1f} seconds"


class WhisperCppSTT(_Base):
    """whisper.cpp via pywhispercpp. Uses Metal on Apple Silicon."""

    name = "whispercpp"

    def load(self) -> None:
        if self._model is None:
            with installed("stt-whispercpp"):
                from pywhispercpp.model import Model

            self._model = Model(self.model_name, print_progress=False, print_realtime=False)

    def _transcribe(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        self.load()
        params: dict[str, Any] = {}
        if prompt:
            params["initial_prompt"] = prompt
        if language:
            params["language"] = language
        segments = self._model.transcribe(audio, **params)
        return " ".join(s.text for s in segments)


class MlxSTT(_Base):
    """mlx-whisper (Apple Silicon only)."""

    name = "mlx"

    def load(self) -> None:
        with installed("stt-mlx"):
            import mlx_whisper  # noqa: F401  (model loads lazily on first call)

    def _transcribe(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        import mlx_whisper

        repo = mlx_repo(self.model_name)
        out = mlx_whisper.transcribe(audio, path_or_hf_repo=repo, initial_prompt=prompt, language=language)
        return str(out.get("text", ""))


class FasterWhisperSTT(_Base):
    """faster-whisper (CTranslate2). Best on NVIDIA GPUs; CPU-only on Macs."""

    name = "faster-whisper"

    def load(self) -> None:
        if self._model is None:
            with installed("stt-faster"):
                from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
            )

    def _transcribe(self, audio: np.ndarray, prompt: str | None, language: str | None) -> str:
        self.load()
        segments, _info = self._model.transcribe(
            audio, language=language, initial_prompt=prompt, vad_filter=True, beam_size=5
        )
        return " ".join(s.text for s in segments)


BACKENDS: dict[str, type[_Base]] = {c.name: c for c in (DummySTT, WhisperCppSTT, MlxSTT, FasterWhisperSTT)}


def make_stt(cfg: SttConfig) -> STT:
    backend = cfg.backend
    if backend not in BACKENDS:
        raise ValueError(f"unknown stt backend {backend!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[backend](cfg)
