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
MAX_HINT_CHARS = 500  # Whisper reads only the last 223 tokens of its prompt
PARAKEET = "mlx-community/parakeet-tdt-0.6b-v3"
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
        """`hints`: names that may be said, the likeliest first. `language`: what to listen for ("de"); None: the
        configured one."""
        ...


def english_only(cfg: SttConfig) -> bool:
    """Whisper's ".en" models only hear English. (Parakeet takes no notice of a Whisper model's name.)"""
    return cfg.backend != ParakeetSTT.name and cfg.model.removesuffix("/").endswith(".en")


def mlx_repo(model: str) -> str:
    """Where MLX gets a Whisper model ("small.en"); a full repository name or path is used as it is."""
    return model if "/" in model else f"mlx-community/whisper-{model}-mlx"


def parakeet_repo(model: str) -> str:
    """Where MLX gets Parakeet: its own default, unless the model set is a repository name or path."""
    return model if "/" in model else PARAKEET


def best_hints(hints: list[str] | None) -> list[str]:
    """As many of the names, likeliest first, as a speech model can take."""
    kept: list[str] = []
    room = MAX_HINT_CHARS
    for name in (hints or [])[:MAX_HINTS]:
        room -= len(name) + 2
        if room < 0:
            break
        kept.append(name)
    return kept


def hint_prompt(hints: list[str] | None) -> str | None:
    """Whisper's initial prompt nudges spelling toward these names. The likeliest go last: the nearest to the speech
    count most, and a prompt that's too long loses its start."""
    names = best_hints(hints)
    return "Notes mentioning " + ", ".join(reversed(names)) + "." if names else None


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
        return clean(self._transcribe(audio.astype(np.float32), hints or [], language or self.language), audio)

    def _transcribe(self, audio: np.ndarray, hints: list[str], language: str | None) -> str:
        raise NotImplementedError


class DummySTT(_Base):
    """For tests and wiring checks: returns fixed text."""

    name = "dummy"

    def _transcribe(self, audio: np.ndarray, hints: list[str], language: str | None) -> str:
        return self.cfg.text or f"dummy transcript of {audio.size / SAMPLE_RATE:.1f} seconds"


class WhisperCppSTT(_Base):
    """whisper.cpp via pywhispercpp. Uses Metal on Apple Silicon."""

    name = "whispercpp"

    def load(self) -> None:
        if self._model is None:
            with installed("stt-whispercpp"):
                from pywhispercpp.model import Model

            self._model = Model(self.model_name, print_progress=False, print_realtime=False)

    def _transcribe(self, audio: np.ndarray, hints: list[str], language: str | None) -> str:
        self.load()
        params: dict[str, Any] = {}
        if prompt := hint_prompt(hints):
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

    def _transcribe(self, audio: np.ndarray, hints: list[str], language: str | None) -> str:
        import mlx_whisper

        repo = mlx_repo(self.model_name)
        out = mlx_whisper.transcribe(audio, path_or_hf_repo=repo, initial_prompt=hint_prompt(hints), language=language)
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

    def _transcribe(self, audio: np.ndarray, hints: list[str], language: str | None) -> str:
        self.load()
        segments, _info = self._model.transcribe(
            audio, language=language, initial_prompt=hint_prompt(hints), vad_filter=True, beam_size=5
        )
        return " ".join(s.text for s in segments)


class ParakeetSTT(_Base):
    """Parakeet v3 through parakeet-mlx (Apple Silicon only). It works out the language itself, among the European ones
    it knows, so `language` changes nothing."""

    name = "parakeet"
    HINT_WEIGHT = 4.0  # at 8 it began hearing names nobody said
    DURATION_REWARD = 0.5  # the library's 0.7 added words when given names
    SILENCE_S = 0.5  # added at the end: with names, it dropped the last word of speech that ends abruptly

    def __init__(self, cfg: SttConfig):
        super().__init__(cfg)
        self._decoding: tuple[frozenset[str], Any] | None = None  # the names, and the decoder built for them

    def load(self) -> None:
        if self._model is None:
            with installed("stt-parakeet"):
                import mlx.core as mx
                from parakeet_mlx import from_pretrained

            model = from_pretrained(parakeet_repo(self.model_name))
            mx.eval(model.parameters())  # read it from the disk now, not at the first words
            self._model = model

    def _transcribe(self, audio: np.ndarray, hints: list[str], language: str | None) -> str:
        self.load()
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        padded = np.concatenate([audio, np.zeros(int(SAMPLE_RATE * self.SILENCE_S), dtype=np.float32)])
        mel = get_logmel(mx.array(padded), self._model.preprocessor_config)
        return str(self._model.generate(mel, decoding_config=self._decoder(frozenset(best_hints(hints))))[0].text)

    def _decoder(self, names: frozenset[str]) -> Any:
        from parakeet_mlx import Beam, DecodingConfig, boost

        if not names:
            return DecodingConfig()
        if self._decoding is None or self._decoding[0] != names:
            words = boost.words(dict.fromkeys(names, self.HINT_WEIGHT))
            beam = Beam(duration_reward=self.DURATION_REWARD, booster=boost.lift(words, self._model.vocabulary))
            self._decoding = (names, DecodingConfig(decoding=beam))
        return self._decoding[1]


BACKENDS: dict[str, type[_Base]] = {c.name: c for c in (DummySTT, WhisperCppSTT, MlxSTT, FasterWhisperSTT, ParakeetSTT)}


def make_stt(cfg: SttConfig) -> STT:
    backend = cfg.backend
    if backend not in BACKENDS:
        raise ValueError(f"unknown stt backend {backend!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[backend](cfg)
