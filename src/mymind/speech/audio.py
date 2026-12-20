"""Audio helpers shared by server and client: PCM conversion, Opus, chirps."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000  # capture rate: what Whisper expects


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(audio: np.ndarray) -> bytes:
    return bytes((np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def write_wav(path: Path | str, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    """Mono 16-bit PCM as a WAV file."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16)


def read_wav(path: Path | str) -> bytes:
    """A WAV file's 16-bit PCM, as written by `write_wav`."""
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes())


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


def encode_opus(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Float32 mono -> Ogg/Opus bytes (~3 KB/s for speech)."""
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="OGG", subtype="OPUS")
    return buf.getvalue()


def decode_audio(data: bytes) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear resampling. Good enough for speech and chirps."""
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32)
    n = round(audio.size * dst_rate / src_rate)
    x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n, endpoint=False)
    out: np.ndarray = np.interp(x_new, x_old, audio).astype(np.float32)
    return out


def _tone(freqs: list[float], dur: float, sr: int, vol: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    f = np.linspace(freqs[0], freqs[-1], t.size)
    phase = 2 * np.pi * np.cumsum(f) / sr
    env = np.minimum(1.0, np.minimum(t / 0.008, (dur - t) / 0.03))  # click-free attack/release
    return (vol * np.sin(phase) * np.clip(env, 0, 1)).astype(np.float32)


def chirp(kind: str, sr: int = 24000) -> np.ndarray:
    """Short UI sounds, generated (no asset files). Badge-style: open rises, close falls."""
    gap = np.zeros(int(sr * 0.035), dtype=np.float32)
    if kind == "open":
        return np.concatenate([_tone([880, 880], 0.06, sr), gap, _tone([1320, 1320], 0.08, sr)])
    if kind == "close":
        return np.concatenate([_tone([1320, 1320], 0.06, sr), gap, _tone([880, 880], 0.08, sr)])
    if kind == "warn":
        return np.concatenate([_tone([1000, 1000], 0.05, sr, 0.2), gap, _tone([1000, 1000], 0.05, sr, 0.2)])
    if kind == "queued":
        return _tone([660, 990], 0.12, sr, 0.2)
    if kind == "error":
        return np.concatenate([_tone([330, 300], 0.12, sr), gap, _tone([300, 260], 0.16, sr)])
    raise ValueError(kind)
