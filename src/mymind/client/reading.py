"""Records sentences read aloud, one WAV each, to compare how well speech recognition hears you.

These are test files you make on purpose and keep yourself; nothing said to MyMind is ever recorded this way.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from ..speech.audio import SAMPLE_RATE, write_wav

BYTES_PER_SECOND = SAMPLE_RATE * 2
SHORTEST_S = 0.5


class Microphone(Protocol):
    def start(self) -> None: ...

    def stop(self) -> bytes: ...


def record_sentences(  # noqa: PLR0913 - the last two stand in for the keyboard and screen
    sentences: list[str],
    folder: Path,
    microphone: str,
    mic: Microphone,
    *,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
) -> int:
    """Record each sentence as `<microphone>-<line number>.wav`, and say how many were. One already recorded is left
    alone, so you can stop and go on later."""
    folder.mkdir(parents=True, exist_ok=True)
    made = 0
    for n, sentence in enumerate(sentences, 1):
        path = folder / f"{microphone}-{n:02}.wav"
        if path.exists():
            continue
        say(f"\n{n} of {len(sentences)}:  {sentence}")
        while True:
            ask("Press Enter, then read it aloud. ")
            mic.start()
            try:
                ask("Recording. Press Enter when you've finished. ")
            finally:
                pcm = mic.stop()
            if len(pcm) < SHORTEST_S * BYTES_PER_SECOND:
                say("That was too short to hear. Once more:")
            elif ask("Enter keeps it; r records it again. ").strip().lower() != "r":
                break
        write_wav(path, pcm)
        made += 1
    return made
