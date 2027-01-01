"""How well speech is heard: sentences read aloud on each microphone, scored against what was meant.

A folder holds `sentences.txt` (one a line) and recordings named `<microphone>-<line number>.wav`.
"""

from __future__ import annotations

import re
import statistics
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from importlib import resources
from itertools import cycle
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from .audio import SAMPLE_RATE, decode_audio, resample
from .stt import STT

SENTENCES = "sentences.txt"
_RECORDING = re.compile(r"(?P<microphone>.+)-(?P<line>\d+)\.wav", re.IGNORECASE)
_SLOT = re.compile(r"\{(\w+)\}")


@dataclass(frozen=True)
class Recording:
    path: Path
    microphone: str
    sentence: str


@dataclass
class Score:
    """How one engine did on a set of recordings."""

    words: int = 0
    wrong_words: int = 0
    names: int = 0
    right_names: int = 0
    seconds: list[float] = field(default_factory=list)
    mistakes: list[str] = field(default_factory=list)

    def add(self, said: str, heard: str, names: Iterable[str], seconds: float) -> None:
        meant, got = _words(said), _words(heard)
        wrong = Levenshtein.distance(meant, got)
        named = [name for name in names if _has(meant, _words(name))]
        self.words += len(meant)
        self.wrong_words += wrong
        self.names += len(named)
        self.right_names += sum(_has(got, _words(name)) for name in named)
        self.seconds.append(seconds)
        if wrong:
            self.mistakes.append(f"{said}\n    {heard or '(nothing)'}")

    def row(self, label: str) -> str:
        wrong = f"{100 * self.wrong_words / self.words:.1f}%" if self.words else "-"
        names = f"{self.right_names} of {self.names}"
        return f"{label:<44} {wrong:>11} {names:>11} {statistics.median(self.seconds):>7.2f} s"


HEADER = f"{'':<44} {'words wrong':>11} {'names right':>11} {'median':>9}"


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower().replace("'", "").replace("’", ""))


def _has(words: Sequence[str], name: Sequence[str]) -> bool:
    """These words, in a row ("Priya's" counts as "Priya")."""
    size = len(name)
    for i in range(len(words) - size + 1):
        *first, last = words[i : i + size]
        if first == list(name[:-1]) and last in (name[-1], name[-1] + "s"):
            return True
    return False


def write_sentences(folder: Path, names: dict[str, list[str]]) -> list[str]:
    """The sentences to read, made with your own names (by kind: person, place, project), taken from all through each
    list, so that names rarely used are tried too. One that needs a kind you have none of is left out."""
    templates = (resources.files("mymind.testdata") / "hearing_sentences.txt").read_text(encoding="utf-8").splitlines()
    usable = [t for t in templates if all(names.get(kind) for kind in _SLOT.findall(t))]
    need = {kind: sum(t.count("{" + kind + "}") for t in usable) for kind in names}
    picks = {kind: cycle(_spread(found, need[kind])) for kind, found in names.items() if need[kind]}
    sentences = [_SLOT.sub(lambda slot: next(picks[slot[1]]), t) for t in usable]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SENTENCES).write_text("".join(f"{s}\n" for s in sentences), encoding="utf-8")
    return sentences


def _spread(names: list[str], count: int) -> list[str]:
    """`count` of them, evenly spaced; all of them if there are fewer."""
    return [names[i * len(names) // count] for i in range(count)] if len(names) > count else names


def recordings(folder: Path) -> list[Recording]:
    sentences = (folder / SENTENCES).read_text(encoding="utf-8").splitlines()
    found = []
    for path in sorted(folder.iterdir()):
        m = _RECORDING.fullmatch(path.name)
        if m and 1 <= int(m["line"]) <= len(sentences):
            found.append(Recording(path, m["microphone"], sentences[int(m["line"]) - 1]))
    return found


def score(
    stt: STT, clips: Sequence[Recording], names: list[str], *, hints: bool, language: str | None = None
) -> dict[str, Score]:
    """By microphone. `names`: those you have, the likeliest first; `hints`: whether the engine is told them."""
    scores: dict[str, Score] = {}
    for clip, heard, seconds in _heard(stt, clips, names if hints else [], language):
        scores.setdefault(clip.microphone, Score()).add(clip.sentence, heard, names, seconds)
    return scores


def _heard(
    stt: STT, clips: Sequence[Recording], hints: list[str], language: str | None
) -> Iterator[tuple[Recording, str, float]]:
    for n, clip in enumerate(clips):
        audio, rate = decode_audio(clip.path.read_bytes())
        audio = resample(audio, rate, SAMPLE_RATE)
        if n == 0:  # once without the clock: the model may still be loading
            stt.transcribe(audio, hints, language)
        start = time.perf_counter()
        heard = stt.transcribe(audio, hints, language)
        yield clip, heard, time.perf_counter() - start
