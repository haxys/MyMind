"""Phrase files: the common ways to say each command in one language, recognised instantly and without a model
(design §8.1). A language without a file leaves everything to the model. The format is described in `phrases/en.yaml`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

import yaml

from .intents import Intent
from .registry import NOTHING_WAITING, SPECS, IntentSpec, Situation

_WHEN = {"confirming": lambda s: s.confirming}


class PhraseFileError(ValueError):
    """A phrase file that can't be used: caught when it is loaded, not when someone speaks."""


_AROUND = "\"'“”‘’()[]*.…,!?-–— \t\n"  # speech recognition adds these around short replies: "- No.", "Undo…"


def _bare(text: str) -> str:
    return text.strip(_AROUND).lower()


@dataclass(frozen=True)
class _Phrase:
    spec: IntentSpec
    words: frozenset[str]
    patterns: tuple[re.Pattern[str], ...]
    fixed: dict[str, str]
    when: str | None

    def match(self, said: str, situation: Situation) -> Intent | None:
        if self.when and not _WHEN[self.when](situation):
            return None
        slots: dict[str, str | None] | None = None
        if _bare(said) in self.words:
            slots = {}
        else:
            m = next((m for p in self.patterns if (m := p.search(said))), None)
            if m is not None:
                slots = {k: v.strip() for k, v in m.groupdict().items() if v and v.strip()}
        return None if slots is None else self.spec.build(said, {**slots, **self.fixed})


def _phrase(entry: Any, where: str) -> _Phrase:
    if not isinstance(entry, dict) or (spec := SPECS.get(str(entry.get("intent")))) is None:
        raise PhraseFileError(f"{where}: needs an intent from the registry ({', '.join(SPECS)})")
    try:
        flags = 0 if entry.get("case") else re.IGNORECASE
        patterns = tuple(re.compile(p, flags) for p in entry.get("patterns") or ())
    except re.error as e:
        raise PhraseFileError(f"{where}: {e}") from e
    words = frozenset(_bare(str(w)) for w in entry.get("words") or ())
    if not patterns and not words:
        raise PhraseFileError(f"{where}: needs words or patterns")
    fixed = {str(k): str(v) for k, v in (entry.get("set") or {}).items()}
    allowed = spec.slot_names
    for name in [*fixed, *(g for p in patterns for g in p.groupindex)]:
        if name not in allowed:
            raise PhraseFileError(f"{where}: {spec.name} has no slot {name!r} (it has {', '.join(allowed) or 'none'})")
    when = entry.get("when")
    if when is not None and when not in _WHEN:
        raise PhraseFileError(f"{where}: when must be one of {', '.join(_WHEN)}")
    return _Phrase(spec, words, patterns, fixed, when)


class PhraseBook:
    def __init__(self, phrases: tuple[_Phrase, ...] = ()):
        self._phrases = phrases

    @classmethod
    def from_yaml(cls, text: str, name: str = "phrase file") -> PhraseBook:
        try:
            entries = yaml.safe_load(text) or []
        except yaml.YAMLError as e:
            raise PhraseFileError(f"{name}: {e}") from e
        if not isinstance(entries, list):
            raise PhraseFileError(f"{name}: should be a list of phrases")
        return cls(tuple(_phrase(entry, f"{name}, phrase {i}") for i, entry in enumerate(entries, 1)))

    def match(self, said: str, situation: Situation = NOTHING_WAITING) -> Intent | None:
        """The intent of the first phrase that matches, else None (the model decides)."""
        text = said.strip().lstrip("-–—… ").replace("\u2019", "'")
        return next((i for p in self._phrases if (i := p.match(text, situation)) is not None), None)

    def may_ask(self, question: str) -> bool | None:
        """Whether `question` may be of a kind that needs more than reading the notes found (`nlu/asked.py`); None if
        this language has no phrases for that, so only the model can tell."""
        phrases = [p for p in self._phrases if "asks" in p.fixed]
        return any(p.match(question, NOTHING_WAITING) is not None for p in phrases) if phrases else None

    def summary_of(self, said: str) -> str:
        """A card's summary from what was said: your own words, without "remember that" or "idea:"."""
        text = said.strip()
        for p in self._phrases:
            if p.spec.name == "remember" and (m := next((m for r in p.patterns if (m := r.search(text))), None)):
                text = (m.groupdict().get("text") or text).strip()
                break
        return text[:1].upper() + text[1:]


@cache
def phrases_for(language: str) -> PhraseBook:
    """The phrase file shipped for a language ("en", "en-US"); an empty book if there is none. With no language set,
    the English one."""
    language = language.lower().replace("_", "-").split("-")[0] or "en"
    file = resources.files("mymind.nlu").joinpath("phrases", f"{language}.yaml")
    if not file.is_file():
        return PhraseBook()
    return PhraseBook.from_yaml(file.read_text(encoding="utf-8"), f"{language}.yaml")
