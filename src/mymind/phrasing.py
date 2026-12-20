"""How MyMind says things: answers in the second person, dates the way people say them, titles from speech."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date

from .core.index import NoteRow
from .nlu.answer import Note
from .nlu.when import find_when, is_relative

TITLE_WORDS = 10


def placeholder_title(text: str) -> str:
    """A title without a model: the first sentence, shortened."""
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0].rstrip(".!?").strip()
    words = first.split()
    title = " ".join(words[:TITLE_WORDS]) + ("…" if len(words) > TITLE_WORDS else "")
    return title[:1].upper() + title[1:]


def as_title(text: str) -> str:
    """A spoken title as a card title: no closing full stop, first letter capitalized."""
    text = text.strip().rstrip(".!")
    return text[:1].upper() + text[1:]


def sentence_end(text: str) -> str:
    return text if text.endswith(("…", ".", "!", "?")) else text + "."


def as_sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


DATED_TYPES = ("event", "task")  # cards whose answer starts with when; others only if you ask "when…"
ANSWER_SENTENCES = 2
# First person in your notes becomes second person in the answer ("my wife" -> "your wife").
_PERSON = {
    "i am": "you are", "i'm": "you're", "i was": "you were", "i've": "you've", "i'd": "you'd", "i'll": "you'll",
    "i": "you", "me": "you", "my": "your", "mine": "yours", "myself": "yourself",
}  # fmt: skip
_PERSON_RE = re.compile(
    r"(?<![\w'])(" + "|".join(sorted(map(re.escape, _PERSON), key=len, reverse=True)) + r")(?![\w'])", re.IGNORECASE
)


def spoken_answer(note: NoteRow, today: date, question: str = "") -> str:
    """The answer from the card that answers a question, without a model: what you said, in the second person
    ("Your wife is Ana."), first for when it happened if that matters. Never the title: a title names the topic,
    and the model may have added to it."""
    said = _in_your_words(note)
    day = note.day
    if day and (note.type in DATED_TYPES or re.match(r"\s*when\b", question, re.IGNORECASE)):
        return f"{spoken_date(date.fromisoformat(day), today)}: {said}"
    return said


def as_note(note: NoteRow, today: date, again: Sequence[NoteRow] = ()) -> Note:
    """A card as the model reads it: when, in words, and what you said. `again`: the same thing written down on other
    days, whose dates are added."""
    day = note.day
    label = "happened" if note.type in DATED_TYPES else "written down"
    when = f"{label}: {spoken_date(date.fromisoformat(day), today)}" if day else f"{label}: unknown"
    if days := [spoken_date(date.fromisoformat(n.day), today) for n in again if n.day]:
        when += f"; the same again: {', '.join(days)}"
    text = "\n".join(dict.fromkeys(t for t in (note.summary.strip(), note.raw.strip()) if t))
    return Note(when, note.title, text)


def _in_your_words(note: NoteRow) -> str:
    text = note.summary.strip() or note.title
    if (phrase := find_when(text)) and is_relative(phrase):  # "yesterday" is stale: said afresh by the caller
        text = re.sub(rf"\s*(?<!\w){re.escape(phrase)}(?!\w),?\s*", " ", text, count=1).strip()
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    text = " ".join(sentences[:ANSWER_SENTENCES])
    parts = re.split(r'("[^"]*")', text)  # leave quotations as they were said
    text = "".join(p if p.startswith('"') else _PERSON_RE.sub(_second_person, p) for p in parts)
    return sentence_end(as_sentence(text))


def _second_person(m: re.Match[str]) -> str:
    return _PERSON[m.group(1).lower()]


def spoken_date(day: date, today: date) -> str:
    """A date the way people say it: "Yesterday", "Thursday the 17th", "October 4th", "May 14th, 2023"."""
    relative = {0: "Today", -1: "Yesterday", 1: "Tomorrow"}
    delta = (day - today).days
    if delta in relative:
        return relative[delta]
    if abs(delta) < 7:
        return f"{day:%A} the {_ordinal(day.day)}"
    said = f"{day:%B} {_ordinal(day.day)}"
    return said if day.year == today.year else f"{said}, {day.year}"


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"
