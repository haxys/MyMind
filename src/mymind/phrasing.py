"""How MyMind says things: answers in the second person, dates the way people say them, titles from speech."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date

from .core.index import NoteRow
from .core.markdown import unlink
from .core.passages import excerpt, passages, terms
from .core.undo import Change
from .nlu.answer import NOTE_CHARS, Note
from .nlu.when import find_when, is_relative
from .saying import ENGLISH, Replies, replies_for

TITLE_WORDS = 10


def placeholder_title(text: str) -> str:
    """A title without a model: the first sentence, shortened."""
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0].rstrip(".!?").strip()
    words = first.split()
    title = " ".join(words[:TITLE_WORDS]) + ("…" if len(words) > TITLE_WORDS else "")
    return title[:1].upper() + title[1:]


def sentence_end(text: str) -> str:
    return text if text.endswith(("…", ".", "!", "?")) else text + "."


def as_sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def change_said(change: Change, say: Replies) -> str:
    """What was changed, as in "Undo … ?": "saving Paella"."""
    return say(f"change_{change.kind}", of=change.of, to=change.to)


DATED_TYPES = ("event", "task")  # cards whose answer starts with when; others only if you ask "when…"
ANSWER_SENTENCES = 2


def spoken_answer(note: NoteRow, today: date, say: Replies, question: str = "") -> str:
    """The answer from the card that answers a question, without a model: what you said, in the second person
    ("Your wife is Ana."), first for when it happened if that matters. Never the title: a title names the topic,
    and the model may have added to it."""
    said = _in_your_words(_best_section(note, question) or note.summary.strip() or note.title, say)
    day = note.day
    if day and (note.type in DATED_TYPES or re.match(r"\s*when\b", question, re.IGNORECASE)):
        return say("dated", date=say.date(date.fromisoformat(day), today), said=said)
    return said


def as_note(note: NoteRow, today: date, again: Sequence[NoteRow] = (), question: str = "") -> Note:
    """A card as the model reads it: when, in words, and what you said. `again`: the same thing written down on other
    days, whose dates are added. A long one is cut to what bears on `question`."""
    day = note.day
    label = "happened" if note.type in DATED_TYPES else "written down"
    spoken = replies_for(ENGLISH).date  # the model's instructions, and so what it reads, are in English
    when = f"{label}: {spoken(date.fromisoformat(day), today)}" if day else f"{label}: unknown"
    if days := [spoken(date.fromisoformat(n.day), today) for n in again if n.day]:
        when += f"; the same again: {', '.join(days)}"
    text = excerpt(unlink(note.text), question, NOTE_CHARS)
    return Note(when, unlink(note.title), text)  # with no [[brackets]] to copy into an answer that is spoken


SECTION_CHARS = 1000


def _best_section(note: NoteRow, question: str) -> str | None:
    """The words under the heading that shares more with the question than the note's opening does, if any."""
    wanted = terms(question)
    best, most = None, len(wanted & terms(note.summary)) if note.summary.strip() else -1
    for passage in passages(note.sections, SECTION_CHARS):
        lines = [ln for ln in passage.split("\n") if ln.strip() and not re.match(r"#|\*\d{4}-\d\d-\d\d\*$", ln)]
        if lines and (shared := len(wanted & terms(passage))) > most:
            best, most = " ".join(lines), shared
    return best


def _in_your_words(text: str, say: Replies) -> str:
    text = unlink(text)  # read out: speech has no [[brackets]]
    if (phrase := find_when(text)) and is_relative(phrase):  # "yesterday" is stale: said afresh by the caller
        text = re.sub(rf"\s*(?<!\w){re.escape(phrase)}(?!\w),?\s*", " ", text, count=1).strip()
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    text = " ".join(sentences[:ANSWER_SENTENCES])
    return sentence_end(as_sentence(say.second_person(text)))
