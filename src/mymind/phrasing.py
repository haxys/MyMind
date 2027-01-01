"""How MyMind says things: answers in your own words, dates the way people say them, titles from speech."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import date, datetime, time

from .core.card import TaskState
from .core.index import NoteRow
from .core.markdown import unlink
from .core.passages import excerpt, passages, terms
from .core.undo import Change
from .nlu.answer import NOTE_CHARS, Note
from .nlu.when import exact_day, is_relative, replace_whens, resolve_when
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
    """The answer from the card that answers a question, without a model: what you said, as you said it
    ("My wife is Ana."), first for when it happened if that matters. Never the title: a title names the topic,
    and the model may have added to it. "Yesterday" was yesterday when you said it, so a day is said as its date."""
    section = _best_section(note, question)
    if section:
        words, written = section
    else:  # a page's words may have been written at any time since it was made
        words, written = note.summary.strip() or note.title, None if note.is_page else (note.created or "")[:10] or None
    dated = bool(note.day) and (note.type in DATED_TYPES or bool(re.match(r"\s*when\b", question, re.IGNORECASE)))
    lead = date.fromisoformat(note.day) if dated and note.day else None
    text = _first_sentences(unlink(words))  # read out: speech has no [[brackets]]
    if written:
        text, lead = _dates_said(text, date.fromisoformat(written), lead, today, say, plan=note.type == "task")
    text = sentence_end(as_sentence(text))
    text = say("dated", date=say.date(lead, today), said=text) if lead else text
    if not note.done:
        return text
    done = date.fromisoformat(note.done)
    return say("done_on", said=text, date=mid_sentence(say.date(done, today), done, today))


def _dates_said(  # noqa: PLR0913 - one job, all of it needed
    text: str, written: date, lead: date | None, today: date, say: Replies, *, plan: bool
) -> tuple[str, date | None]:
    """`text`, written on `written`, with the days it names ("next Friday") said as dates, and the date to say first:
    `lead`, unless the text now says it; or `written`, if a time in it only makes sense from then ("last month")."""
    then = datetime.combine(written, time())
    first, dropped = lead, False

    def said(m: re.Match[str]) -> str:
        nonlocal first, dropped
        phrase = m.group(0)
        if not is_relative(phrase):
            return phrase
        if lead and lead == resolve_when(phrase, then, future=plan):
            if m.start() == 0:  # "Yesterday I fed the cat": the date said first stands for it
                dropped = True
                return ""
            first = lead if dropped else None
        elif not exact_day(phrase, then, future=plan):
            first = first or written
            return phrase
        day = resolve_when(phrase, then, future=plan)
        return mid_sentence(say.date(day, today), day, today) if day else phrase

    return replace_whens(text, said).lstrip(" ,"), first


def mid_sentence(spoken: str, day: date, today: date) -> str:
    """ "Yesterday" within a sentence; weekdays and months keep their capital."""
    return spoken[:1].lower() + spoken[1:] if abs((day - today).days) <= 1 else spoken


def _first_sentences(text: str) -> str:
    return " ".join(re.split(r"(?<=[.!?])\s+", text)[:ANSWER_SENTENCES])


def as_note(note: NoteRow, today: date, again: Sequence[NoteRow] = (), question: str = "") -> Note:
    """A card as the model reads it: when, in words, and what you said. `again`: the same thing written down on other
    days, whose dates are added. A long one is cut to what bears on `question`."""
    day = note.day
    label = "happened" if note.type in DATED_TYPES else "written down"
    spoken = replies_for(ENGLISH).date  # the model's instructions, and so what it reads, are in English
    when = f"{label}: {spoken(date.fromisoformat(day), today)}" if day else f"{label}: unknown"
    if note.task:
        when = _task_when(note, today, spoken)
    if days := [spoken(date.fromisoformat(n.day), today) for n in again if n.day]:
        when += f"; the same again: {', '.join(days)}"
    text = excerpt(unlink(note.text), question, NOTE_CHARS)
    return Note(when, unlink(note.title), text)  # with no [[brackets]] to copy into an answer that is spoken


def _task_when(note: NoteRow, today: date, spoken: Callable[[date, date], str]) -> str:
    """Whether a thing to do was done, when it's due and when it was written down."""
    state = {
        TaskState.OPEN: "something to do, not done yet",
        TaskState.DONE: "something to do, done",
        TaskState.UNKNOWN: "something to do, not known whether it was done",
    }[note.task or TaskState.UNKNOWN]
    written = (note.created or "")[:10] or None
    due = note.due or (note.occurred if written and (note.occurred or "") > written else None)
    days = (("on", note.done), ("due", due), ("written down", written))
    return "; ".join([state, *(f"{label}: {spoken(date.fromisoformat(d), today)}" for label, d in days if d)])


SECTION_CHARS = 1000


_DAY_LINE = re.compile(r"\*(\d{4}-\d\d-\d\d)\*$")  # the day an interview answer was given


def _best_section(note: NoteRow, question: str) -> tuple[str, str | None] | None:
    """The words under the heading that shares more with the question than the note's opening does, if any, and the
    day they were written, if it says."""
    wanted = terms(question)
    best, most = None, len(wanted & terms(note.summary)) if note.summary.strip() else -1
    for passage in passages(note.sections, SECTION_CHARS):
        written = [ln for ln in passage.split("\n") if ln.strip() and not ln.startswith("#")]
        days = [m.group(1) for ln in written if (m := _DAY_LINE.match(ln))]
        lines = [ln for ln in written if not _DAY_LINE.match(ln)]
        if lines and (shared := len(wanted & terms(passage))) > most:
            best, most = (" ".join(lines), days[0] if days else None), shared
    return best
