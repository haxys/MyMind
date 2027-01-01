"""Taking you back: notes read out one at a time, in the words you said them in, oldest first.

Nothing is summed up or added. Each note says the day you said it, so that "yesterday" in it makes sense. What you don't
want brought up is never read, and neither are plans: a task isn't a memory.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime, timedelta

from .answering import Earlier, Reply
from .core.index import NoteRow
from .core.markdown import unlink
from .core.service import MemoryService
from .dialogue import Replay, Session, Turn
from .nlu import intents
from .nlu.names import names_in
from .phrasing import sentence_end
from .recall import Searcher

NOTES = 5  # read in one replay, at most
WORDS = 60  # of a note, give or take a sentence


class Replayer:
    def __init__(
        self,
        memory: MemoryService,
        searcher: Searcher,
        wait: timedelta,
        bare: Callable[[str, str], str],
    ):
        """`wait`: with nothing said for this long, a replay ends; `bare`: what was said, in a language, without the
        "remember that" before it."""
        self.memory = memory
        self.searcher = searcher
        self.wait = wait
        self.bare = bare

    def end_if_quiet(self, session: Session, when: datetime) -> None:
        if session.replay and when - session.replay.heard_at > self.wait:
            session.replay = None

    def start(self, intent: intents.Replay, turn: Turn) -> Reply:
        session = turn.session
        session.replay = session.interview = None  # "next" can only mean one of them
        subject, before = intent.subject, turn.earlier
        if subject is None:
            if before is None:
                return Reply(session.say("replay_which"))
            subject = self._names(before.question) or before.question
        asked = f"{intent.thought} {subject}" if intent.thought else subject
        found = self._memories(self.searcher.about(asked, turn.when, turn.language), turn)
        # what you thought of it: those that say so come first. Otherwise, from all of it, first to last
        chosen = sorted(found[:NOTES], key=_said_at) if intent.thought else _spread(sorted(found, key=_said_at), NOTES)
        if not chosen:
            return Reply(session.say("replay_nothing"))
        session.replay = Replay([n.path for n in chosen], subject, turn.when)
        return self.go_on(turn, session.say.count("replay_notes", len(chosen)))

    def go_on(self, turn: Turn, said: str = "") -> Reply:
        """Read the next note."""
        session = turn.session
        if not self.more(session) or session.replay is None:
            return Reply(session.say("replay_nothing"))
        note = self.memory.index.at(session.replay.left.pop(0))
        if note is None:  # pragma: no cover - `more` has just looked
            return Reply(session.say("replay_nothing"))
        words, whole = _shortened(self._words(note, turn.language))
        read = sentence_end(words) if whole else session.say("replay_more", said=sentence_end(words))
        if day := _said_on(note):
            read = session.say("dated", date=session.say.date(day, turn.when.date()), said=read)
        session.go(note.path)
        session.asked = Earlier(session.replay.subject, read, (note.path,))
        session.asked_at = turn.when
        return Reply(self.then_next(f"{said} {read}".strip(), session), note.path)

    def more(self, session: Session) -> bool:
        """Whether there is another note to read; the replay is over if not. One deleted, or not to be brought up, since
        it began is passed over."""
        if session.replay is None:
            return False
        quiet = self.memory.index.kept_quiet()
        notes = [n for path in session.replay.left if (n := self.memory.index.at(path)) and n.id not in quiet]
        session.replay.left = [n.path for n in notes]
        if not notes:
            session.replay = None
        return bool(notes)

    def then_next(self, said: str, session: Session) -> str:
        """`said`, then whether to go on, if there is more."""
        return f"{said} {session.say('replay_next')}" if self.more(session) else said

    def _names(self, question: str) -> str:
        people, places = names_in(question, self.memory.index.entities())
        return " ".join((*people, *places))

    def _memories(self, notes: list[NoteRow], turn: Turn) -> list[NoteRow]:
        """Those that can be read out."""
        quiet, today = self.memory.index.kept_quiet(), turn.when.date().isoformat()
        return [
            n
            for n in notes
            if not n.is_page
            and n.type != "task"
            and n.id not in quiet
            and (n.day or "") <= today
            and self._words(n, turn.language)
        ]

    def _words(self, note: NoteRow, language: str) -> str:
        """What you said, as you said it; of a note written by hand, what it says."""
        said = self.bare(note.raw, language) if note.raw.strip() else unlink(note.summary or note.sections)
        return " ".join(line.strip() for line in said.split("\n") if line.strip() and not line.startswith("#"))


def _said_at(note: NoteRow) -> str:
    return note.created or note.occurred or ""


def _said_on(note: NoteRow) -> date | None:
    """The day it was said, not the day it happened: that is what "yesterday" in it is measured from."""
    try:
        return date.fromisoformat(_said_at(note)[:10])
    except ValueError:
        return None


def _spread(notes: list[NoteRow], n: int) -> list[NoteRow]:
    """At most `n` of them, evenly from the first to the last."""
    if len(notes) <= n:
        return notes
    return [notes[round(i * (len(notes) - 1) / (n - 1))] for i in range(n)]


def _shortened(text: str) -> tuple[str, bool]:
    """The first sentences of a long note, and whether that is all of it."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept: list[str] = []
    for sentence in sentences:
        if kept and len(" ".join([*kept, sentence]).split()) > WORDS:
            break
        kept.append(sentence)
    return " ".join(kept), len(kept) == len(sentences)
