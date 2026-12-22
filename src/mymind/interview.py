"""The "ask me a question" interview (design §14, item 9): which question is open, and what comes after it.

An interview only starts when you ask for one. After each answer it asks up to two follow-ups on the same subject,
then moves to another; "skip" moves on at once and rests the subject. Where the questions come from is a
`QuestionSource` (gaps in the vault, in production), so this module holds only the flow. Plain values, no I/O.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .saying import Replies

FOLLOW_UPS = 2  # questions after the first on one subject
ENGLISH = "en"


@dataclass(frozen=True)
class Ask:
    """A question about one subject (a person, a place or a card), and how its answer is filed."""

    subject: str  # what it's about, as a key: asked about again only once it's no longer resting
    text: str  # the question, in English
    about: str = ""  # the name of the person or place, or the title of the card, the answer is added to
    kind: str = ""  # "person", "place" or "card"
    topic: str = ""  # what the answer is about, said when it's filed: "meeting Annabel"
    key: str = ""  # the question's reply entry, to ask it in the listener's language ({name} is `about`)
    note: str = ""  # the id of the note it's about, if it has one

    def said(self, say: Replies) -> str:
        """The question in `say`'s language."""
        return say(self.key, name=self.about) if self.key else self.text

    def topic_said(self, say: Replies) -> str:
        return say(f"{self.key}_topic", name=self.about) if self.key else (self.topic or self.about)


class QuestionSource(Protocol):
    def new_subject(self, avoid: Collection[str] = (), language: str = ENGLISH) -> Ask | None:
        """A question about a subject not asked about lately, and not in `avoid`; None if there is nothing to ask.
        `language`: the listener's, for a question written afresh."""
        ...

    def follow_up(self, asked: Ask, answer: str, language: str = ENGLISH) -> Ask | None:
        """Another question on the same subject, given the answer just heard; None if there isn't one."""
        ...

    def answered(self, asked: Ask) -> None:
        """This question was answered: don't ask it again."""
        ...

    def unanswered(self, asked: Ask) -> None:
        """What was taken for its answer wasn't one after all: it may be asked again."""
        ...

    def rest(self, subject: str) -> None:
        """Don't ask about this subject for a while (it was skipped)."""
        ...


class Interview:
    def __init__(self, source: QuestionSource, first: Ask, language: str = ENGLISH):
        self.source = source
        self.language = language
        self.question = first
        self._follow_ups = 0
        self._covered = [first.subject]  # subjects asked about in this interview
        self.heard_at: datetime | None = None  # the last time anything was said during it
        self._before: tuple[Ask, int, list[str]] | None = None  # as it was before the last answer

    @classmethod
    def start(cls, source: QuestionSource, language: str = ENGLISH) -> Interview | None:
        """An interview with its first question, or None if there is nothing to ask. `language`: the listener's."""
        first = source.new_subject(language=language)
        return cls(source, first, language) if first else None

    def answered(self, answer: str) -> Ask | None:
        """The next question: a follow-up, or one on a new subject; None when there is nothing left to ask."""
        self._before = (self.question, self._follow_ups, list(self._covered))
        self.source.answered(self.question)
        if self._follow_ups < FOLLOW_UPS and (more := self.source.follow_up(self.question, answer, self.language)):
            self._follow_ups += 1
            return self._ask(more)
        return self._new_subject()

    def skip(self) -> Ask | None:
        """Another subject, resting this one; None when there is nothing left to ask."""
        self.source.rest(self.question.subject)
        return self._new_subject()

    def reopen(self) -> Ask | None:
        """What was taken for the last answer wasn't one: its question is open again (None if there was none)."""
        if self._before is None:
            return None
        self.question, self._follow_ups, self._covered = self._before
        self._before = None
        self.source.unanswered(self.question)
        return self.question

    def heard(self, at: datetime) -> None:
        self.heard_at = max(self.heard_at, at) if self.heard_at else at

    def gone_quiet(self, at: datetime, wait: timedelta) -> bool:
        """Nothing has been said for longer than `wait`: the interview ended quietly."""
        return self.heard_at is not None and at - self.heard_at > wait

    def _new_subject(self) -> Ask | None:
        ask = self.source.new_subject(avoid=self._covered, language=self.language)
        if ask:
            self._covered.append(ask.subject)
            self._follow_ups = 0
            return self._ask(ask)
        return None

    def _ask(self, ask: Ask) -> Ask:
        self.question = ask
        return ask
