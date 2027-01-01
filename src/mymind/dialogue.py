"""The conversation with one device: what was just talked about, and the questions waiting for a yes or no."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .answering import Earlier, Meanwhile, Reply, quietly
from .core.card import EntityKind
from .interview import Ask, Interview
from .saying import ENGLISH, Replies, replies_for

FOLLOW_UP = timedelta(minutes=1)  # how long after a question the next one may lean on it


@dataclass(frozen=True)
class NewName:
    """Offer a page for a name the vault doesn't know."""

    card: str
    name: str
    kind: EntityKind

    def ask(self, say: Replies) -> str:
        return say("ask_new_person" if self.kind == EntityKind.PERSON else "ask_new_thing", name=self.name)


@dataclass(frozen=True)
class GuessName:
    """Check a name that is close to one the vault knows ("Anabel" -> Annabel), or whose first name it is."""

    card: str
    heard: str
    guess: str
    kind: EntityKind
    others: tuple[str, ...] = ()  # asked about in turn, if it isn't `guess`

    def ask(self, say: Replies) -> str:
        return say("ask_did_you_mean", name=self.guess)


@dataclass(frozen=True)
class AddLink:
    """Link the card just saved to the one just talked about ("that reminds me…")."""

    card: str
    title: str  # the card being linked, for the question
    target: str  # the title of the card it links to
    reason: str | None

    def ask(self, say: Replies) -> str:
        key = "ask_link" + ("_why" if self.reason else "")
        return say(key, title=self.title, target=self.target, reason=self.reason)


@dataclass(frozen=True)
class DoChange:
    """An undo that is asked about first: the model's guess, or a change that isn't fresh (design §8.2)."""

    card: str | None
    question: str

    def ask(self, _say: Replies) -> str:
        return self.question


@dataclass(frozen=True)
class DeleteNote:
    """Delete a card or page: always asked first."""

    card: str
    title: str
    question: str

    def ask(self, _say: Replies) -> str:
        return self.question


@dataclass(frozen=True)
class KeepNoteQuiet:
    """ "Don't bring this up", where which note was meant isn't certain."""

    card: str
    title: str

    def ask(self, say: Replies) -> str:
        return say("ask_quiet", title=self.title)


@dataclass(frozen=True)
class FinishTask:
    """Mark a thing to do as done, going by what was just saved."""

    card: str
    title: str
    day: str  # when it was done

    def ask(self, say: Replies) -> str:
        return say("ask_task_done", task=self.title)


@dataclass(frozen=True)
class MoreTasks:
    """Read out more of what is still to do."""

    cards: tuple[str, ...]

    def ask(self, say: Replies) -> str:
        return say.count("ask_more_tasks", len(self.cards))


@dataclass(frozen=True)
class SortTasks:
    """Offer to go through the things to do that don't say whether they were done."""

    how_many: int

    def ask(self, say: Replies) -> str:
        return say.count("offer_sorting", self.how_many)


@dataclass(frozen=True)
class OldTask:
    """Whether one of those was done. "Skip" leaves it as it is, as does stopping."""

    card: str
    title: str
    question: str

    def ask(self, _say: Replies) -> str:
        return self.question


Question = (
    NewName | GuessName | AddLink | DoChange | DeleteNote | KeepNoteQuiet | FinishTask | MoreTasks | SortTasks | OldTask
)


@dataclass(frozen=True)
class FiledAnswer:
    """The card an interview answer was added to, and how it reads there: undoing it asks its question again."""

    card: str
    asked: Ask
    section: str  # "" for an answer saved as a card of its own


@dataclass
class Replay:
    """Notes being read out one at a time; the next waits until you say so."""

    left: list[str]  # the vault paths of those still to come
    subject: str
    heard_at: datetime


@dataclass
class Session:
    questions: deque[Question] = field(default_factory=deque)
    focus: str | None = None  # the card most recently talked about, for "that reminds me…"
    interview: Interview | None = None  # "ask me something": the interview going on, if any
    replay: Replay | None = None  # "take me back to…": what is still to be read, if anything
    asks_next: bool = False  # its next question waits for the yes-or-no questions to be answered
    last_answer: FiledAnswer | None = None
    added: bool = False  # the last thing that happened added or changed something: what "that's not right" takes back
    asked: Earlier | None = None  # the last question, if nothing else was said since; kept here only, never saved
    asked_at: datetime | None = None
    heard_at: datetime | None = None  # when anything was last said
    reminded: dict[str, date] = field(default_factory=dict)  # the things to do mentioned unasked, and the day
    language: str = ENGLISH  # the device's
    say: Replies = field(default_factory=lambda: replies_for(ENGLISH))  # in its language (or English, until there's a
    # reply file for it)

    def reply(self, said: str, card: str | None) -> Reply:
        """The reply, with the next question: a yes-or-no question first, then the interview's next one."""
        if self.questions:
            said = f"{said} {self.questions[0].ask(self.say)}".strip()
        elif self.asks_next and self.interview:
            said = f"{said} {self.interview.question.said(self.say)}".strip()
        if not self.questions:
            self.asks_next = False
        return Reply(said, card, asks=bool(self.questions))

    def lately(self, now: datetime) -> Earlier | None:
        """The question asked just before, while the next one may still lean on it."""
        if self.asked_at is None or not timedelta() <= now - self.asked_at <= FOLLOW_UP:
            return None
        return self.asked

    def go(self, card: str) -> None:
        self.focus = card

    def forget(self, card: str) -> None:
        """A card is gone: "that reminds me…" no longer leads to it."""
        if self.focus == card:
            self.focus = None


@dataclass(frozen=True)
class Turn:
    """One thing said on a device, and the conversation it's part of."""

    said: str
    device: str
    when: datetime
    session: Session
    before: datetime | None = None  # when something was last said on this device, before this

    earlier: Earlier | None = None  # the question asked just before, while this may still lean on it
    meanwhile: Meanwhile = quietly

    @property
    def say(self) -> Replies:
        return self.session.say

    @property
    def language(self) -> str:
        return self.session.language
