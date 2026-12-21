"""The conversation with one device: what was just talked about, and the questions waiting for a yes or no."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .core.card import EntityKind
from .interview import Ask, Interview
from .nlu.intents import Fix, Rename, Undo, Wrong
from .saying import ENGLISH, Replies, replies_for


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
    """Check a name that is close to one the vault knows ("Anabel" -> Annabel)."""

    card: str
    heard: str
    guess: str
    kind: EntityKind

    def ask(self, say: Replies) -> str:
        return say("ask_did_you_mean", name=self.guess)


@dataclass(frozen=True)
class AddLink:
    """Link a card to another one (the card just talked about, or one named in "link this to…")."""

    card: str
    title: str  # the card being linked, for the question
    target: str  # the title of the card it links to
    reason: str | None
    new: bool  # the card was just saved: "link it to…"

    def ask(self, say: Replies) -> str:
        key = ("ask_link_new" if self.new else "ask_link") + ("_why" if self.reason else "")
        return say(key, title=self.title, target=self.target, reason=self.reason)


@dataclass(frozen=True)
class DoChange:
    """A change the model read into what was said (undo, take back, rename, fix), made only after a yes."""

    card: str | None
    change: Undo | Wrong | Rename | Fix  # carried out on a yes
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


Question = NewName | GuessName | AddLink | DoChange | DeleteNote


@dataclass(frozen=True)
class FiledAnswer:
    """The card an interview answer was saved as, for "that wasn't an answer"."""

    card: str
    asked: Ask


@dataclass
class Session:
    questions: deque[Question] = field(default_factory=deque)
    focus: str | None = None  # the card most recently talked about: "that", "this", "follow…", "link this…"
    before: list[str] = field(default_factory=list)  # earlier focuses, for "back"
    interview: Interview | None = None  # "ask me something": the interview going on, if any
    asks_next: bool = False  # its next question waits for the yes-or-no questions to be answered
    last_answer: FiledAnswer | None = None
    just_saved: str | None = None  # the card saved by the last thing said, for "that's wrong"
    language: str = ENGLISH  # the device's
    say: Replies = field(default_factory=lambda: replies_for(ENGLISH))  # in its language (or English, until there's a
    # reply file for it)

    def go(self, card: str) -> None:
        if self.focus and self.focus != card:
            self.before.append(self.focus)
        self.focus = card

    def forget(self, card: str) -> None:
        """A card is gone: "this" and "back" no longer lead to it."""
        self.before = [c for c in self.before if c != card]
        if self.focus == card:
            self.focus = self.before.pop() if self.before else None
