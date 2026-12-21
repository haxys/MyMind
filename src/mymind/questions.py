"""What "ask me something" asks about: the gaps in what you've remembered (design §14, item 9).

Three kinds of gap, taking turns: someone you mention often but not how you met, a place with no story, and an event
with no date. Each subject has a first question and two follow-ups. A question once answered is never asked again,
and a skipped subject rests for a while; both are kept in a small file beside the index, so they last across
interviews and restarts. A question asked but left unanswered (you stopped, or went quiet) can come back.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import chain, zip_longest
from pathlib import Path

from .core.card import EntityKind
from .core.index import Index, NoteRow
from .interview import Ask

REST = timedelta(days=30)  # how long a skipped subject isn't asked about
OFTEN = 2  # cards naming someone before "how did you meet?" is worth asking
STORY = 2  # cards about a place before it has a story
MET = re.compile(
    r"\b(?:met|meet|meeting|introduced|childhood|coworker|colleague|(?:friend|mentor|neighbou?r|partner)s? from)\b",
    re.IGNORECASE,
)
_KIN = (
    r"(?:mom|mum|mother|dad|father|grand\w*|nana|granny|aunt\w*|uncle|cousin|brother|sister|son|daughter|wife|"
    r"husband|stepmom|stepdad)"
)
KIN_NAME = re.compile(rf"\b{_KIN}\b", re.IGNORECASE)  # "Mom", "Grandma Rose", "Uncle John"
KIN_NOTES = re.compile(rf"^\W*(?:my\s+)?{_KIN}\b", re.IGNORECASE)  # a page that starts "Cousin, …"


@dataclass(frozen=True)
class Gap:
    """A subject worth asking about: what it is, and its questions in order, each with what its answer is about."""

    subject: str
    about: str
    kind: str
    questions: tuple[tuple[str, str], ...]  # (question, topic)

    def ask(self, text: str) -> Ask:
        topic = dict(self.questions)[text]
        return Ask(self.subject, text, self.about, self.kind, topic)


def person_gap(name: str) -> Gap:
    return Gap(
        f"person:{name}",
        name,
        "person",
        (
            (f"How did you meet {name}?", f"meeting {name}"),
            (f"What do you and {name} like doing together?", f"what you and {name} do together"),
            (f"What's a moment with {name} you'd like to keep?", f"a moment with {name}"),
        ),
    )


def family_gap(name: str) -> Gap:
    """Family: you didn't meet them, so the question is about a memory."""
    return Gap(
        f"person:{name}",
        name,
        "person",
        (
            (f"What's a favorite memory of {name}?", f"a memory of {name}"),
            (f"What's something {name} taught you?", f"what {name} taught you"),
            (f"What would you like to remember about {name}?", name),
        ),
    )


def place_gap(name: str) -> Gap:
    return Gap(
        f"place:{name}",
        name,
        "place",
        (
            (f"What's the story behind {name}?", name),
            ("When were you last there?", f"when you were last at {name}"),
            ("Who were you there with?", f"who you were at {name} with"),
        ),
    )


def undated_gap(note: NoteRow) -> Gap:
    return Gap(
        f"card:{note.id}",
        note.title,
        "card",
        (
            (f"When did this happen: {note.title}?", f"when {note.title} happened"),
            ("Who was there?", f"who was there for {note.title}"),
            ("What made it memorable?", note.title),
        ),
    )


class Asked:
    """The questions answered and the subjects resting, kept in a JSON file."""

    def __init__(self, path: Path):
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.answered: set[str] = set(data.get("answered", []))
        self.resting: dict[str, str] = dict(data.get("resting", {}))  # subject -> until (ISO time)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"answered": sorted(self.answered), "resting": self.resting}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def rests(self, subject: str, now: datetime) -> bool:
        until = self.resting.get(subject)
        return until is not None and now < datetime.fromisoformat(until)


class VaultQuestions:
    """A `QuestionSource` that finds gaps in the vault's index."""

    def __init__(self, index: Index, path: Path, now: Callable[[], datetime] = lambda: datetime.now().astimezone()):
        self.index = index
        self.asked = Asked(path)
        self.now = now
        self._gaps: dict[str, Gap] = {}  # subjects asked about, for their follow-ups

    def new_subject(self, avoid: Collection[str] = ()) -> Ask | None:
        now = self.now()
        for gap in self._gaps_by_turns():
            if gap.subject in avoid or self.asked.rests(gap.subject, now):
                continue
            if ask := self._next(gap):
                self._gaps[gap.subject] = gap
                return ask
        return None

    def follow_up(self, asked: Ask, answer: str) -> Ask | None:
        gap = self._gaps.get(asked.subject)
        return self._next(gap, after=asked.text) if gap else None

    def answered(self, asked: Ask) -> None:
        self.asked.answered.add(asked.text)
        self.asked.save()

    def unanswered(self, asked: Ask) -> None:
        self.asked.answered.discard(asked.text)
        self.asked.save()

    def rest(self, subject: str) -> None:
        self.asked.resting[subject] = (self.now() + REST).isoformat()
        self.asked.save()

    def _next(self, gap: Gap, after: str | None = None) -> Ask | None:
        """The gap's first question not yet answered (after the one just asked, for a follow-up)."""
        texts = [q for q, _ in gap.questions]
        later = texts[texts.index(after) + 1 :] if after in texts else texts
        text = next((q for q in later if q not in self.asked.answered), None)
        return gap.ask(text) if text else None

    def _gaps_by_turns(self) -> Iterator[Gap]:
        """Every gap, one of each kind in turn: a person, a place, an event, a person…"""
        kinds = (self._people(), self._places(), self._undated())
        return (gap for gap in chain.from_iterable(zip_longest(*kinds)) if gap is not None)

    def _people(self) -> list[Gap]:
        """People named on several cards: family, or others whose notes don't say how you met; most mentioned first."""
        mentions = self.index.mentions(EntityKind.PERSON.value)
        often = sorted(
            ((name, ids) for name, ids in mentions.items() if len(ids) >= OFTEN), key=lambda m: (-len(m[1]), m[0])
        )
        gaps = []
        for name, ids in often:
            pages = self.index.resolve(name)
            if KIN_NAME.search(name) or any(KIN_NOTES.match(p.summary) for p in pages):
                gaps.append(family_gap(name))
            elif not self._says_how_met([*(self.index.get(i) for i in ids), *pages]):
                gaps.append(person_gap(name))
        return gaps

    @staticmethod
    def _says_how_met(notes: Iterable[NoteRow | None]) -> bool:
        return any(n is not None and MET.search(f"{n.summary} {n.raw}") for n in notes)

    def _places(self) -> list[Gap]:
        """Places with hardly a card about them; the least told first."""
        mentions = self.index.mentions(EntityKind.PLACE.value)
        untold = sorted(((name, len(ids)) for name, ids in mentions.items() if len(ids) < STORY), key=lambda m: m[::-1])
        return [place_gap(name) for name, _ in untold]

    def _undated(self) -> list[Gap]:
        return [undated_gap(note) for note in self.index.undated("event")]
