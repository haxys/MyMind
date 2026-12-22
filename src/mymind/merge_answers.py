"""`mymind merge-answers`: moves interview answers saved as cards of their own (before 0.6) onto the cards they're
about, the way answers are filed now. All of it is one history entry, so one undo takes it back."""

from __future__ import annotations

from dataclasses import dataclass, field

from .core.card import Card, EntityKind, LinkKind, strip_wikilink
from .core.index import NoteRow
from .core.markdown import parse_card, render_card
from .core.naming import norm_key
from .core.service import MemoryService
from .core.undo import signed
from .questions import ANSWER_HEADING, is_answer

UNDO_AS = "merge-answers"  # the "device" these changes are made by


@dataclass(frozen=True)
class Subject:
    """What an answer is about: a note, or a person or place with no page yet."""

    title: str
    path: str | None
    kind: EntityKind | None = None


@dataclass(frozen=True)
class Move:
    path: str
    title: str
    subject: Subject


@dataclass
class Plan:
    moves: list[Move] = field(default_factory=list)  # in the order the answers were given
    left: list[tuple[str, str]] = field(default_factory=list)  # (title, why it stays as it is)


class _LeftError(Exception):
    """Why an answer card can't be moved safely."""


class AnswerMerger:
    def __init__(self, memory: MemoryService):
        self.memory = memory
        self.answers = {n.id: n for n in memory.index.recent(limit=-1) if is_answer(n)}

    def plan(self) -> Plan:
        plan = Plan()
        for note in sorted(self.answers.values(), key=lambda n: (n.created or "", n.path)):
            try:
                self._check(note)
                plan.moves.append(Move(note.path, note.title, self._subject(note, {note.id})))
            except _LeftError as why:
                plan.left.append((note.title, str(why)))
        return plan

    def apply(self, plan: Plan) -> None:
        """Make the planned moves, as one history entry."""
        subjects: dict[str, Card] = {}
        texts: dict[str, str | None] = {}
        for move in plan.moves:
            rel, card = self._page(move.subject, subjects)
            subjects[rel] = _merged(card, self._card(move.path))
            texts[move.path] = None
        texts |= {rel: render_card(card) for rel, card in subjects.items()}
        self.memory.rewrite(texts, signed(f"merge {len(plan.moves)} interview answer(s) into their cards", UNDO_AS))

    def _card(self, rel: str) -> Card:
        return parse_card(self.memory.vault.read(rel))

    def _page(self, subject: Subject, loaded: dict[str, Card]) -> tuple[str, Card]:
        if subject.path:
            return subject.path, loaded.get(subject.path) or self._card(subject.path)
        if subject.kind is None:  # pragma: no cover - a subject with no page is a person or a place
            raise ValueError(subject.title)
        rel = self.memory.vault.entity_path(subject.kind, subject.title)
        return rel, loaded.get(rel) or self.memory.blank_page(subject.kind, subject.title)

    def _check(self, note: NoteRow) -> None:
        """Leave a card alone if moving it would lose something you added, or break a link to it."""
        if "\n## " in note.sections:
            raise _LeftError("it has sections of its own")
        others = [b["title"] for b in self.memory.index.backlinks(note.id) if b["id"] not in self.answers]
        if others:
            raise _LeftError(f"{others[0]} links to it")

    def _subject(self, note: NoteRow, seen: set[str]) -> Subject:
        """What an answer is about; if that's another answer card, what that one is about."""
        card = self._card(note.path)
        explicit = [ln for ln in card.links if ln.kind == LinkKind.EXPLICIT]
        asked = _question(card).casefold()
        named = [(r.name, r.kind) for r in card.entity_refs() if r.kind in (EntityKind.PERSON, EntityKind.PLACE)]
        in_question = [n for n in named if n[0].casefold() in asked]
        # a question about a card linked its answer to the card, giving what it was about as the reason; one about a
        # person or place listed them on the answer, last unless you named them too
        links = [ln.target for ln in explicit if ln.reason and norm_key(ln.target) in norm_key(ln.reason)]
        about: tuple[str, EntityKind | None]
        if links or (explicit and not named):
            about = ((links or [explicit[0].target])[0], None)
        elif len(in_question) == 1 or len(named) == 1:
            about = (in_question or named)[0]
        else:
            raise _LeftError("it isn't clear which card it's about")
        name, kind = about
        found = [n for n in self.memory.index.resolve(name) if kind is None or n.type == kind]
        if len(found) > 1:
            raise _LeftError(f"more than one note is called {name}")
        if not found:
            if kind is None:
                raise _LeftError(f"there's no note called {name}")
            return Subject(name, None, kind)
        if found[0].id not in self.answers:
            return Subject(found[0].title, found[0].path)
        if found[0].id in seen:
            raise _LeftError("it isn't clear which card it's about")
        return self._subject(found[0], seen | {found[0].id})


def _question(card: Card) -> str:
    return " ".join(card.extra.removeprefix(ANSWER_HEADING).split())


def _merged(subject: Card, answer: Card) -> Card:
    """The subject's card with the answer, whom it names, and any links you gave it."""
    rewritten = answer.summary_state() != "untracked" and not answer.summary_is_generated()  # by you
    words = answer.summary if rewritten or not answer.raw.strip() else answer.raw
    day = str(answer.meta.get("created") or answer.meta.get("occurred") or "")[:10]
    names = {k: [strip_wikilink(n) for n in answer.meta.get(k) or []] for k in ("people", "places", "topics")}
    card = subject.with_answer(_question(answer), words, day, names)
    have = {norm_key(ln.target) for ln in card.links} | {norm_key(card.title)}
    card.links = [*card.links, *(ln for ln in answer.links if norm_key(ln.target) not in have)]
    return card
